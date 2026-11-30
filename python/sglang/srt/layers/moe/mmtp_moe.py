"""MegaMoeTPGfx942 for the MXFP4 experts on gfx942: the a8w4 TP MoE as one layer that sums its output itself.

The op comes from luocheng25/aiter (tag mega-tp-a8w4-shared-M3), overlaid on this aiter as
``aiter.ops.flydsl.kernels._ovl.mmtp`` (amd-recipe stacks/dsv4.1/aiter_dsv41_mm942.toml).

SGLANG_AMD_TP_MOE_IMPL=mmtp (see a8w4_tp_moe): every MoE layer is one MegaMoeTPGfx942 over the MoE-TP group, built
at load from the unpadded packed FP4 experts and the TP slice of the FP8 shared expert, which it runs as expert E
(SGLANG_AMD_A8W4_SHARED fused, the default with mmtp). Its output is complete: the boundary owes it no sum
(utils.post_experts_output_is_complete).

* without attention DP, comm_mode "ar": every rank passes the replicated rows and gets the summed output;
* under attention DP, comm_mode "ag_rs": the MoE input stays on each rank's own rows
  (utils.is_moe_input_scattered_across_dp_ranks). Every rank passes as many rows as the rank with the most, its own
  padded with rows routed to -1 (an idle rank: only those), and the op all-gathers, sums and reduce-scatters them.

SGLANG_AMD_MMTP_MAX_LOCAL_TOKENS   the op's batch bound in local tokens, which sizes its buffers (default: the chunked
                                   prefill size, per rank; ar: over the TP size); a larger batch runs in pieces.
"""

import functools
import importlib
import logging
import os

import torch

logger = logging.getLogger(__name__)

_PKG = "aiter.ops.flydsl.kernels._ovl.mmtp"


@functools.lru_cache(maxsize=None)
def enabled() -> bool:
    from sglang.srt.layers.moe import a8w4_tp_moe

    return a8w4_tp_moe.impl() == "mmtp"


@functools.lru_cache(maxsize=None)
def _module():
    import importlib.metadata

    mod = importlib.import_module(f"{_PKG}.mega_moe_tp_gfx942")
    source = (importlib.import_module(_PKG).__doc__ or "").strip().splitlines()[0]
    logger.info("MegaMoeTPGfx942 TP MoE: %s; flydsl %s", source, importlib.metadata.version("flydsl"))
    return mod


def _shuffle_weight(w: torch.Tensor) -> torch.Tensor:
    """Packed FP4 [E, rows, bytes] -> MegaMoeTP's layout (shuffle_weight, 16x16 tiles): the inverse of the op's
    _unshuffle_weight."""
    E, rows, cols = w.shape
    t = w.view(torch.uint8).reshape(E, rows // 16, 16, cols // 16, 16)
    return t.permute(0, 1, 3, 2, 4).contiguous().reshape(E, rows, cols)


def _shuffle_scale(s: torch.Tensor) -> torch.Tensor:
    """E8M0 [E, rows, groups] -> MegaMoeTP's layout (e8m0_shuffle of the [E * rows, groups] scales, padded to
    [ceil 256, ceil 8] with 1.0): the inverse of the op's _unshuffle_scale."""
    E, rows, groups = s.shape
    m = E * rows
    sm, sn = -(-m // 256) * 256, -(-groups // 8) * 8
    padded = torch.full((sm, sn), 0x7F, dtype=torch.uint8, device=s.device)
    padded[:m, :groups] = s.view(torch.uint8).reshape(m, groups)
    t = padded.reshape(sm // 32, 2, 16, sn // 8, 2, 4).permute(0, 3, 5, 2, 4, 1)
    return t.contiguous().reshape(sm, sn)


def _max_local_tokens(world: int, ag_rs: bool) -> int:
    value = os.environ.get("SGLANG_AMD_MMTP_MAX_LOCAL_TOKENS", "").strip()
    if value:
        return int(value)
    from sglang.srt.runtime_context import get_server_args

    args = get_server_args()
    chunk = args.chunked_prefill_size
    tokens = chunk if chunk is not None and chunk > 0 else args.max_prefill_tokens
    return tokens if ag_rs else -(-tokens // world)


def build_layer(layer: torch.nn.Module) -> None:
    """Fp8MoEMethod.process_weights_after_loading, on every rank of the MoE-TP group in the same order (collective):
    the layer's MegaMoeTPGfx942 from its packed FP4 experts (w13 [E, 2I, H/2], w2 [E, H, I/2], E8M0 scales per 32)
    and the TP slice of the shared expert attached by a8w4_tp_moe.attach_shared, still the checkpoint's E4M3FN with
    per-row scales; the originals are released."""
    from sglang.srt.layers.moe import a8w4_tp_moe
    from sglang.srt.runtime_context import get_parallel

    mod = _module()
    parallel = get_parallel()
    group = parallel.moe_tp_group
    world, rank = group.world_size, group.rank_in_group
    ag_rs = parallel.attn_dp_size > 1
    if ag_rs and (parallel.attn_dp_size != world or parallel.attn_tp_size != 1):
        raise ValueError(
            "SGLANG_AMD_TP_MOE_IMPL=mmtp under attention DP needs one attention-DP rank per MoE-TP rank "
            f"(attn_dp_size {parallel.attn_dp_size}, attn_tp_size {parallel.attn_tp_size}, MoE-TP size {world})"
        )
    source = getattr(layer, "a8w4_shared_source", None)
    if source is None:
        raise ValueError("SGLANG_AMD_TP_MOE_IMPL=mmtp runs the shared expert in the op: the block has none attached")
    runner = layer.moe_runner_config
    if runner.activation != "silu":
        raise NotImplementedError(f"MegaMoeTPGfx942: activation {runner.activation}")
    E, two_i, half_h = layer.w13_weight.shape
    gate_up, down = source.mlp.gate_up_proj, source.mlp.down_proj
    for linear in (gate_up, down):
        if linear.weight.dtype != torch.float8_e4m3fn:
            raise ValueError(f"MegaMoeTPGfx942 shared expert: expected the unprocessed E4M3FN weight, got "
                             f"{linear.weight.dtype}")
    cfg = mod.MegaMoeTPConfig(
        rank=rank,
        world_size=world,
        model_dim=half_h * 2,
        inter_dim=two_i // 2,
        experts=E,
        topk=layer.top_k,
        max_local_tokens=_max_local_tokens(world, ag_rs),
        swiglu_limit=runner.swiglu_limit,
        comm_mode="ag_rs" if ag_rs else "ar",
    )
    device = layer.w13_weight.device
    layer.mmtp_layer = mod.MegaMoeTPGfx942(
        cfg,
        w1=_shuffle_weight(layer.w13_weight.data),
        w1_scale=_shuffle_scale(layer.w13_weight_scale_inv.data),
        w2=_shuffle_weight(layer.w2_weight.data),
        w2_scale=_shuffle_scale(layer.w2_weight_scale_inv.data),
        shared_w1=gate_up.weight.data,
        shared_w1_scale=a8w4_tp_moe._row_scale(gate_up),
        shared_w2=down.weight.data,
        shared_w2_scale=a8w4_tp_moe._row_scale(down),
        group=group.device_group,
        cpu_group=group.cpu_group,
        device=device,
    )
    layer.mmtp_shared_column = (
        torch.full((1, 1), E, dtype=torch.int32, device=device),
        torch.full((1, 1), source.weight, dtype=torch.float32, device=device),
    )
    layer.a8w4_shared_source = None
    for name in ("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"):
        setattr(layer, name, torch.nn.Parameter(torch.empty(0, dtype=torch.uint8, device=device), requires_grad=False))
    if getattr(layer, "layer_id", None) == 0:
        logger.info("MegaMoeTPGfx942: %s", cfg)


def _rows_per_rank(op, rows: int) -> int:
    """ag_rs: the rows every rank passes this forward, the most any rank has (all ranks agree)."""
    from sglang.srt.layers.dp_attention import get_dp_global_num_tokens
    from sglang.srt.model_executor.runner import get_is_capture_mode

    if get_is_capture_mode():
        return rows  # every rank captures the same batch size
    counts = get_dp_global_num_tokens()
    if counts:
        return max(rows, max(counts))
    t = torch.tensor([rows], dtype=torch.int64)
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX, group=op._comm.cpu_group)
    return int(t.item())


def forward(layer: torch.nn.Module, dispatch_output, moe_runner_config) -> torch.Tensor:
    x = dispatch_output.hidden_states
    topk_weights, topk_ids, _ = dispatch_output.topk_output
    if moe_runner_config.no_combine or moe_runner_config.apply_router_weight_on_input:
        raise NotImplementedError("MegaMoeTPGfx942: no_combine / apply_router_weight_on_input")
    op = layer.mmtp_layer
    rows = x.shape[0]
    shared_id, shared_weight = layer.mmtp_shared_column
    ids = torch.cat([topk_ids.to(torch.int32), shared_id.expand(rows, 1)], dim=1)
    weights = torch.cat([topk_weights.to(torch.float32), shared_weight.expand(rows, 1)], dim=1)
    if op.cfg.comm_mode == "ar":
        if rows == 0:
            return x
        step = op.max_local_tokens * op.cfg.world_size
        x = x.contiguous()
        if rows <= step:
            return op.forward(x, weights, ids)
        out = torch.empty_like(x)
        for s in range(0, rows, step):
            op.forward(x[s : s + step], weights[s : s + step], ids[s : s + step], out=out[s : s + step])
        return out
    m = _rows_per_rank(op, rows)
    if m == 0:
        return x  # every rank is idle: no collective
    if m > rows:
        pad = m - rows
        x = torch.cat([x, x.new_zeros((pad, x.shape[1]))])
        ids = torch.cat([ids, ids.new_full((pad, ids.shape[1]), -1)])
        weights = torch.cat([weights, weights.new_zeros((pad, weights.shape[1]))])
    x = x.contiguous()
    step = op.max_local_tokens
    if m <= step:
        out = op.forward(x, weights, ids)
    else:
        out = torch.empty_like(x)
        for s in range(0, m, step):
            op.forward(x[s : s + step], weights[s : s + step], ids[s : s + step], out=out[s : s + step])
    return out[:rows]
