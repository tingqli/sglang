"""TP A8W4 MoE for the MXFP4 experts on gfx942 (FP8 per-token activations x MXFP4 weights).

The kernels come from luocheng25/aiter (branch luocheng/moe-a8w4-shared), overlaid on this aiter as
``aiter.ops.flydsl.kernels._ovl.a8w4_tp`` (see amdgpu_serving dsv4.1-flash/mh/repro/devenv/overlay.py).

SGLANG_AMD_TP_MOE_IMPL   a16wmix (default, unchanged) | a8w4: the TP MoE of the FP4 experts.
SGLANG_AMD_A8W4_SHARED   none (default): the shared expert stays sglang's own MLP | fused: the op runs it as expert E,
                         folded into the routed experts' last reduction (the op's default) | split: the op runs it as
                         ATOM's split (aiter dense FP8 GEMMs, SHARED_FOLD=0).
SGLANG_AMD_A8W4_SET      "[module.]NAME=VALUE,..." overrides constants of the overlay modules (default module
                         moe_a8w4) before the first call, e.g. to pin a dispatch tier for attribution.
"""

import functools
import importlib
import logging
import os

import torch

logger = logging.getLogger(__name__)

_PKG = "aiter.ops.flydsl.kernels._ovl.a8w4_tp"
_IMPLS = ("a16wmix", "a8w4", "mmtp")
_SHARED = ("none", "fused", "split")


def impl() -> str:
    value = os.environ.get("SGLANG_AMD_TP_MOE_IMPL", "").strip().lower() or "a16wmix"
    if value not in _IMPLS:
        raise ValueError(f"SGLANG_AMD_TP_MOE_IMPL={value!r}, expected one of {_IMPLS}")
    return value


def enabled() -> bool:
    """The a8w4 op runs the TP MoE: per rank (a8w4), or as MegaMoeTPGfx942, which sums over the ranks too (mmtp,
    mmtp_moe)."""
    return impl() in ("a8w4", "mmtp")


def shared_mode() -> str:
    value = os.environ.get("SGLANG_AMD_A8W4_SHARED", "").strip().lower()
    if impl() == "mmtp":
        # MegaMoeTPGfx942's output is complete: the shared expert must be one of its experts.
        if value not in ("", "fused"):
            raise ValueError(f"SGLANG_AMD_TP_MOE_IMPL=mmtp runs the shared expert in the op: "
                             f"SGLANG_AMD_A8W4_SHARED={value!r}, expected fused or unset")
        return "fused"
    value = value or "none"
    if value not in _SHARED:
        raise ValueError(f"SGLANG_AMD_A8W4_SHARED={value!r}, expected one of {_SHARED}")
    return value


def _convert(old, text: str):
    if isinstance(old, bool):
        if text.lower() in ("1", "true", "yes", "on"):
            return True
        if text.lower() in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"not a boolean: {text!r}")
    if isinstance(old, int):
        return int(text, 0)
    if isinstance(old, float):
        return float(text)
    raise ValueError(f"only bool / int / float constants can be set, not {type(old).__name__}")


@functools.lru_cache(maxsize=None)
def _module():
    import importlib.metadata

    mod = importlib.import_module(f"{_PKG}.moe_a8w4")
    if shared_mode() == "split":
        mod.SHARED_FOLD = 0
    overrides = os.environ.get("SGLANG_AMD_A8W4_SET", "").strip()
    for item in filter(None, (part.strip() for part in overrides.split(","))):
        key, sep, text = item.partition("=")
        if not sep:
            raise ValueError(f"SGLANG_AMD_A8W4_SET: expected NAME=VALUE, got {item!r}")
        sub, _, name = key.strip().rpartition(".")
        target = importlib.import_module(f"{_PKG}.{sub or 'moe_a8w4'}")
        if not hasattr(target, name):
            raise ValueError(f"SGLANG_AMD_A8W4_SET: {target.__name__} has no {name}")
        setattr(target, name, _convert(getattr(target, name), text.strip()))
    source = (importlib.import_module(_PKG).__doc__ or "").strip().splitlines()[0]
    logger.info(
        "a8w4 TP MoE: %s; flydsl %s; shared %s; overrides: %s",
        source,
        importlib.metadata.version("flydsl"),
        shared_mode(),
        overrides or "none",
    )
    return mod


class _SharedSource:
    """The block's shared expert MLP for the routed experts' a8w4 build (a plain object, so that the MLP is not
    registered a second time as a submodule of the experts)."""

    def __init__(self, mlp: torch.nn.Module, weight: float):
        self.mlp, self.weight = mlp, weight


def attach_shared(moe: torch.nn.Module) -> None:
    """DeepseekV2MoE.__init__, after its shared expert: with SGLANG_AMD_A8W4_SHARED=fused|split the a8w4 op runs
    the shared expert as expert E (``build_weights`` takes its FP8 weights, ``forward`` appends its routing column)
    and the block skips its own shared expert MLP.

    The block multiplies the routed output by routed_scaling_factor afterwards unless the factor is already in the
    top-k weights, so the shared expert's routing weight is 1 / routed_scaling_factor in that case (else 1): it then
    contributes with weight 1, as sglang's separate shared expert does."""
    if not enabled() or shared_mode() == "none" or getattr(moe, "shared_experts", None) is None:
        return
    if moe._shared_expert_tp1:
        raise ValueError("SGLANG_AMD_A8W4_SHARED needs the TP-sharded shared expert (not SGLANG_SHARED_EXPERT_TP1)")
    fused_in_topk = bool(getattr(moe, "routed_scaling_factor_fused_in_topk", False))
    weight = 1.0 if fused_in_topk else 1.0 / float(moe.routed_scaling_factor)
    moe.experts.a8w4_shared_source = _SharedSource(moe.shared_experts, weight)
    moe.a8w4_fused_shared = True


def _row_scale(linear: torch.nn.Module) -> torch.Tensor:
    scale = getattr(linear, "weight_scale", None)
    if scale is None or scale.dtype != torch.float32 or scale.numel() != linear.weight.shape[0]:
        raise ValueError(
            f"a8w4 shared expert: expected a float32 per-row weight_scale on {type(linear).__name__}, got "
            f"{None if scale is None else (scale.dtype, tuple(scale.shape))}"
        )
    return scale.data


def build_weights(layer: torch.nn.Module) -> None:
    """Convert the loaded MXFP4 experts (w13 [E, 2I, H/2], w2 [E, H, I/2], E8M0 scales per 32) to the a8w4
    layout and release the originals. With an attached shared expert (``attach_shared``) its TP slice, still the
    checkpoint's E4M3FN with per-row scales (the experts are processed before the block's shared expert), becomes
    expert E."""
    mod = _module()
    shared = {}
    source = getattr(layer, "a8w4_shared_source", None)
    if source is not None:
        gate_up, down = source.mlp.gate_up_proj, source.mlp.down_proj
        for linear in (gate_up, down):
            if linear.weight.dtype != torch.float8_e4m3fn:
                raise ValueError(
                    f"a8w4 shared expert: expected the unprocessed E4M3FN weight, got {linear.weight.dtype}"
                )
        shared = dict(
            shared_w1=gate_up.weight.data,
            shared_w1_scale=_row_scale(gate_up),
            shared_w2=down.weight.data,
            shared_w2_scale=_row_scale(down),
        )
    num_experts = layer.w13_weight.shape[0]
    layer.a8w4_weight = mod.prepare_moe_a8w4_ptpc_weight(
        layer.w13_weight.data.view(torch.uint8),
        layer.w13_weight_scale_inv.data,
        layer.w2_weight.data.view(torch.uint8),
        layer.w2_weight_scale_inv.data,
        **shared,
    )
    device = layer.w13_weight.device
    layer.a8w4_shared_column = None
    if source is not None:
        layer.a8w4_shared_column = (
            torch.full((1, 1), num_experts, dtype=torch.int32, device=device),
            torch.full((1, 1), source.weight, dtype=torch.float32, device=device),
        )
        layer.a8w4_shared_source = None
    for name in ("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"):
        setattr(
            layer,
            name,
            torch.nn.Parameter(torch.empty(0, dtype=torch.uint8, device=device), requires_grad=False),
        )


def forward(layer: torch.nn.Module, dispatch_output, moe_runner_config) -> torch.Tensor:
    hidden_states = dispatch_output.hidden_states
    topk_weights, topk_ids, _ = dispatch_output.topk_output
    if moe_runner_config.no_combine or moe_runner_config.apply_router_weight_on_input:
        raise NotImplementedError("a8w4 TP MoE: no_combine / apply_router_weight_on_input")
    if moe_runner_config.activation != "silu":
        raise NotImplementedError(f"a8w4 TP MoE: activation {moe_runner_config.activation}")
    if hidden_states.shape[0] == 0:
        return hidden_states
    topk_weights = topk_weights.to(torch.float32)
    topk_ids = topk_ids.to(torch.int32)
    if layer.a8w4_shared_column is not None:
        # ATOM's E385 / topk-7 convention: the shared expert's id E and weight in a last column
        shared_id, shared_weight = layer.a8w4_shared_column
        rows = topk_ids.shape[0]
        topk_ids = torch.cat([topk_ids, shared_id.expand(rows, 1)], dim=1)
        topk_weights = torch.cat([topk_weights, shared_weight.expand(rows, 1)], dim=1)
    return _module().flydsl_moe_a8w4_ptpc(
        hidden_states,
        layer.a8w4_weight,
        topk_weights,
        topk_ids,
        swiglu_limit=float(moe_runner_config.swiglu_limit or 0.0),
    )
