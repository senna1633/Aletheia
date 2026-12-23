"""fp8_linear.py - Cached-weight FP8 linear layer for Ada Lovelace (sm_89+) training.

Caches the FP8 E4M3 weight tensor, its transposed view, and its per-tensor scale once
per optimizer step instead of recomputing abs_max and recasting weights on every
gradient-accumulation micro-batch.

Checkpoint compatibility:
  Stores the exact same ``weight`` (and optional ``bias``) parameter names as
  ``nn.Linear``, so state_dict keys are 100% interchangeable with standard BF16 models.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

_FP8_E4M3_MAX = 448.0


def _quantize_fp8_tensorwise(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a BF16/FP16/FP32 tensor to FP8 E4M3 with a single per-tensor scale."""
    amax = x.detach().abs().amax().to(torch.float32).clamp_min(1e-12)
    scale_inv = amax / _FP8_E4M3_MAX
    scale = _FP8_E4M3_MAX / amax
    x_fp8 = (x.to(torch.float32) * scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return x_fp8, scale_inv


def _quantize_fp8_fast(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32-scaled per-tensor FP8 E4M3 quantization with finiteness guard."""
    x_f32 = x.detach().to(torch.float32)
    amax = x_f32.abs().amax().clamp(min=1e-12, max=1e30)
    if not torch.isfinite(amax):
        amax = torch.tensor(1.0, device=x.device, dtype=torch.float32)
    scale_inv = (amax / _FP8_E4M3_MAX).to(torch.float32)
    scale = (_FP8_E4M3_MAX / amax).to(torch.float32)
    x_fp8 = (x_f32 * scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return x_fp8, scale_inv


class _CachedFP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        w_fp8: torch.Tensor,
        w_t_fp8: torch.Tensor,
        w_scale_inv: torch.Tensor,
        use_fast_accum: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        x_fp8, x_scale_inv = _quantize_fp8_fast(x_2d)

        # torch._scaled_mm requires column-major second operand: w_fp8 is (N, K) row-major -> w_fp8.t() is (K, N) col-major
        out = torch._scaled_mm(
            x_fp8,
            w_fp8.t(),
            scale_a=x_scale_inv,
            scale_b=w_scale_inv,
            out_dtype=torch.bfloat16,
            use_fast_accum=use_fast_accum,
        )
        if bias is not None:
            out = out + bias
        ctx.save_for_backward(x_fp8, x_scale_inv, w_t_fp8, w_scale_inv)
        ctx.orig_shape = orig_shape
        ctx.out_features = weight.size(0)
        ctx.has_bias = bias is not None
        ctx.use_fast_accum = use_fast_accum
        ctx.weight_dtype = weight.dtype
        ctx.x_dtype = x.dtype
        return out.reshape(*orig_shape[:-1], weight.size(0))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_fp8, x_scale_inv, w_t_fp8, w_scale_inv = ctx.saved_tensors
        g_2d = grad_output.reshape(-1, ctx.out_features).contiguous()
        g_fp8, g_scale_inv = _quantize_fp8_fast(g_2d)

        grad_input = None
        if ctx.needs_input_grad[0]:
            # w_t_fp8 is (K, N) row-major -> w_t_fp8.t() is (N, K) col-major
            gi = torch._scaled_mm(
                g_fp8,
                w_t_fp8.t(),
                scale_a=g_scale_inv,
                scale_b=w_scale_inv,
                out_dtype=torch.bfloat16,
                use_fast_accum=False,
            )
            grad_input = gi.to(ctx.x_dtype).reshape(ctx.orig_shape)

        grad_weight = None
        if ctx.needs_input_grad[1]:
            # (N, M) @ (M, K) -> make both contiguous for cuBLASLt FP8 GEMM
            g_t = g_fp8.t().contiguous()
            x_t = x_fp8.t().contiguous()
            gw = torch._scaled_mm(
                g_t,
                x_t.t(),
                scale_a=g_scale_inv,
                scale_b=x_scale_inv,
                out_dtype=torch.bfloat16,
                use_fast_accum=False,
            )
            grad_weight = gw.to(ctx.weight_dtype)

        grad_bias = g_2d.sum(dim=0) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
        return grad_input, grad_weight, grad_bias, None, None, None, None


class CachedFP8Linear(nn.Module):
    """Drop-in replacement for nn.Linear with optimizer-step-cached FP8 E4M3 weights."""

    def __init__(self, base: nn.Linear, use_fast_accum: bool = True):
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.use_fast_accum = bool(use_fast_accum)
        self.weight = base.weight
        self.bias = base.bias

        self._w_fp8: Optional[torch.Tensor] = None
        self._w_t_fp8: Optional[torch.Tensor] = None
        self._w_scale_inv: Optional[torch.Tensor] = None

    @torch.no_grad()
    def refresh_weight_cache(self) -> None:
        w = self.weight.detach()
        w_fp8, scale_inv = _quantize_fp8_fast(w.contiguous())
        self._w_fp8 = w_fp8
        self._w_t_fp8 = w_fp8.t().contiguous()
        self._w_scale_inv = scale_inv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            not self.training
            or not x.is_cuda
            or x.dtype not in (torch.bfloat16, torch.float16)
            or (x.numel() // max(1, x.size(-1))) % 16 != 0
        ):
            return F.linear(x, self.weight, self.bias)
        if self._w_fp8 is None or self._w_t_fp8 is None or self._w_scale_inv is None:
            self.refresh_weight_cache()
        if torch.compiler.is_compiling():
            return F.linear(x, self.weight, self.bias)
        return _CachedFP8LinearFn.apply(
            x,
            self.weight,
            self.bias,
            self._w_fp8,
            self._w_t_fp8,
            self._w_scale_inv,
            self.use_fast_accum,
        )


def convert_to_cached_fp8(model: nn.Module, use_fast_accum: bool = True) -> int:
    """Replace eligible nn.Linear layers (dims % 16 == 0, excluding lm_head) with CachedFP8Linear."""
    replaced = 0

    def _recurse(module: nn.Module, prefix: str = "") -> None:
        nonlocal replaced
        for name, child in list(module.named_children()):
            fqn = f"{prefix}.{name}" if prefix else name
            if (
                isinstance(child, nn.Linear)
                and name != "lm_head"
                and child.in_features % 16 == 0
                and child.out_features % 16 == 0
            ):
                setattr(module, name, CachedFP8Linear(child, use_fast_accum=use_fast_accum))
                replaced += 1
            else:
                _recurse(child, fqn)

    _recurse(model)
    return replaced


@torch.no_grad()
def refresh_fp8_weights(model: nn.Module) -> None:
    """Refresh cached FP8 weight tensors once after each optimizer step."""
    for mod in model.modules():
        if isinstance(mod, CachedFP8Linear):
            mod.refresh_weight_cache()
