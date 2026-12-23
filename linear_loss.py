"""Memory-bounded linear cross-entropy with first-order gradients."""

import math

import torch
import torch.nn.functional as F


class _LinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, mask, chunk_size):
        device_type = hidden.device.type
        compute_dtype = (torch.get_autocast_dtype(device_type)
                         if torch.is_autocast_enabled(device_type) else hidden.dtype)
        if compute_dtype == torch.float16:
            raise RuntimeError("linear-chunked requires BF16 or FP32 to preserve small gradients")
        if compute_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("linear-chunked supports FP32 and BF16")
        need_hidden, need_weight = ctx.needs_input_grad[:2]
        # Explicit casts mirror the linear layer's autocast behavior.
        with torch.autocast(device_type, enabled=False):
            w = weight.to(compute_dtype)
            valid = targets != -100
            safe_targets = targets.masked_fill(~valid, 0)
            if mask is None:
                token_weights = valid.float()
                denom = token_weights.sum().clamp_min(1)
            else:
                token_weights = mask.float() * valid
                denom = mask.float().sum().clamp_min(1)
            token_weights = token_weights / denom
            grad_hidden = torch.empty_like(hidden) if need_hidden else None
            grad_weight = torch.zeros_like(weight, dtype=torch.float32) if need_weight else None
            loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
            for start in range(0, hidden.size(0), chunk_size):
                end = min(start + chunk_size, hidden.size(0))
                h = hidden[start:end].to(compute_dtype)
                logits = F.linear(h, w)
                log_probs = F.log_softmax(logits.float(), dim=-1)
                labels = safe_targets[start:end, None]
                weights = token_weights[start:end]
                loss -= (log_probs.gather(1, labels).squeeze(1) * weights).sum()
                if need_hidden or need_weight:
                    dlogits = log_probs.exp_()
                    dlogits.scatter_add_(1, labels, -torch.ones_like(labels, dtype=dlogits.dtype))
                    dlogits.mul_(weights[:, None])
                    dlogits = dlogits.to(compute_dtype)
                    if need_hidden:
                        grad_hidden[start:end] = (dlogits @ w).to(hidden.dtype)
                    if need_weight:
                        grad_weight.add_((dlogits.T @ h).float())
        ctx.save_for_backward(grad_hidden, grad_weight)
        ctx.weight_dtype = weight.dtype
        return loss

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        grad_hidden, grad_weight = ctx.saved_tensors
        if grad_hidden is not None:
            grad_hidden = (grad_hidden.float() * grad_output).to(grad_hidden.dtype)
        if grad_weight is not None:
            grad_weight = (grad_weight * grad_output).to(ctx.weight_dtype)
        return grad_hidden, grad_weight, None, None, None


def linear_chunked_cross_entropy(hidden, weight, targets, mask=None, chunk_size=None):
    """Compute mean cross-entropy without retaining full logits.

    First-order gradients are computed during forward and scaled during
    backward. BF16 and FP32 are supported. Higher-order gradients are unsupported.
    """
    if hidden.ndim != 2 or weight.ndim != 2 or targets.shape != hidden.shape[:1]:
        raise ValueError("expected hidden [tokens, width], weight [vocab, width], targets [tokens]")
    if mask is not None and mask.shape != targets.shape:
        raise ValueError("mask must match targets")
    if chunk_size is None:
        chunk_size = max(1, min(4096, (1 << 26) // weight.size(0)))
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    return _LinearCrossEntropy.apply(hidden, weight, targets, mask, chunk_size)


_HAS_TRITON = False
try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None


if _HAS_TRITON:
    @triton.jit
    def _fused_ce_fwd_bwd_kernel(
        logits_ptr,
        targets_ptr,
        weights_ptr,
        loss_ptr,
        stride_lm,
        V,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        w = tl.load(weights_ptr + row).to(tl.float32)
        tgt = tl.load(targets_ptr + row).to(tl.int64)
        row_ptr = logits_ptr + row * stride_lm

        # Pass 1: online max and sum-exp in FP32
        m_i = -float("inf")
        d_i = 0.0
        for off in range(0, V, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            mask = cols < V
            x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
            m_new = tl.maximum(m_i, tl.max(x, axis=0))
            d_i = d_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
            m_i = m_new
        lse = m_i + tl.log(d_i)

        tgt_valid = (tgt >= 0) & (tgt < V)
        tgt_logit = tl.load(row_ptr + tgt, mask=tgt_valid, other=0.0).to(tl.float32)
        tl.store(loss_ptr + row, (lse - tgt_logit) * w)

        # Pass 2: overwrite BF16 logits in-place with dlogits = (softmax - one_hot) * w
        for off in range(0, V, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            mask = cols < V
            x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
            prob = tl.exp(x - lse)
            is_tgt = (cols == tgt).to(tl.float32)
            grad = (prob - is_tgt) * w
            tl.store(row_ptr + cols, grad.to(tl.bfloat16), mask=mask)


class _FusedTritonLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, mask, chunk_size):
        device = hidden.device
        compute_dtype = (
            torch.get_autocast_dtype(device.type)
            if torch.is_autocast_enabled(device.type)
            else hidden.dtype
        )
        if not (_HAS_TRITON and hidden.is_cuda and compute_dtype == torch.bfloat16):
            return _LinearCrossEntropy.forward(ctx, hidden, weight, targets, mask, chunk_size)

        need_hidden, need_weight = ctx.needs_input_grad[:2]
        n_tok, vocab_size = hidden.size(0), weight.size(0)
        with torch.autocast(device.type, enabled=False):
            w_bf16 = weight.to(torch.bfloat16)
            valid = (targets != -100) & (targets >= 0) & (targets < vocab_size)
            safe_targets = targets.masked_fill(~valid, 0).contiguous()
            if mask is None:
                token_weights = valid.float()
                denom = token_weights.sum().clamp_min(1.0)
            else:
                token_weights = mask.float() * valid
                denom = mask.float().sum().clamp_min(1.0)
            token_weights = (token_weights / denom).contiguous()

            grad_hidden = torch.empty_like(hidden) if need_hidden else None
            grad_weight = torch.zeros_like(weight, dtype=torch.float32) if need_weight else None
            loss_sum = torch.zeros((), device=device, dtype=torch.float32)
            row_losses = torch.empty((min(chunk_size, n_tok),), device=device, dtype=torch.float32)

            for start in range(0, n_tok, chunk_size):
                end = min(start + chunk_size, n_tok)
                m = end - start
                h_c = hidden[start:end].to(torch.bfloat16)
                logits = F.linear(h_c, w_bf16)  # (m, V) BF16
                rl = row_losses[:m]
                _fused_ce_fwd_bwd_kernel[(m,)](
                    logits,
                    safe_targets[start:end],
                    token_weights[start:end],
                    rl,
                    logits.stride(0),
                    vocab_size,
                    BLOCK_V=2048,
                )
                loss_sum.add_(rl.sum())
                # logits now holds dlogits in BF16 in-place
                if need_hidden:
                    grad_hidden[start:end] = (logits @ w_bf16).to(hidden.dtype)
                if need_weight:
                    grad_weight.add_((logits.T @ h_c).float())

        ctx.save_for_backward(grad_hidden, grad_weight)
        ctx.weight_dtype = weight.dtype
        return loss_sum

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        grad_hidden, grad_weight = ctx.saved_tensors
        if grad_hidden is not None:
            grad_hidden = (grad_hidden.float() * grad_output).to(grad_hidden.dtype)
        if grad_weight is not None:
            grad_weight = (grad_weight * grad_output).to(ctx.weight_dtype)
        return grad_hidden, grad_weight, None, None, None


def fused_linear_cross_entropy(hidden, weight, targets, mask=None, chunk_size=2048):
    """Fused in-place Triton linear cross-entropy for BF16 CUDA training.

    Computes exact FP32 online log-sum-exp, NLL loss, and BF16 dlogits in-place
    with zero retained (B*T, V) logits tensor for backward.
    """
    if hidden.ndim != 2 or weight.ndim != 2 or targets.shape != hidden.shape[:1]:
        raise ValueError("expected hidden [tokens, width], weight [vocab, width], targets [tokens]")
    if mask is not None and mask.shape != targets.shape:
        raise ValueError("mask must match targets")
    if chunk_size is None or chunk_size < 1:
        chunk_size = 2048
    if not (_HAS_TRITON and hidden.is_cuda):
        return linear_chunked_cross_entropy(hidden, weight, targets, mask, chunk_size)
    return _FusedTritonLinearCE.apply(hidden, weight, targets, mask, chunk_size)
