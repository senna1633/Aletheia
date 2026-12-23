# model.py
"""Modern GPT: RMSNorm, SwiGLU, QK-Norm, Residual Scaling, Flash SDPA, KV-cache."""
import inspect
import math
from dataclasses import dataclass

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class _CompActLinearFn(torch.autograd.Function):
    """Exact linear forward with random-projection compressed saved input activations.

    Compresses saved (B*T, d) input activations to (B*T, r) during forward using a
    random projection matrix P of shape (d, r) scaled by 1/sqrt(r). In backward,
    reconstructs x_hat = x_comp @ P.T for grad_weight while keeping grad_input exact.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        proj: torch.Tensor,
    ) -> torch.Tensor:
        out = F.linear(x, weight, bias)
        x_2d = x.reshape(-1, x.size(-1))
        x_comp = torch.matmul(x_2d, proj)
        ctx.save_for_backward(x_comp, weight, proj)
        ctx.x_shape = x.shape
        ctx.has_bias = bias is not None
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_comp, weight, proj = ctx.saved_tensors
        x_shape = ctx.x_shape
        has_bias = ctx.has_bias
        grad_2d = grad_output.reshape(-1, grad_output.size(-1))

        grad_input = None
        if ctx.needs_input_grad[0]:
            grad_input = torch.matmul(grad_2d, weight.to(grad_2d.dtype)).reshape(x_shape)

        grad_weight = None
        if ctx.needs_input_grad[1]:
            proj_dt = proj.to(grad_2d.dtype)
            x_comp_dt = x_comp.to(grad_2d.dtype)
            x_hat = torch.matmul(x_comp_dt, proj_dt.t())
            grad_weight = torch.matmul(grad_2d.t(), x_hat).to(weight.dtype)

        grad_bias = None
        if has_bias and ctx.needs_input_grad[2]:
            grad_bias = grad_2d.sum(dim=0)

        return grad_input, grad_weight, grad_bias, None


class CompActState:
    """Shared cache of non-persistent random projection matrices for CompAct."""

    def __init__(self, rank: int = 0):
        self.rank = max(0, int(rank))
        self._projs: Dict[Tuple[int, int, torch.device, torch.dtype], torch.Tensor] = {}
        self.version = 0

    def get_proj(self, in_features: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (in_features, self.rank, device, dtype)
        proj = self._projs.get(key)
        if proj is None:
            g = torch.Generator(device="cpu")
            g.manual_seed(1337 + self.version * 7919 + in_features * 31)
            scale = 1.0 / math.sqrt(float(self.rank))
            proj_cpu = torch.randn((in_features, self.rank), generator=g, dtype=torch.float32) * scale
            proj = proj_cpu.to(device=device, dtype=dtype)
            self._projs[key] = proj
        return proj

    def refresh(self, seed: Optional[int] = None) -> None:
        self.version = (self.version + 1) if seed is None else int(seed)
        self._projs.clear()


def _compact_linear(
    linear: nn.Linear,
    x: torch.Tensor,
    compact_state: Optional[CompActState],
) -> torch.Tensor:
    if (
        compact_state is None
        or compact_state.rank <= 0
        or not linear.training
        or not torch.is_grad_enabled()
        or compact_state.rank >= x.size(-1)
        or not (x.requires_grad or linear.weight.requires_grad)
    ):
        return linear(x)
    proj = compact_state.get_proj(x.size(-1), x.device, x.dtype)
    return _CompActLinearFn.apply(x, linear.weight, linear.bias, proj)


def kronecker_doubly_stochastic_apply(h: torch.Tensor, alphas: torch.Tensor) -> torch.Tensor:
    """Apply H_res = kron(M_0, ..., M_{k-1}) to h of shape (B, T, N, C) without Sinkhorn-Knopp.

    Each 2x2 factor is M(a) = [[a, 1-a], [1-a, a]] with a in (0, 1), which is strictly
    doubly stochastic. The Kronecker product of doubly stochastic matrices is strictly
    doubly stochastic and preserves residual stream norms.
    """
    b, t, n, c = h.shape
    k = alphas.size(-1)
    out = h
    for factor in range(k):
        a = alphas[..., factor].to(out.dtype).unsqueeze(-1).unsqueeze(-1)  # (B, T, 1, 1)
        one_minus_a = 1.0 - a
        # Pairwise mixing along axis of stride 2^factor
        step = 1 << factor
        groups = n // (2 * step)
        v = out.view(b, t, groups, 2, step, c)
        v0 = v[:, :, :, 0, :, :]
        v1 = v[:, :, :, 1, :, :]
        a_v = a.view(b, t, 1, 1, 1)
        oa_v = one_minus_a.view(b, t, 1, 1, 1)
        m0 = a_v * v0 + oa_v * v1
        m1 = oa_v * v0 + a_v * v1
        out = torch.stack((m0, m1), dim=3).view(b, t, n, c)
    return out


class KromHC(nn.Module):
    """Kronecker Manifold-Constrained Hyper-Connection (KromHC / mHC) for N=2^k streams.

    Computes:
      - Pre-mapping:  x_in = sum_i H_pre[i] * RMSNorm(H[i])  (Sigmoid gate, sum ~1 at init)
      - Post-mapping: H_post = 2 * Sigmoid(...)              (1.0 at init)
      - Residual mix: H_res = kron(M_1, ..., M_k)            (exact 2x2 doubly stochastic factors)
    """

    def __init__(self, n_embd: int, n_streams: int, use_checkpoint: bool = False):
        super().__init__()
        if n_streams < 2 or (n_streams & (n_streams - 1)) != 0:
            raise ValueError(f"n_streams must be a power of 2 >= 2, got {n_streams}")
        self.n_embd = n_embd
        self.n_streams = n_streams
        self.n_factors = int(round(math.log2(n_streams)))
        self.use_checkpoint = bool(use_checkpoint)

        self.norm = RMSNorm(n_embd)
        # Dynamic low-cost projections from pooled normalized stream representation
        self.pre_proj = nn.Linear(n_embd, n_streams, bias=False)
        self.post_proj = nn.Linear(n_embd, n_streams, bias=False)
        self.res_proj = nn.Linear(n_embd, self.n_factors, bias=False)

        nn.init.zeros_(self.pre_proj.weight)
        nn.init.zeros_(self.post_proj.weight)
        nn.init.zeros_(self.res_proj.weight)

        # Init biases: H_pre ~ 1/N (sum ~ 1), H_post = 1.0, H_res ~ I_N (alpha ~ 0.953)
        pre_init = math.log(1.0 / max(1, n_streams - 1))
        self.pre_bias = nn.Parameter(torch.full((n_streams,), pre_init))
        self.post_bias = nn.Parameter(torch.zeros(n_streams))
        self.res_bias = nn.Parameter(torch.full((self.n_factors,), 3.0))

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.pre_proj.weight)
        nn.init.zeros_(self.post_proj.weight)
        nn.init.zeros_(self.res_proj.weight)
        pre_init = math.log(1.0 / max(1, self.n_streams - 1))
        nn.init.constant_(self.pre_bias, pre_init)
        nn.init.zeros_(self.post_bias)
        nn.init.constant_(self.res_bias, 3.0)
        nn.init.ones_(self.norm.weight)

    def _pre_impl(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # h: (B, T, N, C)
        h_norm = self.norm(h)
        pooled = h_norm.mean(dim=2)  # (B, T, C)
        h_pre = torch.sigmoid(self.pre_proj(pooled) + self.pre_bias)  # (B, T, N)
        h_post = 2.0 * torch.sigmoid(self.post_proj(pooled) + self.post_bias)  # (B, T, N)
        alphas = torch.sigmoid(self.res_proj(pooled) + self.res_bias)  # (B, T, k)
        x_in = torch.sum(h_pre.unsqueeze(-1).to(h_norm.dtype) * h_norm, dim=2)  # (B, T, C)
        return x_in, h_post, alphas

    def _post_impl(
        self,
        h: torch.Tensor,
        branch_out: torch.Tensor,
        h_post: torch.Tensor,
        alphas: torch.Tensor,
        resid_scale: float,
    ) -> torch.Tensor:
        h_mixed = kronecker_doubly_stochastic_apply(h, alphas)
        delta = h_post.unsqueeze(-1).to(branch_out.dtype) * (branch_out * resid_scale).unsqueeze(2)
        return h_mixed + delta

    def pre(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(self._pre_impl, h, use_reentrant=False)
        return self._pre_impl(h)

    def post(
        self,
        h: torch.Tensor,
        branch_out: torch.Tensor,
        h_post: torch.Tensor,
        alphas: torch.Tensor,
        resid_scale: float,
    ) -> torch.Tensor:
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(self._post_impl, h, branch_out, h_post, alphas, resid_scale, use_reentrant=False)
        return self._post_impl(h, branch_out, h_post, alphas, resid_scale)

try:
    _SDPA_HAS_ENABLE_GQA = "enable_gqa" in inspect.signature(F.scaled_dot_product_attention).parameters
except ValueError:
    _SDPA_HAS_ENABLE_GQA = True
_NATIVE_GQA_CACHE = {}
_LOCAL_MASK_CACHE = {}


def _can_use_native_gqa(device, dtype, n_head, n_kv_head, hd):
    """Probe whether Flash/MemEfficient SDPA supports native enable_gqa without falling back to Math."""
    if not _SDPA_HAS_ENABLE_GQA or device.type != "cuda":
        return False
    key = (device.index or 0, dtype, n_head, n_kv_head, hd)
    if key in _NATIVE_GQA_CACHE:
        return _NATIVE_GQA_CACHE[key]
    supported = False
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        q = torch.empty((1, n_head, 16, hd), device=device, dtype=dtype)
        k = torch.empty((1, n_kv_head, 16, hd), device=device, dtype=dtype)
        v = torch.empty((1, n_kv_head, 16, hd), device=device, dtype=dtype)
        with torch.no_grad(), sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        supported = True
    except Exception:
        supported = False
    _NATIVE_GQA_CACHE[key] = supported
    return supported


@dataclass
class GPTConfig:
    vocab_size: int = 8192
    block_size: int = 1024
    n_layer: int = 24
    n_head: int = 16
    n_embd: int = 1024
    n_kv_head: int = 0
    mlp_hidden: int = 0
    position_encoding: str = "learned"
    rope_theta: float = 500000.0
    local_window: int = 0  # 0 keeps all layers global
    global_every: int = 6
    loss_backend: str = "chunked"
    loss_chunk_tokens: int = 0  # 0 selects a bounded default for linear-chunked
    local_backend: str = "chunked"
    fuse_mlp: bool = False  # fuse SwiGLU gate+up into one matmul (changes parameter layout!)
    zero_init_proj: bool = False  # zero-init attn.proj and mlp.w3 (init only: no effect on loaded weights)
    mhc_streams: int = 1  # 1 = standard residual stream; >1 (e.g. 4) = KromHC hyper-connections
    mhc_checkpoint: bool = False  # recompute mHC interaction layers in backward to save VRAM
    compact_rank: int = 0  # 0 = off; >0 = CompAct random-projection activation compression rank

    def __post_init__(self):
        if self.vocab_size < 1:
            raise ValueError("vocab_size must be positive")
        if self.n_layer < 1:
            raise ValueError("n_layer must be positive")
        if self.n_embd < 1:
            raise ValueError("n_embd must be positive")
        if self.block_size < 1:
            raise ValueError("block_size must be positive")
        if self.n_head < 1 or self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by a positive n_head")
        if self.n_kv_head < 0 or (self.n_kv_head and self.n_head % self.n_kv_head):
            raise ValueError("n_kv_head must be zero or divide n_head")
        if self.mlp_hidden < 0:
            raise ValueError("mlp_hidden must be non-negative")
        if self.position_encoding not in ("learned", "rope"):
            raise ValueError("position_encoding must be 'learned' or 'rope'")
        if self.rope_theta <= 0:
            raise ValueError("rope_theta must be positive")
        if self.local_window < 0 or self.global_every < 2:
            raise ValueError("local_window must be non-negative and global_every at least 2")
        if self.loss_backend not in ("chunked", "linear-chunked", "fused-ce", "cce"):
            raise ValueError("loss_backend must be chunked, linear-chunked, fused-ce or cce")
        if self.loss_chunk_tokens < 0:
            raise ValueError("loss_chunk_tokens must be non-negative")
        if self.local_backend not in ("chunked", "flash-attn", "flex"):
            raise ValueError("local_backend must be chunked, flash-attn or flex")
        if self.mhc_streams < 1 or (self.mhc_streams & (self.mhc_streams - 1)) != 0:
            raise ValueError("mhc_streams must be a positive power of 2 (e.g. 1, 2, 4)")
        if self.compact_rank < 0:
            raise ValueError("compact_rank must be non-negative")


PRESETS = {
    "baby":   dict(n_layer=8,  n_head=8,  n_embd=512),   # 36.2M params (16K vocab, tied)
    "small":  dict(n_layer=12, n_head=12, n_embd=768),   # 98.3M params (16K vocab, tied)
    "287m":   dict(n_layer=24, n_head=16, n_kv_head=4, n_embd=1024,
                   position_encoding="rope"),            # 287.4M params (legacy 350m layout, 16K vocab, RoPE + 4:1 GQA)
    "medium": dict(n_layer=24, n_head=16, n_embd=1024),  # 326.2M params (16K vocab, tied)
    "350m":   dict(n_layer=26, n_head=16, n_kv_head=4, n_embd=1024,
                   mlp_hidden=3328, position_encoding="rope"),  # 350.8M params (16K vocab, RoPE + 4:1 GQA)
    "large":  dict(n_layer=36, n_head=20, n_embd=1280),  # 753.8M params (16K vocab, tied)
    "775m":   dict(n_layer=37, n_head=20, n_kv_head=4, n_embd=1280,
                   mlp_hidden=4288, position_encoding="rope"),  # 775.8M params (16K vocab, RoPE + 5:1 GQA)
    "2b":     dict(n_layer=28, n_head=20, n_kv_head=5, n_embd=2560,
                   position_encoding="rope"),            # 1.987B params (16K vocab, RoPE + 4:1 GQA)
}


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization. Faster and standard in modern LLMs."""
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        if hasattr(F, "rms_norm"):
            w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            return F.rms_norm(x, (x.size(-1),), w, self.eps)
        x_fp32 = x.float()
        rms = x_fp32.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x_fp32 * rms).to(x.dtype) * self.weight.to(x.dtype)


def local_causal_attention(q, k, v, window, offset=0, chunk_size=256, enable_gqa=False):
    """Causal sliding attention using bounded rectangular SDPA chunks.

    Inputs have matching head counts. The window includes the current token.
    """
    length = q.size(-2)
    kwargs = {"enable_gqa": True} if enable_gqa else {}
    if offset == 0 and length <= window:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, **kwargs)
    if length == 1:
        return F.scaled_dot_product_attention(q, k[..., -window:, :], v[..., -window:, :], **kwargs)
    outputs = []
    for start in range(0, length, chunk_size):
        end = min(start + chunk_size, length)
        q_start, q_end = offset + start, offset + end
        k_start = max(0, q_start - window + 1)
        # Reuse cached masks across calls/layers keyed by device and relative geometry.
        key = (q.device, q_end - q_start, q_end - k_start, q_start - k_start, window)
        mask = _LOCAL_MASK_CACHE.get(key)
        if mask is None:
            qi = torch.arange(key[1], device=q.device)[:, None] + key[3]
            ki = torch.arange(key[2], device=q.device)[None, :]
            mask = (ki <= qi) & (ki > qi - window)
            if len(_LOCAL_MASK_CACHE) >= 64:
                _LOCAL_MASK_CACHE.clear()
            _LOCAL_MASK_CACHE[key] = mask
        outputs.append(F.scaled_dot_product_attention(
            q[..., start:end, :], k[..., k_start:q_end, :], v[..., k_start:q_end, :],
            attn_mask=mask, **kwargs,
        ))
    return torch.cat(outputs, dim=-2)


class Attention(nn.Module):
    def __init__(self, cfg, local_window=0):
        super().__init__()
        self.local_window = local_window
        self.local_backend = cfg.local_backend
        assert cfg.n_embd % cfg.n_head == 0, \
            f"n_embd={cfg.n_embd} must be divisible by n_head={cfg.n_head}"
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head or cfg.n_head
        assert self.n_head % self.n_kv_head == 0, \
            f"n_head={self.n_head} must be divisible by n_kv_head={self.n_kv_head}"
        self.n_rep = self.n_head // self.n_kv_head
        self.n_embd = cfg.n_embd
        self.hd = cfg.n_embd // cfg.n_head
        self.position_encoding = cfg.position_encoding
        self.rope_theta = cfg.rope_theta

        qkv_size = cfg.n_embd + 2 * self.n_kv_head * self.hd
        self.qkv = nn.Linear(cfg.n_embd, qkv_size, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

        # QK-Norm: prevents attention logits from blowing up in deeper models
        self.q_norm = RMSNorm(self.hd)
        self.k_norm = RMSNorm(self.hd)
        self._rope_cos = None
        self._rope_sin = None
        self._rope_len = 0
        self._use_native_gqa = None
        self._compact_state: Optional[CompActState] = None

    def configure_gqa(self, device, dtype):
        """Resolve native GQA support eagerly before torch.compile traces forward()."""
        if self.n_rep <= 1:
            self._use_native_gqa = False
        else:
            self._use_native_gqa = _can_use_native_gqa(
                device, dtype, self.n_head, self.n_kv_head, self.hd
            )

    def forward(self, x, past_kv=None, use_cache=False, pos_offset=None):
        B, T, C = x.shape
        q_size = self.n_embd
        kv_size = self.n_kv_head * self.hd
        q, k, v = _compact_linear(self.qkv, x, self._compact_state).split((q_size, kv_size, kv_size), dim=-1)

        q = q.view(B, T, self.n_head, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_kv_head, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_kv_head, self.hd).transpose(1, 2)

        # Apply QK norm
        q = self.q_norm(q)
        k = self.k_norm(k)

        cache_len = past_kv[0].size(2) if past_kv is not None else 0
        rope_offset = cache_len if pos_offset is None else pos_offset
        if self.position_encoding == "rope":
            if self.hd % 2:
                raise ValueError(f"RoPE requires an even head dimension, got {self.hd}")
            cos, sin = self._rope_angles(rope_offset + T, x.device, q.dtype)
            if rope_offset:
                cos = cos[:, :, rope_offset:rope_offset + T, :]
                sin = sin[:, :, rope_offset:rope_offset + T, :]
            q = self._apply_rope(q, cos, sin)
            k = self._apply_rope(k, cos, sin)

        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        if use_cache:
            # Keep KV cache bounded on sliding-window layers during long decoding
            if self.local_window and k.size(2) > self.local_window:
                present_kv = (k[:, :, -self.local_window:, :], v[:, :, -self.local_window:, :])
            else:
                present_kv = (k, v)
        else:
            present_kv = None

        if (self.local_window and self.local_backend == "flex" and self.training
                and q.is_cuda and cache_len == 0):
            from flex_local_attention import flex_local_attention
            y = flex_local_attention(q, k, v, self.local_window)
            out = _compact_linear(self.proj, y.transpose(1, 2).contiguous().view(B, T, C), self._compact_state)
            return (out, present_kv) if use_cache else out

        if self.local_window and self.local_backend == "flash-attn" and cache_len == 0:
            flash_attn_func = None
            if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
                try:
                    from flash_attn import flash_attn_func
                except ImportError:
                    pass
            if flash_attn_func is not None:
                y = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                    causal=True, window_size=(self.local_window - 1, 0))
                out = _compact_linear(self.proj, y.reshape(B, T, C), self._compact_state)
                return (out, present_kv) if use_cache else out
            if self.training:
                raise RuntimeError("flash-attn requires CUDA FP16/BF16 and the flash-attn package; "
                                   "use local_backend=chunked")

        # Use native GQA when Flash/MemEfficient SDPA supports it; otherwise expand explicitly
        # so builds where enable_gqa=True falls back to Math SDPA never OOM.
        if self.n_rep <= 1:
            use_native_gqa = False
        elif self._use_native_gqa is not None:
            use_native_gqa = self._use_native_gqa
        else:
            is_compiling = hasattr(torch, "compiler") and torch.compiler.is_compiling()
            use_native_gqa = (
                not is_compiling
                and _can_use_native_gqa(q.device, q.dtype, self.n_head, self.n_kv_head, self.hd)
            )
            if not is_compiling and q.device.type == "cuda":
                self._use_native_gqa = use_native_gqa
        if self.n_rep > 1 and not use_native_gqa:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        sdpa_kwargs = {"enable_gqa": True} if use_native_gqa else {}
        if self.local_window:
            y = local_causal_attention(q, k, v, self.local_window, cache_len,
                                       enable_gqa=use_native_gqa)
        elif cache_len == 0:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, **sdpa_kwargs)
        elif T == 1:
            # Single decode token attends to all cached past tokens plus itself
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False, **sdpa_kwargs)
        else:
            # Multi-token chunked prefill with cache: bottom-right causal alignment
            total_k = k.size(2)
            attn_mask = torch.ones((T, total_k), device=q.device, dtype=torch.bool).tril(diagonal=cache_len)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, **sdpa_kwargs)

        out = _compact_linear(self.proj, y.transpose(1, 2).contiguous().view(B, T, C), self._compact_state)
        if use_cache:
            return out, present_kv
        return out

    def _rope_angles(self, seq_len, device, dtype):
        # Always store RoPE tables in FP32 to avoid 7-bit BF16 phase drift at 32K+ context.
        if (
            self._rope_cos is None
            or self._rope_len < seq_len
            or self._rope_cos.device != device
        ):
            positions = torch.arange(seq_len, device=device, dtype=torch.float32)
            inv_freq = 1.0 / (
                self.rope_theta
                ** (torch.arange(0, self.hd, 2, device=device, dtype=torch.float32) / self.hd)
            )
            angles = torch.outer(positions, inv_freq)
            self._rope_cos = angles.cos()[None, None, :, :]
            self._rope_sin = angles.sin()[None, None, :, :]
            self._rope_len = seq_len
        return self._rope_cos[:, :, :seq_len, :], self._rope_sin[:, :, :seq_len, :]

    @staticmethod
    def _apply_rope(x, cos, sin):
        x_dtype = x.dtype
        x_fp = x.float()
        x1, x2 = x_fp[..., :x_fp.size(-1) // 2], x_fp[..., x_fp.size(-1) // 2:]
        out = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
        return out.to(dtype=x_dtype)


class SwiGLU(nn.Module):
    """SwiGLU MLP. Noticeably better quality than standard GELU."""
    def __init__(self, cfg):
        super().__init__()
        # Hidden dim is typically 8/3 * n_embd, rounded to multiple of 256 for tensor core efficiency
        if cfg.mlp_hidden > 0:
            hidden = cfg.mlp_hidden
        else:
            hidden = int(8 * cfg.n_embd / 3)
            hidden = 256 * ((hidden + 255) // 256)

        self.fused = bool(getattr(cfg, "fuse_mlp", False))
        if self.fused:
            # one wide matmul instead of two: [gate | up]. NOT checkpoint-compatible with the unfused layout.
            self.w12 = nn.Linear(cfg.n_embd, 2 * hidden, bias=False)
        else:
            self.w1 = nn.Linear(cfg.n_embd, hidden, bias=False)  # gate
            self.w2 = nn.Linear(cfg.n_embd, hidden, bias=False)  # up
        self.w3 = nn.Linear(hidden, cfg.n_embd, bias=False)  # down
        self._compact_state: Optional[CompActState] = None

    def _act(self, x):
        if self.fused:
            gate, up = _compact_linear(self.w12, x, self._compact_state).chunk(2, dim=-1)
            return F.silu(gate) * up
        return F.silu(_compact_linear(self.w1, x, self._compact_state)) * _compact_linear(self.w2, x, self._compact_state)

    def forward(self, x):
        if x.size(1) <= 4096:
            return _compact_linear(self.w3, self._act(x), self._compact_state)
        return torch.cat([_compact_linear(self.w3, self._act(c), self._compact_state) for c in x.split(4096, dim=1)], dim=1)


class Block(nn.Module):
    def __init__(self, cfg, layer_index=0):
        super().__init__()
        self.mhc_streams = int(getattr(cfg, "mhc_streams", 1))
        self.ln1 = RMSNorm(cfg.n_embd)
        is_global = (layer_index + 1) % cfg.global_every == 0 or layer_index == cfg.n_layer - 1
        self.attn = Attention(cfg, local_window=0 if is_global else cfg.local_window)
        self.ln2 = RMSNorm(cfg.n_embd)
        self.mlp = SwiGLU(cfg)

        # Optional KromHC / mHC hyper-connections (only created when mhc_streams > 1)
        if self.mhc_streams > 1:
            use_ckpt = bool(getattr(cfg, "mhc_checkpoint", False))
            self.mhc1 = KromHC(cfg.n_embd, self.mhc_streams, use_checkpoint=use_ckpt)
            self.mhc2 = KromHC(cfg.n_embd, self.mhc_streams, use_checkpoint=use_ckpt)

        # Residual scaling: stabilizes training for deeper networks
        self.resid_scale = 1.0 / math.sqrt(cfg.n_layer)

    def forward(self, x, past_kv=None, use_cache=False, pos_offset=None):
        if self.mhc_streams > 1:
            # x: (B, T, N, C)
            a_in, h_post1, alphas1 = self.mhc1.pre(x)
            if use_cache:
                a, present_kv = self.attn(self.ln1(a_in), past_kv=past_kv, use_cache=True, pos_offset=pos_offset)
            else:
                a = self.attn(self.ln1(a_in))
            x = self.mhc1.post(x, a, h_post1, alphas1, self.resid_scale)

            m_in, h_post2, alphas2 = self.mhc2.pre(x)
            m = self.mlp(self.ln2(m_in))
            x = self.mhc2.post(x, m, h_post2, alphas2, self.resid_scale)
            return (x, present_kv) if use_cache else x

        if use_cache:
            a, present_kv = self.attn(self.ln1(x), past_kv=past_kv, use_cache=True, pos_offset=pos_offset)
            x = x + a * self.resid_scale
            x = x + self.mlp(self.ln2(x)) * self.resid_scale
            return x, present_kv
        x = x + self.attn(self.ln1(x)) * self.resid_scale
        x = x + self.mlp(self.ln2(x)) * self.resid_scale
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.config = cfg  # alias for HF-style access used by generate()
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = (nn.Embedding(cfg.block_size, cfg.n_embd)
                    if cfg.position_encoding == "learned" else None)
        self.blocks = nn.Sequential(*[Block(cfg, i) for i in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # weight tying
        self.apply(self._init)
        if getattr(cfg, "mhc_streams", 1) > 1:
            for block in self.blocks:
                block.mhc1.reset_parameters()
                block.mhc2.reset_parameters()
        if getattr(cfg, "zero_init_proj", False):
            # every block starts as the identity; the residual outputs learn their way in
            for block in self.blocks:
                nn.init.zeros_(block.attn.proj.weight)
                nn.init.zeros_(block.mlp.w3.weight)
        # CompAct random-projection activation compression (non-persistent; state_dict untouched)
        self.mhc_streams = int(getattr(cfg, "mhc_streams", 1))
        self.compact_state = CompActState(getattr(cfg, "compact_rank", 0))
        if self.compact_state.rank > 0:
            for block in self.blocks:
                block.attn._compact_state = self.compact_state
                block.mlp._compact_state = self.compact_state
        # 0 = off, 1 = every block, 2 = every other block. Selective buys back
        # half the recompute cost while still freeing enough activations to
        # raise micro-batch, which is what actually starves the GPU here.
        self.checkpoint_stride = 0

    def refresh_compact_projections(self, seed: Optional[int] = None) -> None:
        """Refresh CompAct random projection matrices P."""
        self.compact_state.refresh(seed=seed)

    def gradient_checkpointing_enable(self):
        self.checkpoint_stride = 1

    def gradient_checkpointing_disable(self):
        self.checkpoint_stride = 0

    def set_checkpoint_stride(self, stride):
        self.checkpoint_stride = max(0, int(stride))

    def configure_gqa(self, device, dtype):
        """Prepare attention and share identical RoPE tables before compilation."""
        rope_source = None
        for block in self.blocks:
            attn = block.attn
            attn.configure_gqa(device, dtype)
            # build the RoPE tables once up front (full block_size): keeps torch.compile guards
            # stable (no None -> tensor recompile on the first step) and skips per-forward rebuild checks
            if attn.position_encoding == "rope" and attn.hd % 2 == 0:
                if rope_source is None:
                    attn._rope_angles(self.cfg.block_size, device, dtype)
                    rope_source = attn
                else:
                    # All blocks in this GPT share the same head dimension and theta.
                    attn._rope_cos = rope_source._rope_cos
                    attn._rope_sin = rope_source._rope_sin
                    attn._rope_len = rope_source._rope_len

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def _chunked_cross_entropy(self, hidden, targets, mask=None, chunk_size=None):
        """Compute lm_head + cross-entropy in token chunks to avoid materializing full (B*T, V) logits."""
        h = hidden.reshape(-1, hidden.size(-1))
        t = targets.reshape(-1)
        m = mask.reshape(-1) if mask is not None else None
        if self.cfg.loss_backend == "fused-ce" and self.training and torch.is_grad_enabled():
            from linear_loss import fused_linear_cross_entropy
            return fused_linear_cross_entropy(
                h, self.lm_head.weight, t, m, chunk_size or self.cfg.loss_chunk_tokens or 2048
            )
        if self.cfg.loss_backend == "linear-chunked" and self.training and torch.is_grad_enabled():
            from linear_loss import linear_chunked_cross_entropy
            return linear_chunked_cross_entropy(
                h, self.lm_head.weight, t, m, chunk_size or self.cfg.loss_chunk_tokens or None
            )
        if self.cfg.loss_backend == "cce":
            if not h.is_cuda:
                raise RuntimeError("CCE requires a supported CUDA GPU; use loss_backend=chunked")
            try:
                from cut_cross_entropy import linear_cross_entropy
            except ImportError as exc:
                raise RuntimeError("Install cut-cross-entropy on Linux or use loss_backend=chunked") from exc
            if torch.is_autocast_enabled("cuda"):
                h = h.to(torch.get_autocast_dtype("cuda"))
            if h.dtype not in (torch.float16, torch.bfloat16):
                raise RuntimeError("CCE requires FP16/BF16 activations or CUDA autocast")
            nll = linear_cross_entropy(h, self.lm_head.weight, t, reduction="none", impl="cce",
                                       filter_eps=None, filter_e_grad=False, filter_c_grad=False,
                                       accum_e_fp32=True, accum_c_fp32=True)
            if m is None:
                return nll.mean()
            return (nll * m.float()).sum() / m.sum().clamp(min=1)
        total = h.size(0)
        if chunk_size is None:  # keep each chunk's fp32 logits around 256 MB: small vocab -> fewer chunks
            chunk_size = max(2048, (1 << 26) // self.lm_head.weight.size(0))

        if total <= chunk_size:
            logits = self.lm_head(h)
            if m is None:
                return F.cross_entropy(logits, t, reduction="mean")
            safe_t = torch.where(m > 0, t, torch.zeros_like(t))
            loss = F.cross_entropy(logits, safe_t, reduction="none")
            return (loss * m.float()).sum() / m.sum().clamp(min=1)

        def chunk_loss(hc, tc, mc=None):
            logits_c = self.lm_head(hc)
            if mc is None:
                return F.cross_entropy(logits_c, tc, reduction="sum")
            safe_tc = torch.where(mc > 0, tc, torch.zeros_like(tc))
            return (F.cross_entropy(logits_c, safe_tc, reduction="none") * mc.float()).sum()

        use_ckpt = self.training and torch.is_grad_enabled()
        loss_sum = h.new_zeros((), dtype=torch.float32)
        for i in range(0, total, chunk_size):
            hc = h[i:i + chunk_size]
            tc = t[i:i + chunk_size]
            mc = m[i:i + chunk_size] if m is not None else None
            if use_ckpt:
                part = checkpoint(chunk_loss, hc, tc, mc, use_reentrant=False)
            else:
                part = chunk_loss(hc, tc, mc)
            loss_sum = loss_sum + part

        denom = m.sum().clamp(min=1) if m is not None else total
        return loss_sum / denom

    def forward(self, idx, targets=None, mask=None, past_kv=None, use_cache=False, loss_last_n=None):
        if idx.ndim != 2:
            raise ValueError(f"idx must have shape (batch, sequence), got {tuple(idx.shape)}")
        B, T = idx.shape
        if targets is not None and targets.shape != idx.shape:
            raise ValueError(
                f"targets shape {tuple(targets.shape)} must match idx shape {tuple(idx.shape)}"
            )
        if mask is not None and mask.shape != idx.shape:
            raise ValueError(
                f"mask shape {tuple(mask.shape)} must match idx shape {tuple(idx.shape)}"
            )
        if loss_last_n is not None and (targets is None or not 1 <= loss_last_n <= T):
            raise ValueError("loss_last_n requires targets and must be within the sequence length")
        pos_offset = past_kv[-1][0].size(2) if past_kv and past_kv[-1] is not None else 0
        assert pos_offset + T <= self.cfg.block_size, (
            f"sequence {pos_offset + T} > block_size {self.cfg.block_size}"
        )
        x = self.wte(idx)
        if self.wpe is not None:
            pos = torch.arange(pos_offset, pos_offset + T, device=idx.device)
            x = x + self.wpe(pos)
        if self.mhc_streams > 1:
            x = x.unsqueeze(2).expand(B, T, self.mhc_streams, x.size(-1)).contiguous()
        new_kv = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            layer_past = past_kv[i] if past_kv is not None else None
            if use_cache:
                x, present = block(x, past_kv=layer_past, use_cache=True, pos_offset=pos_offset)
                new_kv.append(present)
            elif self.training and self.checkpoint_stride and i % self.checkpoint_stride == 0:
                # recompute this block in backward instead of storing its activations
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        if self.mhc_streams > 1:
            x = x.mean(dim=2)
        x = self.ln_f(x)
        if targets is not None:
            if loss_last_n is not None:
                x, targets = x[:, -loss_last_n:], targets[:, -loss_last_n:]
                if mask is not None:
                    mask = mask[:, -loss_last_n:]
            return None, self._chunked_cross_entropy(x, targets, mask)
        logits = self.lm_head(x)
        if use_cache:
            return logits, new_kv
        return logits, None


@torch.no_grad()
def generate(model, idx, max_new, temperature=1.0, top_k=None, repetition_penalty=1.0):
    """Generator that yields one new token at a time using KV caching (batch size 1)."""
    if idx.size(0) != 1:
        raise ValueError(f"generate() expects batch size 1, got {idx.size(0)}")
    kv_cache = None
    for _ in range(max_new):
        if kv_cache is None:
            idx_cond = (
                idx if idx.size(1) <= model.config.block_size
                else idx[:, -model.config.block_size:]
            )
        else:
            cached_len = kv_cache[-1][0].size(2)
            if cached_len >= model.config.block_size:
                # Slide window by keeping the most recent block_size - 1 tokens and re-prefilling
                idx_cond = idx[:, -(model.config.block_size - 1):]
                kv_cache = None
            else:
                idx_cond = idx[:, -1:]

        out = model(idx_cond, past_kv=kv_cache, use_cache=True)
        logits, kv_cache = out
        logits = logits[:, -1, :].float()
        if temperature > 0:
            logits = logits / temperature

        # Apply repetition penalty once to each distinct token already in the context
        if repetition_penalty != 1.0:
            seen = torch.unique(idx[0])
            v = logits[0, seen]
            logits[0, seen] = torch.where(v > 0, v / repetition_penalty, v * repetition_penalty)

        if temperature <= 0:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)

        idx = torch.cat((idx, idx_next), dim=1)
        yield idx_next.item()
