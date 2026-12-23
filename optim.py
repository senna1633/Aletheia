"""Optimizer construction shared by pretraining and supervised fine-tuning."""

import math

import torch


class FactoredAdafactor(torch.optim.Optimizer):
    """Fixed-learning-rate Adafactor with factored second moments for matrices."""

    def __init__(self, params, lr, eps=1e-30, beta2_decay=-0.8,
                 clip_threshold=1.0, weight_decay=0.0):
        if lr <= 0:
            raise ValueError("lr must be positive")
        if eps <= 0 or clip_threshold <= 0:
            raise ValueError("eps and clip_threshold must be positive")
        if weight_decay < 0:
            raise ValueError("weight_decay cannot be negative")
        defaults = {
            "lr": lr,
            "eps": eps,
            "beta2_decay": beta2_decay,
            "clip_threshold": clip_threshold,
            "weight_decay": weight_decay,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            step_lr = group["lr"]
            for parameter in group["params"]:
                grad = parameter.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("FactoredAdafactor does not support sparse gradients")

                state = self.state[parameter]
                state["step"] = state.get("step", 0) + 1
                beta2 = 1.0 - state["step"] ** group["beta2_decay"]
                grad = grad.float()
                squared_grad = grad.square().add_(group["eps"])

                if parameter.ndim == 2:
                    row_mean = squared_grad.mean(dim=1, keepdim=True)
                    col_mean = squared_grad.mean(dim=0, keepdim=True)
                    if "row_var" not in state:
                        state["row_var"] = torch.zeros_like(row_mean)
                        state["col_var"] = torch.zeros_like(col_mean)
                    state["row_var"].lerp_(row_mean, 1.0 - beta2)
                    state["col_var"].lerp_(col_mean, 1.0 - beta2)
                    variance = (
                        state["row_var"] * state["col_var"]
                        / state["row_var"].mean().clamp_min(group["eps"])
                    )
                else:
                    if "variance" not in state:
                        state["variance"] = torch.zeros_like(parameter, dtype=torch.float32)
                    state["variance"].lerp_(squared_grad, 1.0 - beta2)
                    variance = state["variance"]

                update = grad * variance.clamp_min(group["eps"]).rsqrt()
                update_rms = update.square().mean().sqrt()
                update.div_(torch.clamp(update_rms / group["clip_threshold"], min=1.0))
                if group["weight_decay"]:
                    parameter.mul_(1.0 - step_lr * group["weight_decay"])
                parameter.add_(update.to(dtype=parameter.dtype), alpha=-step_lr)

        return loss


# ---------------------------------------------------------------------------
# Muon (+ AdamW for everything else) with stochastic rounding for bf16 weights
# ---------------------------------------------------------------------------

def _round_to(x32, dtype, stochastic=True, noise_buf=None):
    """fp32 -> param dtype. For bf16, stochastic rounding keeps updates smaller than the bf16 step
    (about 0.4% of the weight) alive on average; round-to-nearest silently drops them."""
    if dtype == torch.float32:
        return x32
    if dtype == torch.bfloat16 and stochastic:
        x_contig = x32.contiguous()
        bits = x_contig.view(torch.int32)
        if (
            noise_buf is not None
            and noise_buf.device == bits.device
            and noise_buf.numel() >= bits.numel()
        ):
            noise = noise_buf[:bits.numel()].view(bits.shape)
            torch.randint(0, 1 << 16, bits.shape, out=noise)
        else:
            noise = torch.randint(0, 1 << 16, bits.shape, device=bits.device, dtype=torch.int32)
        rounded = ((bits + noise) & -65536).view(torch.float32)
        # Preserve non-finite values so 0x7fffffff NaN cannot wrap around int32 to -0.0
        safe = torch.where(torch.isfinite(x_contig), rounded, x_contig)
        return safe.to(torch.bfloat16)
    return x32.to(dtype)


class DeviceAdafactor(torch.optim.Optimizer):
    """Factored Adafactor with device-side scaling and FP32 moments.

    Unlike the eager PyTorch implementation, scalar norms stay on the device.
    BF16 parameters are stochastically rounded after the complete update.
    """

    def __init__(self, params, lr, beta2_decay=-0.8, eps=1e-30,
                 eps2=1e-3, clip_threshold=1.0, weight_decay=0.0,
                 stochastic_rounding=True):
        if lr <= 0 or eps <= 0 or eps2 <= 0 or clip_threshold <= 0 or weight_decay < 0:
            raise ValueError("lr, eps, eps2, clip_threshold must be positive and weight_decay >= 0")
        super().__init__(params, dict(lr=lr, beta2_decay=beta2_decay, eps=eps,
                                      eps2=eps2, clip_threshold=clip_threshold,
                                      weight_decay=weight_decay))
        self.stochastic_rounding = stochastic_rounding
        self._noise = None

    def load_state_dict(self, state_dict):
        # Optimizer.load_state_dict normally casts floating state to parameter
        # dtype. Restore the original FP32 moments for BF16 parameters.
        saved = state_dict["state"]
        saved_groups = state_dict["param_groups"]
        super().load_state_dict(state_dict)
        for old_group, group in zip(saved_groups, self.param_groups):
            for key, param in zip(old_group["params"], group["params"]):
                for name, value in saved.get(key, {}).items():
                    if torch.is_tensor(value):
                        self.state[param][name] = value.to(device=param.device, dtype=torch.float32)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, eps = group["lr"], group["eps"]
            wd = group.get("weight_decay", 0.0)
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("DeviceAdafactor does not support sparse gradients")
                state = self.state[param]
                state["step"] = state.get("step", 0) + 1
                step = state["step"]
                mix = step ** group["beta2_decay"]
                if grad.ndim >= 2:
                    row_mean = torch.linalg.vector_norm(
                        grad, dim=-1, keepdim=True, dtype=torch.float32
                    ).square_().div_(grad.size(-1))
                    col_mean = torch.linalg.vector_norm(
                        grad, dim=-2, keepdim=True, dtype=torch.float32
                    ).square_().div_(grad.size(-2))
                    if "row_var" not in state:
                        state["row_var"] = torch.zeros_like(row_mean)
                        state["col_var"] = torch.zeros_like(col_mean)
                    row, col = state["row_var"], state["col_var"]
                    row.lerp_(row_mean, mix)
                    col.lerp_(col_mean, mix)
                    update = (row * col).div_(row.mean(dim=-2, keepdim=True).clamp_min(eps))
                else:
                    if "variance" not in state:
                        state["variance"] = torch.zeros_like(param, dtype=torch.float32)
                    variance = state["variance"]
                    variance.lerp_(grad.float().square(), mix)
                    update = variance.clone()
                # Floor at eps (1e-30) rather than fp32 tiny (1.17e-38) to avoid 1e19 rsqrt spikes
                update.clamp_min_(max(eps, 1e-30)).rsqrt_()
                update.mul_(grad)
                rms = torch.linalg.vector_norm(update) / math.sqrt(update.numel())
                weight_rms = (torch.linalg.vector_norm(param, dtype=torch.float32)
                              / math.sqrt(param.numel())).clamp_min(group["eps2"])
                alpha = weight_rms * min(lr, step ** -0.5) / (rms / group["clip_threshold"]).clamp_min(1)
                if param.dtype == torch.float32:
                    if wd:
                        param.mul_(1.0 - lr * wd)
                    param.addcmul_(update, alpha.expand_as(update), value=-1)
                else:
                    value = param.float()
                    if wd:
                        value.mul_(1.0 - lr * wd)
                    value.addcmul_(update, alpha.expand_as(update), value=-1)
                    if self.stochastic_rounding and param.dtype == torch.bfloat16 and (
                        self._noise is None or self._noise.device != param.device
                        or self._noise.numel() < param.numel()
                    ):
                        self._noise = torch.empty(param.numel(), dtype=torch.int32, device=param.device)
                    param.copy_(_round_to(value, param.dtype, self.stochastic_rounding, self._noise))
        return loss


@torch.no_grad()
def _newton_schulz(g, steps=5, eps=1e-7):
    """approximately orthogonalize a matrix (quintic Newton-Schulz, bf16, fused addmm)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.to(torch.bfloat16)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    # Compute norm in FP32 to avoid BF16 overflow/underflow, normalize in BF16
    x = x / (torch.linalg.vector_norm(x, dtype=torch.float32).to(torch.bfloat16) + eps)
    for _ in range(steps):
        gram = x @ x.T
        poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, poly, x, beta=a, alpha=1.0)
    return x.T if transposed else x


# Optional fused Triton stochastic-rounding weight update kernel (BF16 in/out, FP32 math)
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
    def _sr_apply_kernel(
        p_ptr, d_ptr, n_elements,
        wd_factor, step_scale, seed,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(d_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = p * wd_factor + d * step_scale
        bits = x.to(tl.uint32, bitcast=True)
        noise = (tl.randint(seed, offs) & 0xFFFF).to(tl.uint32)
        rounded = ((bits + noise) & 0xFFFF0000).to(tl.float32, bitcast=True)
        is_fin = (bits & 0x7F800000) != 0x7F800000
        safe = tl.where(is_fin, rounded, x)
        tl.store(p_ptr + offs, safe.to(tl.bfloat16), mask=mask)


@torch.no_grad()
def _triton_sr_apply(p: torch.Tensor, delta_bf16: torch.Tensor, wd_factor: float, step_scale: float, seed: int) -> bool:
    if not (_HAS_TRITON and p.is_cuda and p.dtype == torch.bfloat16 and p.is_contiguous() and delta_bf16.is_contiguous()):
        return False
    n = p.numel()
    BLOCK = 1024
    grid = (triton.cdiv(n, BLOCK),)
    _sr_apply_kernel[grid](p, delta_bf16, n, wd_factor, step_scale, seed, BLOCK=BLOCK)
    return True


class MuonAdamW(torch.optim.Optimizer):
    """Param groups with group["muon"]=True use Muon (hidden 2-D matrices); all other groups use AdamW
    (embeddings, norms). Muon updates are scaled by 0.2*sqrt(max(shape)) so their RMS matches AdamW:
    the same lr / weight decay can be used for both. bf16 params get stochastic rounding."""

    def __init__(self, param_groups, lr, betas=(0.9, 0.95), eps=1e-8, momentum=0.95,
                 ns_steps=5, stochastic_rounding=True, fused_sr=True):
        defaults = {"lr": lr, "betas": betas, "eps": eps, "momentum": momentum,
                    "ns_steps": ns_steps, "weight_decay": 0.0, "muon": False}
        super().__init__(param_groups, defaults)
        self.stochastic_rounding = stochastic_rounding
        self.fused_sr = fused_sr
        self._sr_step = 0
        self._noise = None  # shared int32 noise buffer, grown to the largest bf16 param

    def load_state_dict(self, state_dict):
        # Prevent Optimizer.load_state_dict from downcasting FP32 moments to BF16 on resume.
        saved = state_dict["state"]
        saved_groups = state_dict["param_groups"]
        super().load_state_dict(state_dict)
        for old_group, group in zip(saved_groups, self.param_groups):
            for key, param in zip(old_group["params"], group["params"]):
                for name, value in saved.get(key, {}).items():
                    if torch.is_tensor(value):
                        target_dtype = (
                            torch.float32
                            if name in ("exp_avg", "exp_avg_sq", "momentum_buffer")
                            else param.dtype
                        )
                        self.state[param][name] = value.to(device=param.device, dtype=target_dtype)

    def _apply(self, p, delta, lr, wd):
        if p.dtype == torch.float32:
            if wd:
                p.mul_(1.0 - lr * wd)
            p.add_(delta)
            return
        x = p.float()
        if wd:
            x.mul_(1.0 - lr * wd)
        x.add_(delta)
        if self.stochastic_rounding and p.dtype == torch.bfloat16 and (
            self._noise is None
            or self._noise.device != p.device
            or self._noise.numel() < p.numel()
        ):
            self._noise = torch.empty(p.numel(), dtype=torch.int32, device=p.device)
        p.copy_(_round_to(x, p.dtype, self.stochastic_rounding, self._noise))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            if group["muon"]:
                self._muon_group(group, lr, wd)
            else:
                self._adamw_group(group, lr, wd)
        return loss

    def _muon_group(self, group, lr, wd):
        mom = group["momentum"]
        ns_steps = group["ns_steps"]
        wd_factor = 1.0 - lr * wd
        for p in group["params"]:
            g = p.grad
            if g is None:
                continue
            if p.ndim != 2:
                raise ValueError("Muon groups only take 2-D parameters")
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
            buf = state["momentum_buffer"]
            g32 = g if g.dtype == torch.float32 else g.float()
            # Accumulate momentum in FP32 to avoid 7-bit BF16 stagnation on small gradients
            buf.mul_(mom).add_(g32)
            nesterov = g32.add_(buf, alpha=mom) if g.dtype != torch.float32 else g32.add(buf, alpha=mom)
            update = _newton_schulz(nesterov, ns_steps)
            scale = 0.2 * math.sqrt(max(p.shape))
            step_scale = -lr * scale
            if self.fused_sr and self.stochastic_rounding and update.dtype == torch.bfloat16:
                self._sr_step += 1
                if _triton_sr_apply(p, update, wd_factor, step_scale, self._sr_step * 9973):
                    continue
            self._apply(p, update.float().mul_(step_scale), lr, wd)

    def _adamw_group(self, group, lr, wd):
        b1, b2 = group["betas"]
        eps = group["eps"]
        for p in group["params"]:
            g = p.grad
            if g is None:
                continue
            state = self.state[p]
            if not state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
            state["step"] += 1
            t = state["step"]
            g32 = g.float()
            m, v = state["exp_avg"], state["exp_avg_sq"]
            m.lerp_(g32, 1.0 - b1)
            v.mul_(b2).addcmul_(g32, g32, value=1.0 - b2)
            denom = (v / (1.0 - b2 ** t)).sqrt_().add_(eps)
            self._apply(p, (m / denom).mul_(-lr / (1.0 - b1 ** t)), lr, wd)


def create_optimizer(param_groups, lr, betas, optimizer_name="adamw", fused=False):
    if optimizer_name == "adamw":
        return torch.optim.AdamW(
            param_groups, lr=lr, betas=betas, fused=fused
        )
    if optimizer_name == "muon":
        return MuonAdamW(param_groups, lr=lr, betas=betas)
    if optimizer_name == "adafactor-sr":
        return DeviceAdafactor(param_groups, lr=lr)
    if optimizer_name == "adafactor":
        torch_adafactor = getattr(torch.optim, "Adafactor", None)
        if torch_adafactor is not None:
            return torch_adafactor(
                param_groups,
                lr=lr,
                beta2_decay=-0.8,
                eps=(None, 1e-3),
                d=1.0,
                foreach=False,
            )
        return FactoredAdafactor(param_groups, lr=lr)

    try:
        import bitsandbytes as bnb
    except ImportError as exc:
        raise RuntimeError(
            f"--optimizer {optimizer_name} requires bitsandbytes; "
            "install the optional dependency documented in README.md"
        ) from exc

    if optimizer_name == "adamw8bit":
        optimizer_type = bnb.optim.AdamW8bit
    elif optimizer_name == "paged-adamw8bit":
        try:
            optimizer_type = bnb.optim.PagedAdamW8bit
        except AttributeError as exc:
            raise RuntimeError(
                "installed bitsandbytes does not provide PagedAdamW8bit"
            ) from exc
    else:
        raise ValueError(f"unknown optimizer: {optimizer_name}")

    return optimizer_type(param_groups, lr=lr, betas=betas)


def _selftest():
    """python optim.py  -> quick CPU sanity checks for Muon + stochastic rounding"""
    torch.manual_seed(0)
    # 1) Newton-Schulz output is roughly orthogonal (singular values near 1)
    sv = torch.linalg.svdvals(_newton_schulz(torch.randn(256, 1024)).float())
    assert 0.5 < sv.min() and sv.max() < 1.5, (sv.min(), sv.max())
    # 2) stochastic rounding is unbiased where round-to-nearest drops the update
    x = torch.full((400000,), 1.0 + 1e-4)
    sr_mean = _round_to(x, torch.bfloat16, True).float().mean().item()
    rn_mean = x.to(torch.bfloat16).float().mean().item()
    assert abs(sr_mean - (1.0 + 1e-4)) < 3e-5 and rn_mean == 1.0, (sr_mean, rn_mean)
    # 3) bf16 weights actually learn with MuonAdamW (hidden matrix) + AdamW (bias-free embedding-like) groups
    w = torch.nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16) * 0.02)
    e = torch.nn.Parameter(torch.randn(32, 64, dtype=torch.bfloat16) * 0.02)
    target = torch.randn(64, 64)
    opt = MuonAdamW([{"params": [w], "muon": True, "weight_decay": 0.1},
                     {"params": [e], "weight_decay": 0.1}], lr=2e-3)
    first = None
    for _ in range(1000):
        opt.zero_grad()
        loss = ((w.float() - target) ** 2).mean() + (e.float() ** 2).mean()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < 0.7 * first, (first, loss.item())
    print(f"optim selftest OK  (loss {first:.4f} -> {loss.item():.4f}, SR mean {sr_mean:.6f}, RN mean {rn_mean:.6f})")


if __name__ == "__main__":
    _selftest()
