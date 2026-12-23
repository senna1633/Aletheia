"""Compiled PyTorch FlexAttention for causal sliding-window training."""

from functools import lru_cache

import torch


@lru_cache(maxsize=8)
def local_block_mask(length, window, device, block_size=128):
    """Build sparse block indices directly, without a length-squared token mask."""
    from torch.nn.attention.flex_attention import BlockMask

    if length < 1 or window < 1 or length % block_size:
        raise ValueError("length must be a positive multiple of block_size and window positive")
    blocks = length // block_size
    query_blocks = torch.arange(blocks, device=device, dtype=torch.int32)
    first = ((query_blocks * block_size - window + 1).clamp_min(0) // block_size)
    full_start = (((query_blocks + 1) * block_size - window).clamp_min(0)
                  + block_size - 1) // block_size
    full_start = torch.minimum(full_start, query_blocks)
    offsets = torch.arange(blocks, device=device, dtype=torch.int32)[None, :]
    partial_before = full_start - first
    counts = (partial_before + 1).view(1, 1, blocks)
    indices = torch.where(offsets < partial_before[:, None], first[:, None] + offsets,
                          query_blocks[:, None]).view(1, 1, blocks, blocks)
    full_counts = (query_blocks - full_start).view(1, 1, blocks)
    full_indices = ((full_start[:, None] + offsets).clamp_max(blocks - 1)
                    .view(1, 1, blocks, blocks))

    def causal_window(batch, head, query, key):
        return (query >= key) & (query - key < window)

    return BlockMask.from_kv_blocks(counts, indices, full_counts, full_indices,
                                    BLOCK_SIZE=block_size, mask_mod=causal_window)


@lru_cache(maxsize=1)
def compiled_flex_attention():
    from torch.nn.attention.flex_attention import flex_attention

    return torch.compile(flex_attention, dynamic=False)


def flex_local_attention(q, k, v, window):
    """Run compiled sparse attention for square CUDA training sequences."""
    if not q.is_cuda or q.size(-2) != k.size(-2) or q.size(-2) % 128:
        raise ValueError("FlexAttention requires square CUDA sequences divisible by 128")
    mask = local_block_mask(q.size(-2), window, str(q.device))
    return compiled_flex_attention()(q, k, v, block_mask=mask, enable_gqa=q.size(1) != k.size(1))
