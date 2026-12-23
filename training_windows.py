"""Step-addressed random windows for distributed pretraining."""

import numpy as np


def window_starts(*, seed, rank, step, micro_step, token_count, block_size, batch_size):
    """Return reproducible window offsets for one worker and microbatch.

    Sampling is with replacement, so different workers may occasionally overlap.
    The exclusive upper bound matches WindowSource's existing random sampler.
    """
    if min(seed, rank, step, micro_step) < 0:
        raise ValueError("seed, rank, step and micro_step must be non-negative")
    if block_size < 1 or batch_size < 1 or token_count <= block_size + 1:
        raise ValueError("invalid corpus or batch dimensions")
    sequence = np.random.SeedSequence([seed, rank, step, micro_step])
    rng = np.random.Generator(np.random.PCG64(sequence))
    return rng.integers(0, token_count - block_size - 1, size=batch_size, dtype=np.int64)
