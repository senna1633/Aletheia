"""Plan increasing context lengths over fixed-token optimizer steps."""

import math


def parse_curriculum(spec):
    if spec is None:
        return None
    stages = []
    for entry in spec.split(","):
        try:
            length, weight = entry.split(":")
            length, weight = int(length), float(weight)
        except ValueError as exc:
            raise ValueError("use context:weight pairs, such as 512:90,4096:8,32768:2") from exc
        if length < 1 or not math.isfinite(weight) or weight <= 0:
            raise ValueError("context lengths and weights must be positive and finite")
        stages.append((length, weight))
    if any(a[0] >= b[0] for a, b in zip(stages, stages[1:])):
        raise ValueError("context lengths must be strictly increasing")
    if any(stages[-1][0] % length for length, _ in stages):
        raise ValueError("each context length must divide the final context length")
    if not math.isfinite(sum(weight for _, weight in stages)):
        raise ValueError("total curriculum weight must be finite")
    return stages


def plan_curriculum(stages, total_steps):
    """Return (context, exclusive end step) pairs, with at least one step each."""
    if not stages:
        return None
    if total_steps < len(stages):
        raise ValueError("token budget is too small for every curriculum stage")
    total_weight = sum(weight for _, weight in stages)
    result = []
    cumulative = 0.0
    previous = 0
    for i, (length, weight) in enumerate(stages):
        cumulative += weight
        remaining_stages = len(stages) - i - 1
        end = min(total_steps - remaining_stages,
                  max(previous + 1, round(total_steps * cumulative / total_weight)))
        result.append((length, end))
        previous = end
    return result


def context_at_step(plan, step):
    for length, end in plan:
        if step < end:
            return length
    return plan[-1][0]


def microbatch_plan(context, final_context, batch, accum, max_batch=None):
    """Keep tokens per optimizer step fixed while bounding the microbatch."""
    if min(context, final_context, batch, accum) < 1 or final_context % context:
        raise ValueError("context must divide the positive final context")
    if max_batch is not None and max_batch < 1:
        raise ValueError("max_batch must be positive")
    total_examples = batch * final_context // context * accum
    limit = min(batch * final_context // context, max_batch or total_examples)
    while total_examples % limit:
        limit -= 1
    return limit, total_examples // limit
