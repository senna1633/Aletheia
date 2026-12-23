"""Estimate dense transformer training time from a measured baseline rate.

This is a planning approximation, not a GPU benchmark.
"""

import argparse
import math


def parse_context_values(entries):
    values = {}
    for entry in entries:
        try:
            context, value = entry.split(":")
            context, value = int(context), float(value)
        except ValueError as exc:
            raise ValueError("use context:value pairs") from exc
        if context <= 0 or value <= 0 or not math.isfinite(value) or context in values:
            raise ValueError("contexts must be unique and values positive and finite")
        values[context] = value
    return values


def estimate_mix(tokens, rates, weights):
    """Estimate a token-weighted schedule from measured rates at each context."""
    if not math.isfinite(tokens) or tokens <= 0 or not weights:
        raise ValueError("a positive token budget and nonempty mix are required")
    if any(not math.isfinite(w) or w <= 0 for w in weights.values()):
        raise ValueError("mix weights must be positive and finite")
    if any(context not in rates or not math.isfinite(rates[context]) or rates[context] <= 0
           for context in weights):
        raise ValueError("every context in the mix needs a positive measured rate")
    total_weight = sum(weights.values())
    seconds = sum(tokens * (weight / total_weight) / rates[context]
                  for context, weight in weights.items())
    return {"tokens_per_second": tokens / seconds, "hours": seconds / 3600}


def flops_per_token(parameters, layers, width, context):
    # 6N for parameter matmuls plus an ideal causal attention estimate.
    # Actual kernels, recomputation and memory traffic may cost more.
    return 6 * parameters + 6 * layers * width * context


def hybrid_flops_per_token(parameters, layers, width, context, local_window, global_every):
    """Approximate causal attention work with every nth layer global.

    A local window includes the current token. The pair count accounts for
    shorter windows at the start of the sequence.
    """
    if min(parameters, layers, width, context, local_window, global_every) <= 0:
        raise ValueError("hybrid inputs must be positive")
    # Block also forces the final layer to be global.
    global_layers = layers // global_every + int(layers % global_every != 0)
    local_layers = layers - global_layers
    window = min(local_window, context)
    local_equivalent_context = window * (2 - window / context)
    return 6 * parameters + 6 * width * (
        global_layers * context + local_layers * local_equivalent_context
    )


def estimate(*, tokens, hours, baseline_tps, baseline_context, context,
             parameters, layers, width):
    if min(tokens, hours, baseline_tps, baseline_context, context,
           parameters, layers, width) <= 0:
        raise ValueError("all inputs must be positive")
    baseline_work = flops_per_token(parameters, layers, width, baseline_context)
    target_work = flops_per_token(parameters, layers, width, context)
    rate = baseline_tps * baseline_work / target_work
    return {
        "required_tps": tokens / (hours * 3600),
        "estimated_tps": rate,
        "estimated_hours": tokens / rate / 3600,
        "tokens_in_budget": rate * hours * 3600,
        "flops_per_token": target_work,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=float, default=20e9)
    parser.add_argument("--hours", type=float, default=300)
    parser.add_argument("--baseline-tps", type=float, default=4572,
                        help="measured tokens/s at baseline context")
    parser.add_argument("--baseline-context", type=int, default=512)
    parser.add_argument("--context", type=int, nargs="+", default=[512, 2048, 4096, 8192, 32768])
    parser.add_argument("--parameters", type=int, default=787679616,
                        help="775m preset with 16384 vocabulary")
    parser.add_argument("--layers", type=int, default=37)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--local-window", type=int, help="compare a hypothetical local/global design")
    parser.add_argument("--global-every", type=int, default=6,
                        help="make every nth layer global in the hypothetical design")
    parser.add_argument("--target-tps", type=float, default=None,
                        help="throughput target for compute estimates; defaults to tokens divided by hours")
    parser.add_argument("--peak-tflops", type=float, default=None,
                        help="optional dense compute peak in TFLOP/s for an ideal upper bound")
    parser.add_argument("--measured-rate", nargs="+", metavar="CONTEXT:TPS",
                        help="measured throughput at each context used in --token-mix")
    parser.add_argument("--token-mix", nargs="+", metavar="CONTEXT:WEIGHT",
                        help="relative shares of training tokens at each context")
    args = parser.parse_args()
    if bool(args.measured_rate) != bool(args.token_mix):
        parser.error("--measured-rate and --token-mix must be provided together")
    if args.token_mix:
        try:
            mix = estimate_mix(args.tokens, parse_context_values(args.measured_rate),
                               parse_context_values(args.token_mix))
        except ValueError as exc:
            parser.error(str(exc))
        print(f"Mixed-context estimate: {mix['tokens_per_second']:,.0f} tokens/s, "
              f"{mix['hours']:,.1f} hours for {args.tokens:,.0f} tokens")
        print("Excludes context transitions, validation and checkpoint writes.")
    if args.target_tps is not None and args.target_tps <= 0:
        parser.error("--target-tps must be positive")
    if args.peak_tflops is not None and args.peak_tflops <= 0:
        parser.error("--peak-tflops must be positive")
    print("Context   Est. tokens/s   Est. hours   Tokens in budget")
    for context in args.context:
        try:
            result = estimate(tokens=args.tokens, hours=args.hours, baseline_tps=args.baseline_tps,
                              baseline_context=args.baseline_context, context=context,
                              parameters=args.parameters, layers=args.layers, width=args.width)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"{context:>7,} {result['estimated_tps']:>16,.0f} "
              f"{result['estimated_hours']:>12,.0f} {result['tokens_in_budget']/1e9:>13.2f}B")
    print(f"Required average: {result['required_tps']:,.0f} tokens/s")
    target = args.target_tps or result["required_tps"]
    for context in args.context:
        work = flops_per_token(args.parameters, args.layers, args.width, context)
        print(f"{context:,} full attention: {target * work / 1e12:,.1f} TFLOP/s "
              f"at {target:,.0f} tokens/s")
        if args.peak_tflops:
            print(f"  Ideal compute ceiling: {args.peak_tflops * 1e12 / work:,.0f} tokens/s")
    if args.local_window is not None:
        for context in args.context:
            try:
                hybrid = hybrid_flops_per_token(args.parameters, args.layers, args.width,
                                                context, args.local_window, args.global_every)
            except ValueError as exc:
                parser.error(str(exc))
            dense = flops_per_token(args.parameters, args.layers, args.width, context)
            print(f"{context:,} hybrid: {dense / hybrid:.2f}x theoretical compute ratio "
                  "versus full attention")
            print(f"  {target * hybrid / 1e12:,.1f} TFLOP/s at {target:,.0f} tokens/s")
            if args.peak_tflops:
                print(f"  Ideal compute ceiling: {args.peak_tflops * 1e12 / hybrid:,.0f} tokens/s")
        print("Hybrid ratios exclude kernel overhead and do not predict model quality.")
    print("Estimates assume equal effective compute throughput at every context length.")
    print("Measure real throughput and memory before committing to a run.")


if __name__ == "__main__":
    main()
