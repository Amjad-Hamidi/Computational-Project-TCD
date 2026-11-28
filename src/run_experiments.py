"""
Compare the scan baseline vs the heap modification: runtime and
allocation agreement, across several tone counts.

Usage:
    python src/run_experiments.py --config configs/smoke.json
    python src/run_experiments.py --config configs/final.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from baseline import allocate_bits_scan  # noqa: E402
from data import make_loading_case  # noqa: E402
from modified import allocate_bits_heap  # noqa: E402


def time_call(fn, *args, repeats=5, **kwargs):
    """Call fn once to warm up, then time the best of `repeats` runs."""
    fn(*args, **kwargs)  # warm-up, not timed
    best = float("inf")
    result = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        best = min(best, time.perf_counter() - t0)
    return result, best


def run(config):
    rows = []
    for tones in config["tone_counts"]:
        for seed in range(config["cases_per_setting"]):
            # Independent test seed per case; offset keeps it clearly
            # separated from any development/validation seeds used
            # while building the code.
            g_true, g_hat = make_loading_case(
                seed=100_000 + seed, tones=tones, taps=config.get("taps", 8)
            )
            g = g_hat  # fair protocol: allocator only sees the estimate
            kwargs = dict(
                gamma=config["gamma"],
                energy_budget=config["energy_budget"],
                bmax=config["bmax"],
            )
            (bits_s, e_s), t_s = time_call(allocate_bits_scan, g, **kwargs)
            (bits_h, e_h), t_h = time_call(allocate_bits_heap, g, **kwargs)
            rows.append(
                dict(
                    tones=tones,
                    seed=seed,
                    bits_agree=bool(np.array_equal(bits_s, bits_h)),
                    energy_scan=e_s,
                    energy_heap=e_h,
                    total_bits_scan=int(bits_s.sum()),
                    total_bits_heap=int(bits_h.sum()),
                    runtime_scan_s=t_s,
                    runtime_heap_s=t_h,
                )
            )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", default=None, help="CSV output path")
    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)

    rows = run(config)

    out_path = args.out or os.path.join(
        os.path.dirname(__file__), "..", "results", os.path.basename(args.config).replace(".json", ".csv")
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    import csv

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    n_disagree = sum(1 for r in rows if not r["bits_agree"])
    print(f"Wrote {len(rows)} rows to {out_path}")
    print(f"Allocation disagreements: {n_disagree} / {len(rows)}")
    for tones in config["tone_counts"]:
        subset = [r for r in rows if r["tones"] == tones]
        mean_scan = sum(r["runtime_scan_s"] for r in subset) / len(subset)
        mean_heap = sum(r["runtime_heap_s"] for r in subset) / len(subset)
        print(
            f"tones={tones:>5}  mean runtime scan={mean_scan*1e3:8.3f} ms  "
            f"heap={mean_heap*1e3:8.3f} ms  speedup={mean_scan/mean_heap:5.2f}x"
        )


if __name__ == "__main__":
    main()
