"""Replay local descent on saved QUBOs and compare with their exact optima."""

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from balancers.local_descent import local_descent_assignment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qubo_records", type=Path)
    parser.add_argument("exact_gaps", type=Path)
    args = parser.parse_args()
    records = json.loads(args.qubo_records.read_text(encoding="utf-8"))
    exact = json.loads(args.exact_gaps.read_text(encoding="utf-8"))["batches"]
    if len(records) != len(exact):
        raise ValueError("QUBOs and exact references have different lengths")
    gaps = []
    relative = []
    for record, reference in zip(records, exact):
        k = record["num_tasks"]
        if reference["num_tasks"] != k:
            raise ValueError("QUBO and reference batch sizes differ")
        linear = {int(v): float(bias) for v, bias in record["linear"]}
        quadratic = {(min(int(u), int(v)), max(int(u), int(v))): float(bias)
                     for u, v, bias in record["quadratic"]}
        assignment = local_descent_assignment(linear, quadratic, k, 5)
        selected = [i * 5 + node for i, node in enumerate(assignment)]
        energy = (float(record["offset"]) + sum(linear[v] for v in selected)
                  + sum(quadratic.get((min(u, v), max(u, v)), 0.0)
                        for i, u in enumerate(selected)
                        for v in selected[i + 1:]))
        penalty = quadratic[(0, 1)] / 2.0
        objective = energy + k * penalty
        optimum = reference["exact_objective"]
        gap = objective - optimum
        if gap < -1e-5:
            raise ValueError("Local solver beat purported exact optimum")
        gaps.append(max(0.0, gap))
        relative.append(100 * max(0.0, gap) / optimum)
    print(json.dumps({
        "microbatches": len(gaps),
        "exact_matches": sum(gap < 1e-5 for gap in gaps),
        "mean_absolute_gap": statistics.mean(gaps),
        "mean_relative_gap_pct": statistics.mean(relative),
    }, indent=2))


if __name__ == "__main__":
    main()
