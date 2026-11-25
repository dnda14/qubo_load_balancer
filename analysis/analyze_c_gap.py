"""Enumerate feasible assignments for recorded QUBO microbatches."""

import argparse
import csv
import itertools
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


STRATEGIES = ("ml_qubo_batch_fast_catboost", "ml_qubo_batch_catboost",
              "ml_qubo_batch_local_catboost", "ml_qubo_batch_tabu_catboost")


def analyze(csv_path, quality_path, strategy="ml_qubo_batch_fast_catboost"):
    if strategy not in STRATEGIES:
        raise ValueError(f"Unsupported strategy: {strategy}")
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle)
                if r["strategy"] == strategy]
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    batches = defaultdict(list)
    for row in rows:
        batches[row["batch_id"]].append(row)
    multi = [(batch_id, group) for batch_id, group in batches.items()
             if len(group) > 1]
    if len(multi) != len(quality):
        raise ValueError("Recorded QUBOs do not match the multi-task batches")
    records = []
    node_c = Counter()
    for (batch_id, group), saved in zip(multi, quality):
        k = saved["num_tasks"]
        expected = ({"num_reads": 1, "num_sweeps": 10}
                    if strategy == STRATEGIES[0]
                    else {"num_reads": max(20, k * 5)}
                    if strategy == STRATEGIES[1]
                    else {"num_reads": 0})
        if (len(group) != k or saved["sampler_args"] != expected
                or saved.get("strategy", strategy) != strategy):
            raise ValueError(f"Batch {batch_id} does not match {strategy}")
        linear = {int(v): float(bias) for v, bias in saved["linear"]}
        quadratic = {(min(int(u), int(v)), max(int(u), int(v))): float(bias)
                     for u, v, bias in saved["quadratic"]}

        def energy(assignment):
            selected = [i * 5 + j for i, j in enumerate(assignment)]
            return (float(saved["offset"]) + sum(linear[v] for v in selected)
                    + sum(quadratic.get((min(u, v), max(u, v)), 0.0)
                          for i, u in enumerate(selected)
                          for v in selected[i + 1:]))

        sample = saved["sample"]
        chosen = [[j for j in range(5) if int(sample.get(str(i * 5 + j), 0))]
                  for i in range(k)]
        valid = all(len(nodes) == 1 for nodes in chosen)
        dispatched = ["abcde".index(row["node"][-1]) for row in group]
        if valid and [nodes[0] for nodes in chosen] != dispatched:
            raise ValueError(f"Decoded assignment differs from sample: {batch_id}")
        exact = min(itertools.product(range(5), repeat=k), key=energy)
        penalty = quadratic[(0, 1)] / 2.0
        optimum = energy(exact) + k * penalty
        actual = energy(dispatched) + k * penalty
        gap = actual - optimum
        if optimum <= 0 or gap < -1e-5:
            raise ValueError(f"Invalid objective or gap in batch {batch_id}")
        for row, node in zip(group, exact):
            node_c[(row["phase"], "tasks")] += 1
            node_c[(row["phase"], "exact")] += node == 2
            node_c[(row["phase"], "dispatched")] += row["node"] == "node-c"
        records.append({
            "batch_id": int(batch_id), "num_tasks": k,
            "phases": [row["phase"] for row in group],
            "one_hot_valid": valid,
            "invalid_tasks": sum(len(nodes) != 1 for nodes in chosen),
            "exact_assignment": list(exact),
            "dispatched_assignment": dispatched,
            "exact_objective": optimum,
            "dispatched_objective": actual,
            "absolute_gap": gap,
            "relative_gap_pct": 100 * gap / optimum,
            "solver_ms": float(group[0]["solver_ms"]),
        })
    return {
        "source_csv": csv_path.as_posix(),
        "source_qubo": quality_path.as_posix(),
        "source_strategy": strategy,
        "multi_batches": len(records),
        "one_hot_valid_batches": sum(r["one_hot_valid"] for r in records),
        "mean_absolute_gap": statistics.mean(r["absolute_gap"] for r in records),
        "median_absolute_gap": statistics.median(r["absolute_gap"] for r in records),
        "mean_relative_gap_pct": statistics.mean(r["relative_gap_pct"] for r in records),
        "mean_solver_ms": statistics.mean(r["solver_ms"] for r in records),
        "node_c_assignments_in_multi_batches": {
            phase: {kind: node_c[(phase, kind)]
                    for kind in ("tasks", "exact", "dispatched")}
            for phase in ("pre", "post")},
        "batches": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("quality", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--strategy", choices=STRATEGIES,
                        default="ml_qubo_batch_fast_catboost")
    args = parser.parse_args()
    result = analyze(args.csv, args.quality, args.strategy)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print({key: value for key, value in result.items() if key != "batches"})


if __name__ == "__main__":
    main()
