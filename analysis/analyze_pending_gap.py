"""Enumerate feasible assignments for recorded Tabu pending-work QUBOs."""

import argparse
import csv
import itertools
import json
import statistics as st
from collections import defaultdict
from pathlib import Path


NODES = 5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("quality", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    records = json.loads(args.quality.read_text(encoding="utf-8"))
    csv_batches = defaultdict(list)
    for row in rows:
        csv_batches[(int(row["rep"]), row["strategy"], row["batch_id"])].append(row)
    quality_by_arm = defaultdict(list)
    for record in records:
        quality_by_arm[(int(record["rep"]), record["strategy"])].append(record)
    batch_ids_by_arm = defaultdict(list)
    for rep, strategy, batch_id in csv_batches:
        batch_ids_by_arm[(rep, strategy)].append(batch_id)
    if set(quality_by_arm) != set(batch_ids_by_arm):
        raise ValueError("Quality records do not match CSV arms")
    outcome = defaultdict(list)
    for arm, saved_batches in quality_by_arm.items():
        batch_ids = batch_ids_by_arm[arm]
        if len(saved_batches) != len(batch_ids):
            raise ValueError(f"Batch count mismatch for {arm}")
        for saved, batch_id in zip(saved_batches, batch_ids):
            k = int(saved["num_tasks"])
            dispatched = csv_batches[(*arm, batch_id)]
            if len(dispatched) != k:
                raise ValueError(f"Task count mismatch for {arm}, {batch_id}")
            sample = saved["sample"]
            selected = []
            for i in range(k):
                nodes = [j for j in range(NODES)
                         if int(sample.get(str(i * NODES + j), 0)) == 1]
                if len(nodes) != 1:
                    raise ValueError(f"Invalid one-hot sample for {arm}, {batch_id}")
                selected.append(nodes[0])
            if selected != ["abcde".index(row["node"][-1]) for row in dispatched]:
                raise ValueError(f"Saved sample differs from dispatch for {arm}, {batch_id}")
            linear = {int(variable): float(bias) for variable, bias in saved["linear"]}
            quadratic = {(min(int(u), int(v)), max(int(u), int(v))): float(bias)
                         for u, v, bias in saved["quadratic"]}
            penalty = quadratic[(0, 1)] / 2.0

            def objective(assignment):
                variables = [i * NODES + node for i, node in enumerate(assignment)]
                return (sum(linear[variable] + penalty for variable in variables)
                        + sum(quadratic.get((u, v), 0.0)
                              for i, u in enumerate(variables)
                              for v in variables[i + 1:]))

            actual = objective(selected)
            optimum = min(objective(candidate)
                          for candidate in itertools.product(range(NODES), repeat=k))
            gap = actual - optimum
            if gap < -1e-6 or optimum <= 0:
                raise ValueError(f"Invalid objective or gap for {arm}, {batch_id}")
            outcome[arm[1]].append({"rep": arm[0], "batch_id": batch_id,
                                    "k": k, "gap": gap,
                                    "relative_gap_pct": 100 * gap / optimum})
    summary = {}
    for strategy, batches in outcome.items():
        summary[strategy] = {
            "batches": len(batches),
            "exact_batches": sum(batch["gap"] < 1e-6 for batch in batches),
            "mean_relative_gap_pct": st.mean(batch["relative_gap_pct"]
                                              for batch in batches),
            "max_relative_gap_pct": max(batch["relative_gap_pct"]
                                        for batch in batches),
        }
    args.output.write_text(json.dumps({"source_csv": str(args.csv),
                                       "source_quality": str(args.quality),
                                       "summary": summary}, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
