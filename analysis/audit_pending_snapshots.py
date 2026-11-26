"""Reconstruct bounds on B_j using past dispatches and completion timestamps."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


CAPACITY = {"node-a": 1.0, "node-b": 0.8, "node-c": .65,
            "node-d": .5, "node-e": .4}
ARMS = ("qubo_tabu_ml_pending", "qubo_tabu_no_ml_pending")


def audit(rows, callback_grace_s=.02):
    by_arm = defaultdict(list)
    for row in rows:
        if row["strategy"] in ARMS:
            by_arm[(int(row["rep"]), row["strategy"])].append(row)
    stats = {arm: {"snapshots": 0, "node_checks": 0, "certain_checks": 0,
                   "certain_exact": 0, "bounds_violations": [],
                   "first_batch_nonzero": 0, "negative_B": 0}
             for arm in ARMS}
    for (rep, arm), arm_rows in by_arm.items():
        batches = defaultdict(list)
        for row in arm_rows:
            batches[int(row["batch_id"])].append(row)
        past = []
        for batch_id, current in batches.items():
            first = current[0]
            start = float(first["t_decision_start"])
            end = float(first["t_decision_end"])
            avg_size = sum(float(row["task_size"]) for row in current) / len(current)
            if not all(row["t_decision_start"] == first["t_decision_start"]
                       and row["t_decision_end"] == first["t_decision_end"]
                       for row in current):
                raise ValueError(f"Inconsistent decision times: {rep}, {arm}, {batch_id}")
            stats[arm]["snapshots"] += 1
            for node, capacity in CAPACITY.items():
                B = float(first[f"qubo_B_{node}"])
                measured_work = B * avg_size * capacity / 10.0
                lower = sum(float(row["task_size"]) for row in past
                            if row["node"] == node and float(row["t_complete"]) > end)
                upper = sum(float(row["task_size"]) for row in past
                            if row["node"] == node and
                            float(row["t_complete"]) > start - callback_grace_s)
                tolerance = max(1e-5, avg_size * 1e-8)
                stats[arm]["node_checks"] += 1
                if B < -1e-10:
                    stats[arm]["negative_B"] += 1
                if batch_id == 0 and measured_work > tolerance:
                    stats[arm]["first_batch_nonzero"] += 1
                if abs(upper - lower) <= tolerance:
                    stats[arm]["certain_checks"] += 1
                    if abs(measured_work - lower) <= tolerance:
                        stats[arm]["certain_exact"] += 1
                if measured_work < lower - tolerance or measured_work > upper + tolerance:
                    stats[arm]["bounds_violations"].append({
                        "rep": rep, "batch_id": batch_id, "node": node,
                        "measured": measured_work, "lower": lower, "upper": upper,
                        "decision_start": start, "decision_end": end})
            past.extend(current)
    for arm in ARMS:
        stats[arm]["bounds_violation_count"] = len(stats[arm]["bounds_violations"])
        stats[arm]["bounds_violations"] = stats[arm]["bounds_violations"][:10]
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--callback-grace-ms", type=float, default=1.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with args.csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    result = audit(rows, args.callback_grace_ms / 1000)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
