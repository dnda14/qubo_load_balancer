"""Run paired QUBO interaction ablation in the instrumented thesis environment.

Dry run by default. --execute runs 3 fault nodes x 5 paired blocks x 2 arms.
Completed arms are verified and skipped on restart.
"""

import argparse
import csv
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CASES = (
    ("node-a", 0.4),
    ("node-d", 0.2),
    ("node-e", 0.16),
)
ARMS = ("joint", "independent")


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def plan(reps, n, rate):
    runs = []
    for block in range(reps):
        # Rotate node and arm order so host time does not always favor one arm.
        rotated = CASES[block % len(CASES):] + CASES[:block % len(CASES)]
        for case_index, (node, after) in enumerate(rotated):
            order = ARMS if (block + case_index) % 2 == 0 else ARMS[::-1]
            for arm in order:
                runs.append({
                    "label": f"{node.replace('-', '_')}_block_{block + 1:02d}_{arm}",
                    "block": block + 1,
                    "node": node,
                    "cpu_after": after,
                    "arm": arm,
                    "task_seed": 42 + block,
                    "arrival_seed": 42 + block,
                    "solver_seed": 42000 + block,
                    "status": "pending",
                })
    return {
        "design": "paired-pairwise-ablation",
        "n_requests": n,
        "rate_req_s": rate,
        "fault_fraction": 0.45,
        "batch_window_ms": 50,
        "reps_per_node": reps,
        "arms": list(ARMS),
        "runs": runs,
    }


def command(entry, n, rate):
    return [
        sys.executable, "-u", str(ROOT / "run_dynamic_experiment.py"),
        "--reps", "1", "--n", str(n), "--rate", str(rate),
        "--seed-start", str(entry["task_seed"]),
        "--arrival-seed-mode", "per-rep",
        "--solver-seed-start", str(entry["solver_seed"]),
        "--fault-fraction", "0.45",
        "--fault-node", entry["node"],
        "--fault-after-cpus", str(entry["cpu_after"]),
        "--qubo-interaction", entry["arm"],
        "--strategies", "qubo_batch",
    ]


def verify(entry, csv_path, metadata_path, n):
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert len(rows) == n, (csv_path, len(rows))
    assert {r["strategy"] for r in rows} == {"ml_qubo_batch_catboost"}
    assert {int(r["task_seed"]) for r in rows} == {entry["task_seed"]}
    assert {int(r["arrival_seed"]) for r in rows} == {entry["arrival_seed"]}
    assert {int(r["solver_seed"]) for r in rows} == {entry["solver_seed"]}
    assert meta["qubo_interaction"] == entry["arm"]
    assert meta["concept_drift"]["cpu_after"] == entry["cpu_after"]
    assert meta["concept_drift"]["container"].endswith(f"-{entry['node']}-1")
    assert {r["phase"] for r in rows} == {"pre", "post"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--rate", type=float, default=14.5)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results/qubo_pairwise_ablation"))
    args = parser.parse_args()
    if args.reps < 1 or args.n < 1 or args.rate <= 0:
        parser.error("reps, n and rate must be positive")
    output = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    manifest_path = output / "manifest.json"
    intended = plan(args.reps, args.n, args.rate)
    print(f"{len(intended['runs'])} runs; output: {output}", flush=True)
    if not args.execute:
        for entry in intended["runs"]:
            print(entry["label"], entry["task_seed"], entry["solver_seed"])
        return

    output.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if [{k: v for k, v in x.items() if k not in
             ("status", "csv", "metadata", "finished_at")} for x in manifest["runs"]] != [
                 {k: v for k, v in x.items() if k != "status"} for x in intended["runs"]]:
            parser.error("Existing manifest describes a different experiment")
    else:
        manifest = intended
        save_json(manifest_path, manifest)

    for index, entry in enumerate(manifest["runs"], 1):
        csv_dest = output / f"{entry['label']}.csv"
        meta_dest = output / f"{entry['label']}.json"
        if entry["status"] == "complete":
            verify(entry, csv_dest, meta_dest, args.n)
            print(f"[{index}/{len(manifest['runs'])}] skip {entry['label']}", flush=True)
            continue
        # Recover a child run that finished before the parent saved its manifest.
        recovered = None
        for meta_source in sorted((ROOT / "results").glob("metadata_*.json"),
                                  reverse=True):
            meta = json.loads(meta_source.read_text(encoding="utf-8"))
            if meta.get("qubo_interaction") != entry["arm"]:
                continue
            csv_source = meta_source.with_name(
                meta_source.name.replace("metadata_", "dynamic_experiment_")
                .replace(".json", ".csv"))
            if not csv_source.exists():
                continue
            try:
                verify(entry, csv_source, meta_source, args.n)
            except (AssertionError, ValueError, KeyError):
                continue
            recovered = (csv_source, meta_source)
            break
        if recovered:
            csv_source, meta_source = recovered
            csv_source.replace(csv_dest)
            meta_source.replace(meta_dest)
            entry["status"] = "complete"
            entry["csv"] = csv_dest.name
            entry["metadata"] = meta_dest.name
            entry["finished_at"] = datetime.now().isoformat(timespec="seconds")
            save_json(manifest_path, manifest)
            print(f"[{index}/{len(manifest['runs'])}] recovered {entry['label']}",
                  flush=True)
            continue
        print(f"[{index}/{len(manifest['runs'])}] run {entry['label']}", flush=True)
        cmd = command(entry, args.n, args.rate)
        completed = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True,
                                   errors="replace")
        (output / f"{entry['label']}.log").write_text(
            completed.stdout, encoding="utf-8")
        if completed.returncode:
            print(completed.stdout[-3000:], flush=True)
            raise RuntimeError(f"{entry['label']} exited {completed.returncode}")
        csv_match = re.search(r"guardados en (results/dynamic_experiment_[^\s]+\.csv)",
                              completed.stdout)
        meta_match = re.search(r"guardados en (results/metadata_[^\s]+\.json)",
                               completed.stdout)
        if not csv_match or not meta_match:
            print(completed.stdout[-3000:], flush=True)
            raise RuntimeError(f"Could not locate outputs for {entry['label']}")
        csv_source = ROOT / csv_match.group(1)
        meta_source = ROOT / meta_match.group(1)
        verify(entry, csv_source, meta_source, args.n)
        csv_source.replace(csv_dest)
        meta_source.replace(meta_dest)
        entry["status"] = "complete"
        entry["csv"] = csv_dest.name
        entry["metadata"] = meta_dest.name
        entry["finished_at"] = datetime.now().isoformat(timespec="seconds")
        save_json(manifest_path, manifest)
        print(f"[{index}/{len(manifest['runs'])}] complete {entry['label']}", flush=True)


if __name__ == "__main__":
    main()
