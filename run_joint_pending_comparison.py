"""Compare Tabu and its task-order greedy start using the same B_j QUBO.

Dry run by default. --execute runs five paired blocks at 30 requests/s.
Completed arms are checked and skipped when the command is rerun.
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ARMS = ("tabu", "greedy")
VARIANTS = {"tabu": "no_ml_pending", "greedy": "greedy_no_ml_pending"}
STRATEGIES = {"tabu": "qubo_tabu_no_ml_pending",
              "greedy": "qubo_greedy_greedy_no_ml_pending"}
CPU = {"node-a": 1.0, "node-b": .8, "node-c": .65,
       "node-d": .5, "node-e": .4}
FAULT_AFTER = {"node-a": .4, "node-c": .26, "node-e": .16}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def plan(reps, n, rate, fault_node="node-c"):
    runs = []
    for block in range(reps):
        for arm in (ARMS if block % 2 == 0 else ARMS[::-1]):
            runs.append({"label": f"block_{block + 1:02d}_{arm}",
                         "block": block + 1, "arm": arm,
                         "task_seed": 42 + block, "arrival_seed": 42 + block,
                         "status": "pending"})
    return {"design": "joint-tabu-vs-sequential-greedy-with-pending-work",
            "reps": reps, "n_requests": n, "rate_req_s": rate,
            "nominal_cpu": CPU, "fault_node": fault_node,
            "fault_after_cpus": FAULT_AFTER[fault_node], "fault_fraction": .45,
            "batch_window_ms": 50, "pending_alpha": 1.0,
            "ml_base": 0.0, "task_order": "arrival order within each microbatch",
            "arms": list(ARMS), "runs": runs}


def command(entry, n, rate, fault_node):
    return [sys.executable, "-u", str(ROOT / "run_dynamic_experiment.py"),
            "--reps", "1", "--n", str(n), "--rate", str(rate),
            "--seed-start", str(entry["task_seed"]),
            "--arrival-seed-mode", "per-rep",
            "--fault-fraction", ".45", "--fault-node", fault_node,
            "--fault-after-cpus", str(FAULT_AFTER[fault_node]),
            "--pending-alpha", "1",
            "--qubo-interaction", "joint", "--model-dir", "data",
            "--record-qubo-quality", "--strategies",
            "--qubo-tabu-pending-variants", VARIANTS[entry["arm"]]]


def verify(entry, csv_path, metadata_path, quality_path, n, rate, fault_node):
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    assert len(rows) == n, (csv_path, len(rows))
    assert {row["strategy"] for row in rows} == {STRATEGIES[entry["arm"]]}
    assert {int(row["task_seed"]) for row in rows} == {entry["task_seed"]}
    assert {int(row["arrival_seed"]) for row in rows} == {entry["arrival_seed"]}
    assert {float(row["rate_req_s"]) for row in rows} == {rate}
    assert {row["phase"] for row in rows} == {"pre", "post"}
    assert metadata["n_requests"] == n
    assert metadata["arrival_rate_req_s"] == rate
    assert metadata["qubo_tabu_pending_variants"] == [VARIANTS[entry["arm"]]]
    assert metadata["pending_alpha"] == 1.0
    assert metadata["qubo_interaction"] == "joint"
    assert metadata["batch_window_ms"] == 50
    assert {node["id"]: node["cpu_nominal"] for node in metadata["nodes"]} == CPU
    assert metadata["concept_drift"]["cpu_after"] == FAULT_AFTER[fault_node]
    assert metadata["concept_drift"]["container"].endswith(f"-{fault_node}-1")
    assert metadata["pending_variant_solver"][VARIANTS[entry["arm"]]].startswith(
        "OneHotGreedySampler" if entry["arm"] == "greedy" else "OneHotTabuSampler")
    assert metadata["quality_file"] == str(quality_path.relative_to(ROOT)).replace("\\", "/")
    assert all(record["strategy"] == STRATEGIES[entry["arm"]] for record in quality)
    assert len(quality) >= len({row["batch_id"] for row in rows})
    return rows, quality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--rate", type=float, default=30.0)
    parser.add_argument("--fault-node", choices=tuple(FAULT_AFTER),
                        default="node-c")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.reps < 1 or args.n < 1 or args.rate <= 0:
        parser.error("reps, n and rate must be positive")
    output_arg = (args.output_dir if args.output_dir is not None else
                  Path("results/joint_pending_comparison") if args.fault_node == "node-c"
                  else Path(f"results/joint_pending_comparison_{args.fault_node.replace('-', '_')}"))
    output = output_arg if output_arg.is_absolute() else ROOT / output_arg
    intended = plan(args.reps, args.n, args.rate, args.fault_node)
    manifest_path = output / "manifest.json"
    print(f"{len(intended['runs'])} arms; output: {output}", flush=True)
    if not args.execute:
        for entry in intended["runs"]:
            print(entry["label"], entry["task_seed"])
        return
    output.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if {key: value for key, value in manifest.items() if key != "runs"} != {
                key: value for key, value in intended.items() if key != "runs"}:
            parser.error("Existing manifest describes another experiment")
        if [entry["label"] for entry in manifest["runs"]] != [
                entry["label"] for entry in intended["runs"]]:
            parser.error("Existing manifest has another run order")
    else:
        manifest = intended
        write_json(manifest_path, manifest)

    compose = ["docker", "compose", "-f", str(ROOT / "docker-compose.yml"),
               "-p", "lb_thesis2"]
    previous = subprocess.run([*compose, "ps", "--services", "--filter", "status=running"],
                              cwd=ROOT, check=True, capture_output=True, text=True)
    was_running = bool(previous.stdout.strip())
    subprocess.run([*compose, "up", "-d"], cwd=ROOT, check=True)
    try:
        for index, entry in enumerate(manifest["runs"], 1):
            csv_dest = output / f"{entry['label']}.csv"
            meta_dest = output / f"{entry['label']}.json"
            quality_dest = output / f"{entry['label']}_quality.json"
            if entry["status"] == "complete":
                verify(entry, csv_dest, meta_dest, quality_dest,
                       args.n, args.rate, args.fault_node)
                print(f"[{index}/{len(manifest['runs'])}] skip {entry['label']}", flush=True)
                continue
            print(f"[{index}/{len(manifest['runs'])}] run {entry['label']}", flush=True)
            result = subprocess.run(command(entry, args.n, args.rate,
                                            args.fault_node), cwd=ROOT,
                                    env=dict(os.environ, LB_NODE_PROFILE="current"),
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, errors="replace")
            (output / f"{entry['label']}.log").write_text(result.stdout,
                                                           encoding="utf-8")
            if result.returncode:
                print(result.stdout[-3000:], flush=True)
                raise RuntimeError(f"{entry['label']} exited {result.returncode}")
            csv_match = re.search(r"guardados en (results/dynamic_experiment_[^\s]+\.csv)",
                                  result.stdout)
            meta_match = re.search(r"guardados en (results/metadata_[^\s]+\.json)",
                                   result.stdout)
            if not csv_match or not meta_match:
                print(result.stdout[-3000:], flush=True)
                raise RuntimeError(f"Could not find CSV or metadata for {entry['label']}")
            csv_source = ROOT / csv_match.group(1)
            meta_source = ROOT / meta_match.group(1)
            metadata = json.loads(meta_source.read_text(encoding="utf-8"))
            quality_source = ROOT / metadata["quality_file"]
            csv_source.replace(csv_dest)
            quality_source.replace(quality_dest)
            metadata["original_quality_file"] = metadata["quality_file"]
            metadata["quality_file"] = str(quality_dest.relative_to(ROOT)).replace("\\", "/")
            write_json(meta_dest, metadata)
            meta_source.unlink()
            verify(entry, csv_dest, meta_dest, quality_dest,
                   args.n, args.rate, args.fault_node)
            entry.update(status="complete", csv=csv_dest.name,
                         metadata=meta_dest.name, quality=quality_dest.name,
                         finished_at=datetime.now().isoformat(timespec="seconds"))
            write_json(manifest_path, manifest)
            print(f"[{index}/{len(manifest['runs'])}] complete {entry['label']}", flush=True)
    finally:
        restore = ([*compose, "up", "-d", "--force-recreate"] if was_running
                   else [*compose, "down"])
        subprocess.run(restore, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
