"""Run the paired thesis-profile ablation of the ML term in joint QUBO.

Dry run by default. --execute runs 3 degraded nodes x 5 blocks x 2 arms.
Completed arms are verified and skipped on resume.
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
CASES = (("node-a", 0.4), ("node-d", 0.2), ("node-e", 0.16))
ARMS = ("with_ml", "without_ml")
CPU = {"node-a": 1.0, "node-b": 0.7, "node-c": 0.45,
       "node-d": 0.5, "node-e": 0.4}
MODEL_DIR = ROOT.parent / "lb_thesis" / "data"


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def plan(reps, n, rate):
    runs = []
    for block in range(reps):
        rotated = CASES[block % len(CASES):] + CASES[:block % len(CASES)]
        for case_index, (node, after) in enumerate(rotated):
            order = ARMS if (block + case_index) % 2 == 0 else ARMS[::-1]
            for arm in order:
                runs.append({
                    "label": f"{node.replace('-', '_')}_block_{block + 1:02d}_{arm}",
                    "block": block + 1, "node": node, "cpu_after": after,
                    "arm": arm, "task_seed": 42 + block,
                    "arrival_seed": 42 + block, "solver_seed": 42000 + block,
                    "status": "pending",
                })
    return {
        "design": "historical-joint-qubo-ml-term-ablation",
        "n_requests": n, "rate_req_s": rate, "fault_fraction": 0.45,
        "batch_window_ms": 50, "reps_per_node": reps,
        "nominal_cpu": CPU, "model_dir": str(MODEL_DIR),
        "single_task": "historical MLQubo with ML in both arms",
        "joint_task": "CatBoost inference in both arms; set L_j=0 only in without_ml",
        "solver": "historical dimod.SimulatedAnnealingSampler",
        "arms": list(ARMS), "runs": runs,
    }


def command(entry, n, rate):
    return [
        sys.executable, "-u", str(ROOT / "run_dynamic_experiment.py"),
        "--reps", "1", "--n", str(n), "--rate", str(rate),
        "--seed-start", str(entry["task_seed"]),
        "--arrival-seed-mode", "per-rep",
        "--solver-seed-start", str(entry["solver_seed"]),
        "--fault-fraction", "0.45", "--fault-node", entry["node"],
        "--fault-after-cpus", str(entry["cpu_after"]),
        "--model-dir", str(MODEL_DIR),
        "--strategies", "--historical-ml-arm", entry["arm"],
    ]


def verify(entry, csv_path, meta_path, n, rate):
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert len(rows) == n, (csv_path, len(rows), n)
    assert {r["strategy"] for r in rows} == {f"ml_qubo_historical_{entry['arm']}"}
    assert {int(r["task_seed"]) for r in rows} == {entry["task_seed"]}
    assert {int(r["arrival_seed"]) for r in rows} == {entry["arrival_seed"]}
    assert {int(r["solver_seed"]) for r in rows} == {entry["solver_seed"]}
    assert {float(r["rate_req_s"]) for r in rows} == {rate}
    assert meta["historical_ml_arm"] == entry["arm"]
    assert meta["node_profile"] == "thesis"
    assert {node["id"]: node["cpu_nominal"] for node in meta["nodes"]} == CPU
    assert meta["model_dir"] == str(MODEL_DIR)
    assert meta["batch_window_ms"] == 50
    assert meta["concept_drift"]["cpu_after"] == entry["cpu_after"]
    assert meta["concept_drift"]["container"].endswith(f"-{entry['node']}-1")
    assert {r["phase"] for r in rows} == {"pre", "post"}
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--rate", type=float, default=14.5)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results/historical_ml_ablation"))
    args = parser.parse_args()
    if args.reps < 1 or args.n < 1 or args.rate <= 0:
        parser.error("reps, n and rate must be positive")
    output = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    intended = plan(args.reps, args.n, args.rate)
    manifest_path = output / "manifest.json"
    print(f"{len(intended['runs'])} arms; output: {output}", flush=True)
    if not args.execute:
        for entry in intended["runs"]:
            print(entry["label"], entry["task_seed"], entry["solver_seed"])
        return

    for filename in ("model_catboost.cbm", "model_xgboost.json",
                     "model_lightgbm.txt"):
        if not (MODEL_DIR / filename).exists():
            parser.error(f"Missing historical model: {MODEL_DIR / filename}")
    output.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if {k: v for k, v in manifest.items() if k != "runs"} != {
                k: v for k, v in intended.items() if k != "runs"}:
            parser.error("Existing manifest describes another design")
        if [e["label"] for e in manifest["runs"]] != [
                e["label"] for e in intended["runs"]]:
            parser.error("Existing manifest describes another run order")
    else:
        manifest = intended
        save_json(manifest_path, manifest)

    base = ["docker", "compose", "-f", str(ROOT / "docker-compose.yml"),
            "-p", "lb_thesis2"]
    override = ["docker", "compose", "-f", str(ROOT / "docker-compose.yml"),
                "-f", str(ROOT / "docker-compose.historical-ml-ablation.yml"),
                "-p", "lb_thesis2"]
    previous = subprocess.run([*base, "ps", "--services", "--filter", "status=running"],
                              cwd=ROOT, check=True, capture_output=True, text=True)
    was_running = bool(previous.stdout.strip())
    subprocess.run([*override, "up", "-d", "--force-recreate"], cwd=ROOT, check=True)
    try:
        environment = dict(os.environ, LB_NODE_PROFILE="thesis")
        for index, entry in enumerate(manifest["runs"], 1):
            csv_dest = output / f"{entry['label']}.csv"
            meta_dest = output / f"{entry['label']}.json"
            if entry["status"] == "complete":
                verify(entry, csv_dest, meta_dest, args.n, args.rate)
                print(f"[{index}/{len(manifest['runs'])}] skip {entry['label']}", flush=True)
                continue
            print(f"[{index}/{len(manifest['runs'])}] run {entry['label']}", flush=True)
            completed = subprocess.run(command(entry, args.n, args.rate), cwd=ROOT,
                                       env=environment, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, errors="replace")
            (output / f"{entry['label']}.log").write_text(completed.stdout,
                                                           encoding="utf-8")
            if completed.returncode:
                print(completed.stdout[-3000:], flush=True)
                raise RuntimeError(f"{entry['label']} exited {completed.returncode}")
            csv_match = re.search(r"guardados en (results/dynamic_experiment_[^\s]+\.csv)",
                                  completed.stdout)
            meta_match = re.search(r"guardados en (results/metadata_[^\s]+\.json)",
                                   completed.stdout)
            if not csv_match or not meta_match:
                print(completed.stdout[-3000:], flush=True)
                raise RuntimeError(f"Could not locate output for {entry['label']}")
            csv_source = ROOT / csv_match.group(1)
            meta_source = ROOT / meta_match.group(1)
            verify(entry, csv_source, meta_source, args.n, args.rate)
            csv_source.replace(csv_dest)
            meta_source.replace(meta_dest)
            entry.update(status="complete", csv=csv_dest.name,
                         metadata=meta_dest.name,
                         finished_at=datetime.now().isoformat(timespec="seconds"))
            save_json(manifest_path, manifest)
            print(f"[{index}/{len(manifest['runs'])}] complete {entry['label']}", flush=True)
    finally:
        restore = [*base, "up", "-d", "--force-recreate"] if was_running else [*base, "down"]
        subprocess.run(restore, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
