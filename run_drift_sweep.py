"""Plan and run a paired drift-time sensitivity experiment.

Dry run by default. Add --execute to run all 15 blocks; completed blocks are
kept and skipped when the same command is restarted after an interruption.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


FRACTIONS = (0.25, 0.45, 0.65)
STRATEGIES = ("rr", "wrr", "argmin", "qubo_batch")
ROOT = Path(__file__).resolve().parent
NOMINAL_CPU = {"node-a": 1.0, "node-b": 0.7, "node-c": 0.45,
               "node-d": 0.5, "node-e": 0.4}


def plan(reps, n, rate, task_seed_start, solver_seed_start, fractions=FRACTIONS,
         fault_node="node-a", fault_after_cpus=0.4):
    entries = []
    for block in range(reps):
        # Rotate the scenario order to reduce confounding with host-time drift.
        order = fractions[block % len(fractions):] + fractions[:block % len(fractions)]
        for fraction in order:
            prefix = "" if fault_node == "node-a" else f"{fault_node.replace('-', '_')}_"
            label = f"{prefix}drift_{int(fraction * 100):02d}_block_{block + 1:02d}"
            entry = {"label": label, "block": block + 1,
                            "fraction": fraction,
                            "task_seed": task_seed_start + block,
                            "arrival_seed": task_seed_start + block,
                            "solver_seed": solver_seed_start + block,
                            "status": "pending"}
            if fault_node != "node-a" or fault_after_cpus != 0.4:
                entry.update(fault_node=fault_node, fault_after_cpus=fault_after_cpus)
            entries.append(entry)
    design = "paired-drift-25-45-65" if fractions == FRACTIONS and fault_node == "node-a" else "paired-fault-node"
    manifest = {"design": design, "reps_per_fraction": reps,
            "n_requests": n, "rate_req_s": rate, "strategies": list(STRATEGIES),
            "task_seed_start": task_seed_start,
            "solver_seed_start": solver_seed_start, "runs": entries}
    if fault_node != "node-a" or fault_after_cpus != 0.4:
        manifest.update(fault_node=fault_node, fault_after_cpus=fault_after_cpus)
    return manifest


def command(entry, n, rate):
    return [sys.executable, "-u", str(ROOT / "run_dynamic_experiment.py"),
            "--reps", "1", "--n", str(n), "--rate", str(rate),
            "--seed-start", str(entry["task_seed"]),
            "--arrival-seed-mode", "per-rep",
            "--solver-seed-start", str(entry["solver_seed"]),
            "--fault-fraction", str(entry["fraction"]),
            "--fault-node", entry.get("fault_node", "node-a"),
            "--fault-after-cpus", str(entry.get("fault_after_cpus", 0.4)),
            "--strategies", *STRATEGIES]


def save_manifest(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Ejecutar; por defecto solo muestra el plan")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--rate", type=float, default=14.5)
    parser.add_argument("--task-seed-start", type=int, default=42)
    parser.add_argument("--solver-seed-start", type=int, default=42000)
    parser.add_argument("--fractions", nargs="+", type=float, default=list(FRACTIONS))
    parser.add_argument("--fault-node", choices=tuple(NOMINAL_CPU), default="node-a")
    parser.add_argument("--fault-after-cpus", type=float, default=0.4)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results/drift_sweep_25_45_65"))
    args = parser.parse_args()
    if args.reps < 1 or args.n < 1 or args.rate <= 0:
        parser.error("reps, n y rate deben ser positivos")
    if any(not 0 < fraction < 1 for fraction in args.fractions):
        parser.error("fractions deben estar entre 0 y 1")
    if not 0 < args.fault_after_cpus < NOMINAL_CPU[args.fault_node]:
        parser.error("fault-after-cpus debe estar entre 0 y la capacidad nominal")
    fractions = tuple(args.fractions)
    intended = plan(args.reps, args.n, args.rate,
                    args.task_seed_start, args.solver_seed_start, fractions,
                    args.fault_node, args.fault_after_cpus)
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    manifest_path = output_dir / "manifest.json"
    print(f"Plan: {len(intended['runs'])} corridas, {args.n} peticiones por estrategia y corrida")
    print(f"Degradación: {', '.join(f'{100*x:g}% ({x*args.n/args.rate:.2f} s)' for x in fractions)}")
    print(f"Semillas de tamaños/llegadas: {args.task_seed_start}–{args.task_seed_start + args.reps - 1}")
    print(f"Semillas del solver: {args.solver_seed_start}–{args.solver_seed_start + args.reps - 1}")
    print(f"Destino: {output_dir}")
    if not args.execute:
        for entry in intended["runs"]:
            print(f"  {entry['label']}: llegada/tamaño={entry['task_seed']}, "
                  f"solver={entry['solver_seed']}")
        return

    if not (ROOT / "data/model_catboost.cbm").exists():
        parser.error("falta data/model_catboost.cbm")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if {k: v for k, v in manifest.items() if k != "runs"} != {
                k: v for k, v in intended.items() if k != "runs"}:
            parser.error("el manifiesto existente tiene otro diseño")
        if [(e["label"], e["task_seed"], e["solver_seed"]) for e in manifest["runs"]] != [
                (e["label"], e["task_seed"], e["solver_seed"]) for e in intended["runs"]]:
            parser.error("el manifiesto existente tiene otros bloques")
    else:
        if output_dir.exists() and any(output_dir.iterdir()):
            parser.error("el directorio de salida existe sin manifiesto")
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest = intended
        save_manifest(manifest_path, manifest)

    compose = ["docker", "compose", "-f", str(ROOT / "docker-compose.timing.yml"),
               "-p", "lb_thesis_timing"]
    subprocess.run([*compose, "up", "-d", "--no-build", "--pull", "never"],
                   cwd=ROOT, check=True)
    try:
        for entry in manifest["runs"]:
            csv_copy = output_dir / f"{entry['label']}.csv"
            meta_copy = output_dir / f"{entry['label']}.json"
            if entry["status"] == "done" and csv_copy.exists() and meta_copy.exists():
                print(f"[omitida] {entry['label']}: ya completada", flush=True)
                continue
            print(f"[ejecutando] {entry['label']}", flush=True)
            before = set((ROOT / "results").glob("dynamic_experiment_*.csv"))
            subprocess.run(command(entry, args.n, args.rate), cwd=ROOT, check=True)
            created = set((ROOT / "results").glob("dynamic_experiment_*.csv")) - before
            if len(created) != 1:
                raise RuntimeError(f"se esperaba un CSV nuevo para {entry['label']}; encontrados: {created}")
            source_csv = created.pop()
            source_meta = ROOT / "results" / f"metadata_{source_csv.stem.removeprefix('dynamic_experiment_')}.json"
            if not source_meta.exists():
                raise RuntimeError(f"falta {source_meta}")
            shutil.copy2(source_csv, csv_copy)
            shutil.copy2(source_meta, meta_copy)
            entry.update(status="done", csv=csv_copy.name, metadata=meta_copy.name)
            save_manifest(manifest_path, manifest)
    finally:
        subprocess.run([*compose, "down"], cwd=ROOT, check=True)

    report = output_dir / "report.md"
    subprocess.run([sys.executable, str(ROOT / "analysis/drift_sweep_report.py"),
                    str(manifest_path), "--out", str(report)], cwd=ROOT, check=True)
    print(f"Informe: {report}")


if __name__ == "__main__":
    main()
