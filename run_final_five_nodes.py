"""Paired five-node comparison at 30 requests/s. Dry run by default.

All arms use the same 50 ms arrival window and concurrent HTTP dispatch.
Sequential baselines choose destinations in arrival order within each window.
The manifest and per-arm CSV files make interrupted runs resumable.
"""

import argparse
import csv
import json
import statistics
import subprocess
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from catboost import CatBoostRegressor

import run_dynamic_experiment as dyn
from balancers.strategies import MLArgmin, MLQuboBatch, RoundRobin, WeightedRoundRobin
from balancers.tabu_search import OneHotGreedySampler, OneHotTabuSampler
from common.config import LOCAL_NODES, NODE_SPEED, WRR_WEIGHTS
from common.docker_workers import ensure_docker_nodes
from common.stats_poller import StatsPoller
from loadgen.generator import generate_task_sizes
from loadgen.client import run_load_batched


ROOT = Path(__file__).resolve().parent
ARMS = ("tabu", "greedy", "rr", "wrr", "argmin", "lwl")
NODES = tuple(node["id"] for node in LOCAL_NODES)
SEEDS = (42, 43, 44, 45, 46)
WINDOW_MS = 50
FAULT_FRACTION = 0.45
AFTER_FACTOR = 0.4


class BatchAdapter:
    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name

    def select_batch(self, task_sizes):
        return [self.inner.select(size) for size in task_sizes]


class LeastWorkLeft:
    """Use local unfinished full task sizes, with nominal CPU capacities.

    'pending' selects min R_j/C_j. 'projected' selects min (R_j+S_i)/C_j.
    New assignments are included immediately; HTTP completion removes them.
    """

    name = "least_work_left"

    def __init__(self, nodes, mode="pending"):
        self.nodes = nodes
        self.mode = mode
        self.pending = {node["id"]: 0.0 for node in nodes}
        self.lock = threading.Lock()

    def select_batch(self, task_sizes):
        decisions = []
        for size in task_sizes:
            with self.lock:
                node = min(
                    self.nodes,
                    key=lambda candidate: (
                        (self.pending[candidate["id"]] +
                         (size if self.mode == "projected" else 0.0))
                        / candidate["speed"],
                        candidate["id"],
                    ),
                )
                self.pending[node["id"]] += size
            decisions.append((node, None))
        return decisions

    def on_work_complete(self, node_id, task_size):
        with self.lock:
            self.pending[node_id] = max(0.0, self.pending[node_id] - task_size)


@contextmanager
def policy(arm, model, lwl_mode):
    poller = None
    if arm == "rr":
        strategy = BatchAdapter(RoundRobin(LOCAL_NODES))
    elif arm == "wrr":
        strategy = BatchAdapter(WeightedRoundRobin(LOCAL_NODES, WRR_WEIGHTS))
    elif arm == "lwl":
        strategy = LeastWorkLeft(LOCAL_NODES, lwl_mode)
    elif arm == "argmin":
        poller = StatsPoller(LOCAL_NODES, interval_ms=100, concurrent=False)
        poller.start()
        strategy = BatchAdapter(
            MLArgmin(LOCAL_NODES, model, poller, NODE_SPEED, model_name="catboost")
        )
    else:
        poller = StatsPoller(LOCAL_NODES, interval_ms=50, concurrent=True)
        poller.start()
        sampler = (OneHotTabuSampler if arm == "tabu"
                   else OneHotGreedySampler)(len(LOCAL_NODES))
        strategy = MLQuboBatch(
            LOCAL_NODES, model, poller, NODE_SPEED,
            model_name="catboost", include_pairwise=True,
            sa_num_reads=0, single_task_sampler=sampler,
            use_ml_base=False, use_legacy_single_task=False,
            pending_alpha=1.0,
        )
        strategy.sampler = sampler
        strategy.name = f"qubo_{arm}_no_ml_pending"
    try:
        yield strategy
    finally:
        if poller is not None:
            poller.stop()


def plan(n, rate, lwl_mode):
    runs = []
    for fault_node in NODES:
        for block, seed in enumerate(SEEDS):
            arms = ARMS[block % len(ARMS):] + ARMS[:block % len(ARMS)]
            for arm in arms:
                runs.append({
                    "label": f"{fault_node}_seed_{seed}_{arm}",
                    "fault_node": fault_node,
                    "seed": seed,
                    "arm": arm,
                    "status": "pending",
                })
    return {
        "design": "five-node-six-policy-paired-microbatch-comparison",
        "n_requests": n,
        "rate_req_s": rate,
        "seeds": list(SEEDS),
        "arms": list(ARMS),
        "nominal_cpu": NODE_SPEED,
        "fault_after_factor": AFTER_FACTOR,
        "fault_fraction": FAULT_FRACTION,
        "window_ms": WINDOW_MS,
        "lwl_mode": lwl_mode,
        "model": "data/rate30/model_catboost.cbm",
        "phase_definition": "pre/post by scheduled request arrival relative to nominal drift time",
        "decision_and_dispatch_phase": "recorded against actual Docker update interval",
        "run_order": "scenario outer; seed blocks; arms rotated by seed",
        "runs": runs,
    }


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def write_rows(path, rows, arm, seed, fault_node):
    enriched = [
        {"arm": arm, "seed": seed, "fault_node": fault_node, **row}
        for row in rows
    ]
    fields = sorted({key for row in enriched for key in row})
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(enriched)
    temporary.replace(path)


def read_rows(path, expected_n, entry):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == expected_n, (path, len(rows))
    assert {row["phase"] for row in rows} == {"pre", "post"}
    assert {row["fault_node"] for row in rows} == {entry["fault_node"]}
    assert {row["arm"] for row in rows} == {entry["arm"]}
    assert {int(row["seed"]) for row in rows} == {entry["seed"]}
    return rows


def restart_nodes():
    """Restart every worker through Compose, then wait for health checks."""
    print("  [restart] Reiniciando los cinco nodos con Compose...", flush=True)
    subprocess.run(
        ["docker", "compose", "-f", str(ROOT / "docker-compose.yml"),
         "-p", "lb_thesis2", "restart"],
        cwd=ROOT, check=True, capture_output=True, timeout=120,
    )
    ensure_docker_nodes(LOCAL_NODES, timeout_s=120)
    print("  [restart] Cinco nodos sanos.", flush=True)


def run_all_with_drift(strategy, task_sizes, rate, fault_delay_s, seed):
    """Record both successful requests and failed HTTP attempts."""
    dyn.change_cpu_limit(dyn.FAULT_CONTAINER, dyn.FAULT_CPU_BEFORE)
    fault_times = {}
    fault_errors = []

    def degradator():
        time.sleep(fault_delay_s)
        try:
            fault_times["start"] = time.time()
            dyn.change_cpu_limit(dyn.FAULT_CONTAINER, dyn.FAULT_CPU_AFTER)
            fault_times["applied"] = time.time()
        except BaseException as exc:
            fault_errors.append(exc)

    thread = threading.Thread(target=degradator)
    thread.start()
    t0 = time.time()
    try:
        rows = run_load_batched(
            strategy, task_sizes, arrival_rate_per_s=rate,
            seed=seed, batch_window_ms=WINDOW_MS,
        )
        thread.join()
        if fault_errors:
            raise RuntimeError("CPU degradation failed") from fault_errors[0]
        assert len(rows) == len(task_sizes) and all(row is not None for row in rows)
        for row in rows:
            row["rel_time"] = row["t_start"] - t0
            row["phase"] = ("post" if row["rel_time"] >= fault_delay_s
                            else "pre")
            row["fault_start_rel_s"] = fault_times["start"] - t0
            row["fault_applied_rel_s"] = fault_times["applied"] - t0
            row["dispatch_phase"] = (
                "pre" if row["t_dispatch"] < fault_times["start"]
                else "transition" if row["t_dispatch"] < fault_times["applied"]
                else "post"
            )
            row["decision_phase"] = (
                "pre" if row["t_decision_end"] <= fault_times["start"]
                else "post" if row["t_decision_start"] >= fault_times["applied"]
                else "transition"
            )
        return rows
    finally:
        thread.join()
        dyn.change_cpu_limit(dyn.FAULT_CONTAINER, dyn.FAULT_CPU_BEFORE)


def jain(work, capacities):
    normalized = [work.get(node, 0.0) / capacities[node] for node in NODES]
    total = sum(normalized)
    squares = sum(value * value for value in normalized)
    return total * total / (len(NODES) * squares) if squares else float("nan")


def metrics(rows, phase, fault_node):
    selected = [row for row in rows if row["phase"] == phase]
    assert selected, (fault_node, phase)
    completed = [row for row in selected
                 if str(row["ok"]).lower() in ("true", "1")]
    workload = {node: 0.0 for node in NODES}
    for row in selected:
        workload[row["node"]] += float(row["task_size"])
    effective = dict(NODE_SPEED)
    if phase == "post":
        effective[fault_node] *= AFTER_FACTOR
    batches = {}
    for row in rows:
        batch_id = row["batch_id"]
        if batch_id not in batches:
            batches[batch_id] = {
                "first_arrival": float(row["rel_time"]),
                "decision_ms": float(row["decision_wall_ms"]),
            }
        else:
            batches[batch_id]["first_arrival"] = min(
                batches[batch_id]["first_arrival"], float(row["rel_time"])
            )
    threshold = float(rows[0]["nominal_fault_rel_s"])
    phase_batches = [
        batch["decision_ms"] for batch in batches.values()
        if ("post" if batch["first_arrival"] >= threshold else "pre") == phase
    ]
    return {
        "n_requests": len(selected),
        "n_success": len(completed),
        "n_failed": len(selected) - len(completed),
        "n_batches": len(phase_batches),
        "jain_effective": jain(workload, effective),
        "jain_nominal": jain(workload, NODE_SPEED),
        "e2e_mean_ms": statistics.mean(float(row["latency_ms"]) for row in selected),
        "e2e_success_mean_ms": statistics.mean(
            float(row["latency_ms"]) for row in completed
        ) if completed else None,
        "server_mean_ms": statistics.mean(
            float(row["server_latency_ms"]) for row in completed
        ) if completed else None,
        "decision_mean_ms": statistics.mean(phase_batches),
        "workload_by_node": workload,
        "pre_arrivals_decided_after_drift": (
            sum(row["decision_phase"] != "pre" for row in selected)
            if phase == "pre" else 0
        ),
    }


def summarize(output, expected):
    records = []
    for entry in expected["runs"]:
        path = output / f"{entry['label']}.csv"
        if not path.exists():
            continue
        rows = read_rows(path, expected["n_requests"], entry)
        for phase in ("pre", "post"):
            records.append({
                "fault_node": entry["fault_node"],
                "seed": entry["seed"],
                "arm": entry["arm"],
                "phase": phase,
                **metrics(rows, phase, entry["fault_node"]),
            })
    write_json(output / "summary.json", records)
    lines = [
        "# Comparación final de seis políticas en cinco degradaciones",
        "",
        f"Protocolo: {expected['n_requests']} tareas, {expected['rate_req_s']} peticiones/s, "
        f"ventana de {WINDOW_MS} ms, semillas 42–46 y degradación del 60 % "
        f"programada al {FAULT_FRACTION:.0%} de la duración nominal.",
        "Todas las políticas esperan la misma ventana antes del despacho concurrente. "
        "RR, WRR, ML-Argmin y Least Work Left eligen destinos en orden de llegada "
        "dentro de esa ventana. Tabú y voraz usan el mismo QUBO con B_j y L_j=0.",
        f"Least Work Left: {expected['lwl_mode']} con capacidad nominal.",
        "Pre/post se definen por llegada programada. La tabla de decisión usa "
        "microlotes únicos, clasificados por la primera llegada del microlote.",
        "",
        "| Nodo | Fase | Política | Corridas | Fallos/corrida | "
        "Jain asignado | E2E incl. fallos (ms) | "
        "Servidor, éxitos (ms) | Decisión (ms/lote) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for node in NODES:
        for phase in ("pre", "post"):
            for arm in ARMS:
                group = [item for item in records if
                         (item["fault_node"], item["phase"], item["arm"]) ==
                         (node, phase, arm)]
                if not group:
                    continue
                def mean(key):
                    values = [item[key] for item in group
                              if item[key] is not None]
                    return statistics.mean(values) if values else float("nan")
                lines.append(
                    f"| {node} | {phase} | {arm} | {len(group)} | "
                    f"{mean('n_failed'):.1f} | "
                    f"{mean('jain_effective'):.4f} | {mean('e2e_mean_ms'):.2f} | "
                    f"{mean('server_mean_ms'):.2f} | {mean('decision_mean_ms'):.3f} |"
                )
    lines += [
        "",
        "Cada corrida completa es una repetición. Las peticiones y microlotes de una "
        "misma corrida comparten estado y no se tratan como réplicas independientes.",
        "Las diferencias entre políticas deben evaluarse por semilla dentro de "
        "cada nodo degradado; cinco parejas no bastan por sí solas para afirmar "
        "superioridad estadística general.",
    ]
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n",
                                       encoding="utf-8")
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--rate", type=float, default=30.0)
    parser.add_argument("--lwl-mode", choices=("pending", "projected"),
                        default="pending")
    parser.add_argument("--limit-runs", type=int)
    args = parser.parse_args()
    if args.n < 2 or args.rate <= 0 or (args.limit_runs is not None
                                        and args.limit_runs < 1):
        parser.error("Use n>=2, rate>0 and limit-runs>=1")
    if {node["id"]: node["speed"] for node in LOCAL_NODES} != {
            "node-a": 1.0, "node-b": .8, "node-c": .65,
            "node-d": .5, "node-e": .4}:
        parser.error("Unexpected node profile; set LB_NODE_PROFILE=current")
    output = ROOT / "results" / "final_baselines_five_nodes"
    expected = plan(args.n, args.rate, args.lwl_mode)
    print(f"{len(expected['runs'])} runs planned; output={output}", flush=True)
    if not args.execute and not args.summarize_only:
        return
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert {key: value for key, value in manifest.items() if key != "runs"} == {
            key: value for key, value in expected.items() if key != "runs"
        }, "Existing manifest has a different protocol"
        assert [item["label"] for item in manifest["runs"]] == [
            item["label"] for item in expected["runs"]
        ]
    else:
        manifest = expected
        write_json(manifest_path, manifest)
    if args.summarize_only:
        print(f"{summarize(output, manifest)} phase records summarized", flush=True)
        return
    model = CatBoostRegressor()
    model.load_model(str(ROOT / expected["model"]))
    compose = ["docker", "compose", "-f", str(ROOT / "docker-compose.yml"),
               "-p", "lb_thesis2"]
    previous = subprocess.run([*compose, "ps", "--services",
                               "--filter", "status=running"],
                              cwd=ROOT, check=True, capture_output=True, text=True)
    was_running = bool(previous.stdout.strip())
    subprocess.run([*compose, "up", "-d"], cwd=ROOT, check=True)
    completed_now = 0
    try:
        for index, entry in enumerate(manifest["runs"], 1):
            dest = output / f"{entry['label']}.csv"
            if entry["status"] == "complete":
                read_rows(dest, args.n, entry)
                print(f"[{index}/150] skip {entry['label']}", flush=True)
                continue
            if args.limit_runs is not None and completed_now >= args.limit_runs:
                break
            print(f"[{index}/150] run {entry['label']}", flush=True)
            restart_nodes()
            fault_node = entry["fault_node"]
            dyn.FAULT_NODE = fault_node
            dyn.FAULT_CPU_BEFORE = NODE_SPEED[fault_node]
            dyn.FAULT_CPU_AFTER = round(
                NODE_SPEED[fault_node] * AFTER_FACTOR, 3
            )
            dyn.FAULT_CONTAINER = f"lb_thesis2-{fault_node}-1"
            sizes = generate_task_sizes(args.n, seed=entry["seed"])
            with policy(entry["arm"], model, args.lwl_mode) as strategy:
                rows = run_all_with_drift(
                    strategy, sizes, args.rate,
                    args.n / args.rate * FAULT_FRACTION,
                    entry["seed"],
                )
            for row in rows:
                row["rate_req_s"] = args.rate
                row["nominal_fault_rel_s"] = args.n / args.rate * FAULT_FRACTION
            write_rows(dest, rows, entry["arm"], entry["seed"], fault_node)
            read_rows(dest, args.n, entry)
            entry.update(status="complete", csv=dest.name,
                         finished_at=datetime.now().isoformat(timespec="seconds"))
            write_json(manifest_path, manifest)
            completed_now += 1
            if completed_now % len(ARMS) == 0:
                summarize(output, manifest)
            print(f"[{index}/150] complete {entry['label']}", flush=True)
    finally:
        if was_running:
            subprocess.run([*compose, "up", "-d", "--force-recreate"],
                           cwd=ROOT, check=True)
        else:
            subprocess.run([*compose, "down"], cwd=ROOT, check=True)
    print(f"Completed now: {completed_now}; total phase records: "
          f"{summarize(output, manifest)}", flush=True)


if __name__ == "__main__":
    main()
