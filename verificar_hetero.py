"""Verify Docker CPU quotas and measured worker heterogeneity.

Run from lb_thesis2 with its Python environment:
  python verificar_hetero.py --manage-compose --build

The same CPU-bound /process task is sent to every node. The isolated phase
sends one request at a time. The simultaneous phase keeps each node busy
with multiple requests while all five containers work together.
"""

import argparse
import csv
import json
import math
import random
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import requests

from common.config import LOCAL_NODES
from common.docker_workers import COMPOSE_PROJECT

ROOT = Path(__file__).resolve().parent
COMPOSE = ["docker", "compose", "-f", str(ROOT / "docker-compose.timing.yml"),
           "-p", COMPOSE_PROJECT]


def command(parts, timeout=60):
    completed = subprocess.run(parts, cwd=ROOT, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=timeout)
    if completed.returncode:
        raise RuntimeError(f"{' '.join(parts)} failed:\n{completed.stderr[-1500:]}")
    return completed.stdout.strip()


def container(node):
    return f"{COMPOSE_PROJECT}-{node['id']}-1"


def cpu_limit(node):
    name = container(node)
    nanocpus = int(command(["docker", "inspect", "--format",
                            "{{.HostConfig.NanoCpus}}", name]))
    raw = command(["docker", "exec", name, "cat", "/sys/fs/cgroup/cpu.max"])
    quota, period = raw.split()
    actual = None if quota == "max" else int(quota) / int(period)
    return {"docker_nanocpus": nanocpus, "cgroup_cpu_max": raw,
            "effective_quota_cores": actual}


def cpu_stat(node):
    raw = command(["docker", "exec", container(node), "cat",
                   "/sys/fs/cgroup/cpu.stat"])
    return {parts[0]: int(parts[1]) for line in raw.splitlines()
            if len(parts := line.split()) == 2}


def stats_snapshot():
    return {node["id"]: cpu_stat(node) for node in LOCAL_NODES}


def stats_delta(before, after):
    return {node: {key: values.get(key, 0) - before[node].get(key, 0)
                   for key in values}
            for node, values in after.items()}


def await_healthy(timeout_s=90):
    for node in LOCAL_NODES:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                response = requests.get(node["url"] + "/health", timeout=2)
                response.raise_for_status()
                if response.json().get("node") == node["id"]:
                    break
            except (requests.RequestException, ValueError):
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError(f"Unhealthy node: {node['id']} at {node['url']}")


def send(node, task_size, phase, request_index):
    started = time.perf_counter()
    row = {"phase": phase, "node": node["id"], "request_index": request_index,
           "task_size": task_size, "ok": 0, "server_ms": "", "client_ms": "",
           "error": ""}
    try:
        response = requests.post(node["url"] + "/process",
                                 json={"task_size": task_size}, timeout=30)
        response.raise_for_status()
        payload = response.json()
        if payload.get("node") != node["id"]:
            raise ValueError(f"Wrong responding node: {payload.get('node')}")
        row["server_ms"] = float(payload["latency_ms"])
        row["ok"] = 1
    except (requests.RequestException, ValueError, KeyError) as exc:
        row["error"] = repr(exc)
    row["client_ms"] = (time.perf_counter() - started) * 1000
    return row


def isolated(repeats, task_size, seed):
    rng = random.Random(seed)
    rows = []
    elapsed = {node["id"]: 0.0 for node in LOCAL_NODES}
    before = stats_snapshot()
    for rep in range(repeats):
        order = list(LOCAL_NODES)
        rng.shuffle(order)
        for node in order:
            row = send(node, task_size, "isolated", rep)
            rows.append(row)
            elapsed[node["id"]] += float(row["client_ms"]) / 1000
    return rows, elapsed, stats_delta(before, stats_snapshot())


def simultaneous(requests_per_node, threads_per_node, task_size):
    barrier = threading.Barrier(len(LOCAL_NODES) + 1)
    before = stats_snapshot()

    def run_node(node):
        barrier.wait()
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=threads_per_node) as pool:
            futures = [pool.submit(send, node, task_size, "simultaneous", index)
                       for index in range(requests_per_node)]
            rows = [future.result() for future in futures]
        return rows, time.perf_counter() - started

    with ThreadPoolExecutor(max_workers=len(LOCAL_NODES)) as pool:
        futures = {node["id"]: pool.submit(run_node, node) for node in LOCAL_NODES}
        barrier.wait()
        results = {node: future.result() for node, future in futures.items()}
    rows = [row for node_rows, _ in results.values() for row in node_rows]
    elapsed = {node: seconds for node, (_, seconds) in results.items()}
    return rows, elapsed, stats_delta(before, stats_snapshot())


def percentile(values, pct):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values) - 1) * pct / 100
    low, high = math.floor(pos), math.ceil(pos)
    return values[low] + (values[high] - values[low]) * (pos - low)


def summarize(rows, elapsed, deltas):
    out = {}
    for node in LOCAL_NODES:
        name = node["id"]
        subset = [row for row in rows if row["node"] == name]
        good = [row for row in subset if row["ok"]]
        wall = elapsed[name]
        stat = deltas[name]
        out[name] = {"successful": len(good), "failed": len(subset) - len(good),
                     "server_p50_ms": percentile([row["server_ms"] for row in good], 50),
                     "server_p95_ms": percentile([row["server_ms"] for row in good], 95),
                     "throughput_req_s": len(good) / wall if wall else None,
                     "elapsed_s": wall,
                     "cpu_cores_used": stat.get("usage_usec", 0) / 1e6 / wall if wall else None,
                     "nr_throttled": stat.get("nr_throttled"),
                     "throttled_s": stat.get("throttled_usec", 0) / 1e6}
    return out


def fmt(value, digits=2):
    return "NA" if value is None else f"{value:.{digits}f}"


def report(data):
    iso = data["isolated"]
    sim = data["simultaneous"]
    base_iso = iso["node-a"]["throughput_req_s"]
    base_sim = sim["node-a"]["throughput_req_s"]
    quota_ok = all(
        abs(data["limits"][node["id"]]["docker_nanocpus"] / 1e9 - node["speed"]) < 0.001
        and data["limits"][node["id"]]["effective_quota_cores"] is not None
        and abs(data["limits"][node["id"]]["effective_quota_cores"] - node["speed"]) < 0.001
        for node in LOCAL_NODES)
    lines = ["# Verificación de heterogeneidad de los nodos", "",
             f"Tarea idéntica y CPU-bound: {data['task_size']} unidades, "
             f"{data['isolated_repeats']} solicitudes secuenciales por nodo y "
             f"{data['simultaneous_requests']} solicitudes por nodo con "
             f"{data['threads_per_node']} clientes concurrentes por nodo.",
             "Se usó el endpoint `/process` directamente, sin balanceador ni QUBO.",
             f"Docker informó {data['docker_cpus']} CPUs disponibles. "
             + ("Los demás contenedores estaban detenidos al iniciar la prueba."
                if not data['other_running'] else
                f"Otros contenedores activos al inicio: {data['other_running']}."),
             f"Cuotas Docker y cgroup coinciden con las declaradas: "
             f"{'sí' if quota_ok else 'NO'}.", "",
             "| Nodo | Límite declarado / cgroup (CPU) | Latencia aislada P50 (ms) | "
             "Rendimiento aislado (req/s) | Velocidad relativa aislada | "
             "Rendimiento simultáneo (req/s) | Velocidad relativa simultánea | "
             "CPU usada simultánea | Fallos |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for node in LOCAL_NODES:
        name = node["id"]
        a, b, lim = iso[name], sim[name], data["limits"][name]
        relative_iso = a["throughput_req_s"] / base_iso if base_iso else None
        relative_sim = b["throughput_req_s"] / base_sim if base_sim else None
        lines.append(f"| {name} | {node['speed']:.2f} / "
                     f"{fmt(lim['effective_quota_cores'], 2)} | "
                     f"{fmt(a['server_p50_ms'])} | {fmt(a['throughput_req_s'])} | "
                     f"{fmt(relative_iso, 3)} | {fmt(b['throughput_req_s'])} | "
                     f"{fmt(relative_sim, 3)} | {fmt(b['cpu_cores_used'], 3)} | "
                     f"{a['failed'] + b['failed']} |")
    lines += ["", "## Lectura de los resultados", "",
              "El límite de cgroup demuestra que Docker aplicó cuotas distintas; "
              "no demuestra que cada nodo tenga un núcleo físico exclusivo.",
              "La prueba aislada comprueba la velocidad observada con el resto "
              "de los trabajadores inactivos. La simultánea revela si el rendimiento "
              "cambia cuando todos compiten por el mismo host.",
              "Los cocientes de rendimiento son aproximaciones empíricas de "
              "capacidad relativa, no equivalencias exactas de vCPU. "
              "El trabajo Python también depende del GIL, del periodo de cuota "
              "de cgroup, de red local y de la carga del host.", "",
              "| Nodo | Rendimiento simultáneo / aislado | CPU throttling, eventos | "
              "Tiempo throttled (s) | Latencia simultánea P50/P95 (ms) |",
              "|---|---:|---:|---:|---:|"]
    for node in LOCAL_NODES:
        name = node["id"]
        a, b = iso[name], sim[name]
        ratio = (b["throughput_req_s"] / a["throughput_req_s"]
                 if a["throughput_req_s"] else None)
        lines.append(f"| {name} | {fmt(ratio, 3)} | {b['nr_throttled']} | "
                     f"{fmt(b['throttled_s'])} | "
                     f"{fmt(b['server_p50_ms'])}/{fmt(b['server_p95_ms'])} |")
    lines += ["", "Los resultados crudos, cuotas y parámetros están en `raw.csv` y "
              "`manifest.json` del mismo directorio. La prueba no altera "
              "los límites de CPU ni los modelos de la tesis.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-size", type=int, default=400_000)
    parser.add_argument("--isolated-repeats", type=int, default=8)
    parser.add_argument("--simultaneous-requests", type=int, default=20)
    parser.add_argument("--threads-per-node", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--manage-compose", action="store_true")
    parser.add_argument("--build", action="store_true",
                        help="With --manage-compose, rebuild the worker image")
    parser.add_argument("--allow-other-containers", action="store_true",
                        help="Allow unrelated running containers (weakens isolation)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.task_size, args.isolated_repeats, args.simultaneous_requests,
           args.threads_per_node) <= 0:
        parser.error("Workload parameters must be positive")
    running = command(["docker", "ps", "--format", "{{.Names}}"] ).splitlines()
    other = [name for name in running if not name.startswith(COMPOSE_PROJECT + "-")]
    own = [name for name in running if name.startswith(COMPOSE_PROJECT + "-")]
    if other and not args.allow_other_containers:
        parser.error(f"Unrelated containers are running: {other}")
    if own and args.manage_compose:
        parser.error("Project containers already running; omit --manage-compose")
    output = args.output or ROOT / "results" / ("heterogeneity_" +
        datetime.now().strftime("%Y%m%d_%H%M%S"))
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started_compose = False
    try:
        if args.manage_compose:
            started_compose = True
            command([*COMPOSE, "up", "-d", *(["--build"] if args.build else [])],
                    timeout=300)
        await_healthy()
        limits = {node["id"]: cpu_limit(node) for node in LOCAL_NODES}
        docker_cpus = int(command(["docker", "info", "--format", "{{.NCPU}}"] ))
        print("CPU quotas:", {k: v["effective_quota_cores"]
                               for k, v in limits.items()}, flush=True)
        for node in LOCAL_NODES:
            for index in range(2):
                warmup = send(node, args.task_size, "warmup", index)
                if not warmup["ok"]:
                    raise RuntimeError(f"Warmup failed: {warmup}")
        print("Running isolated phase...", flush=True)
        isolated_rows, isolated_elapsed, isolated_stats = isolated(
            args.isolated_repeats, args.task_size, args.seed)
        print("Running simultaneous phase...", flush=True)
        simultaneous_rows, simultaneous_elapsed, simultaneous_stats = simultaneous(
            args.simultaneous_requests, args.threads_per_node, args.task_size)
        rows = isolated_rows + simultaneous_rows
        data = {"source_commit": command(["git", "rev-parse", "HEAD"]),
                "task_size": args.task_size,
                "isolated_repeats": args.isolated_repeats,
                "simultaneous_requests": args.simultaneous_requests,
                "threads_per_node": args.threads_per_node,
                "seed": args.seed, "docker_cpus": docker_cpus,
                "other_running": other,
                "limits": limits,
                "isolated": summarize(isolated_rows, isolated_elapsed, isolated_stats),
                "simultaneous": summarize(simultaneous_rows, simultaneous_elapsed,
                                          simultaneous_stats)}
        with (output / "raw.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]),
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        (output / "manifest.json").write_bytes(
            json.dumps(data, indent=2).encode("utf-8"))
        message = report(data)
        (output / "report.md").write_bytes(message.encode("utf-8"))
        print(message, flush=True)
        print("Results:", output, flush=True)
    finally:
        if started_compose:
            command([*COMPOSE, "down"], timeout=120)


if __name__ == "__main__":
    main()
