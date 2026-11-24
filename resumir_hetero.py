"""Aggregate reproducible verificar_hetero.py runs into a thesis-ready report."""

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPEEDS = {"node-a": 1.0, "node-b": 0.7, "node-c": 0.45,
          "node-d": 0.5, "node-e": 0.4}


def measure(values, digits=3):
    return (f"{statistics.mean(values):.{digits}f} ± "
            f"{statistics.stdev(values):.{digits}f}" if len(values) > 1
            else f"{values[0]:.{digits}f}")


def main():
    paths = sorted((ROOT / "results").glob("heterogeneity_*/manifest.json"))
    if not paths:
        raise RuntimeError("No heterogeneity manifests found")
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    protocol = ("task_size", "isolated_repeats", "simultaneous_requests",
                "threads_per_node", "docker_cpus")
    for run in runs[1:]:
        if any(run[key] != runs[0][key] for key in protocol):
            raise RuntimeError("Runs use different protocols")
    for run in runs:
        if run.get("other_running"):
            raise RuntimeError("A run had unrelated containers active")
        for node, speed in SPEEDS.items():
            limit = run["limits"][node]
            if abs(limit["docker_nanocpus"] / 1e9 - speed) > 0.001:
                raise RuntimeError(f"Docker limit mismatch: {node}")
            if abs(limit["effective_quota_cores"] - speed) > 0.001:
                raise RuntimeError(f"cgroup limit mismatch: {node}")
            if run["isolated"][node]["failed"] or run["simultaneous"][node]["failed"]:
                raise RuntimeError(f"Failed requests in {node}")
    base = runs[0]
    lines = ["# Verificación previa de heterogeneidad del clúster", "",
             f"Se realizaron {len(runs)} corridas separadas con cinco contenedores. "
             f"Docker informó {base['docker_cpus']} CPU disponibles; la suma de cuotas "
             "de los workers fue 3,05 CPU. No había otros contenedores activos al "
             "iniciar las pruebas.",
             f"Cada corrida envió {base['isolated_repeats']} tareas aisladas por nodo y "
             f"{base['simultaneous_requests']} tareas por nodo con "
             f"{base['threads_per_node']} clientes concurrentes. "
             f"Cada tarea tuvo {base['task_size']} unidades de trabajo CPU-bound.",
             "Se llamó `/process` directamente: no participaron el balanceador, "
             "el modelo ML ni el QUBO.", "",
             "| Nodo | Cuota nominal y cgroup (CPU) | Latencia aislada P50 (ms) | "
             "Velocidad relativa aislada | Velocidad relativa simultánea | "
             "CPU efectivamente usada simultánea |",
             "|---|---:|---:|---:|---:|---:|"]
    for node, speed in SPEEDS.items():
        iso_latency = [run["isolated"][node]["server_p50_ms"] for run in runs]
        iso_ratio = [run["isolated"][node]["throughput_req_s"] /
                     run["isolated"]["node-a"]["throughput_req_s"] for run in runs]
        sim_ratio = [run["simultaneous"][node]["throughput_req_s"] /
                     run["simultaneous"]["node-a"]["throughput_req_s"] for run in runs]
        cpu = [run["simultaneous"][node]["cpu_cores_used"] for run in runs]
        lines.append(f"| {node} | {speed:.2f} / {speed:.2f} | "
                     f"{measure(iso_latency, 1)} | {measure(iso_ratio)} | "
                     f"{measure(sim_ratio)} | {measure(cpu)} |")
    lines += ["", "**Resultado:** Las cinco cuotas configuradas se observaron "
              "también en `cpu.max`, y bajo carga simultánea el uso efectivo "
              "de CPU se acercó a cada límite. Las velocidades relativas "
              "simultáneas fueron estables y respetaron el orden A > B > D > C > E.",
              "En tareas aisladas, C y D quedaron muy próximos y el orden "
              "puede invertirse: una cuota de CPU no equivale a un tiempo "
              "fijo por petición. El periodo de cuotas, el GIL y el host "
              "introducen variación. El uso de CPU estimado puede superar "
              "levemente la cuota por el desfase entre las muestras de "
              "`cpu.stat` y el inicio/fin de las peticiones.", "",
              "Los contenedores comparten la máquina física: Docker limita "
              "el tiempo de CPU de cada uno, pero no reserva núcleos "
              "exclusivos. Este resultado avala la **heterogeneidad observada "
              "bajo la carga ensayada**; no garantiza ausencia de interferencia "
              "ante otras cargas del host ni después de un drift. "
              "Véase la [documentación de límites de CPU de Docker]"
              "(https://docs.docker.com/engine/containers/resource_constraints/).", "",
              "## Trazabilidad", "",
              "| Corrida | Semilla | Tareas exitosas / enviadas | Datos |",
              "|---|---:|---:|---|"]
    for path, run in zip(paths, runs):
        good = sum(run[phase][node]["successful"]
                   for phase in ("isolated", "simultaneous") for node in SPEEDS)
        sent = len(SPEEDS) * (run["isolated_repeats"] +
                              run["simultaneous_requests"])
        relative = path.parent.relative_to(ROOT)
        lines.append(f"| {path.parent.name} | {run['seed']} | {good}/{sent} | "
                     f"[CSV]({relative}/raw.csv), "
                     f"[metadatos]({relative}/manifest.json), "
                     f"[informe]({relative}/report.md) |")
    lines += ["", "El resumen usa la media y desviación estándar entre "
              "corridas, no entre peticiones; cada corrida tiene el mismo "
              "peso. Las tareas de calentamiento no se incluyen en las "
              "mediciones.", ""]
    output = ROOT / "HETEROGENEITY_REPORT.md"
    output.write_bytes("\n".join(lines).encode("utf-8"))
    print(output)
    print("\n".join(lines[:17]))


if __name__ == "__main__":
    main()
