"""Summarize a paired drift-time sweep from run_drift_sweep.py."""

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


STRATEGIES = ("Round Robin", "Weighted Round Robin", "ML-Argmin",
              "ml_qubo_batch_catboost")
CAPACITY = {"node-a": 1.0, "node-b": 0.7, "node-c": 0.45,
            "node-d": 0.5, "node-e": 0.4}
STAGES = ("queue_before_decision_ms", "decision_wall_ms",
          "dispatch_after_decision_ms", "http_ms")


def jain(rows, effective, fault_node="node-a", fault_after_cpus=0.4):
    load = []
    for node, nominal in CAPACITY.items():
        capacity = fault_after_cpus if effective and node == fault_node else nominal
        load.append(sum(float(row["task_size"]) for row in rows
                        if row["node"] == node) / capacity)
    return sum(load) ** 2 / (len(load) * sum(value * value for value in load))


def mean(rows, key):
    return statistics.mean(float(row[key]) for row in rows)


def fmt(values, decimals=3):
    return (f"{statistics.mean(values):.{decimals}f} ± "
            f"{statistics.stdev(values):.{decimals}f}" if len(values) > 1
            else f"{values[0]:.{decimals}f}")


def summarize(manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if any(run["status"] != "done" for run in manifest["runs"]):
        raise ValueError("El barrido todavía tiene corridas pendientes")
    fault_node = manifest.get("fault_node", "node-a")
    fault_after_cpus = manifest.get("fault_after_cpus", 0.4)
    groups = defaultdict(list)
    crossovers = defaultdict(lambda: Counter())
    max_error = 0.0
    for run in manifest["runs"]:
        path = manifest_path.parent / run["csv"]
        metadata = json.loads((manifest_path.parent / run["metadata"]).read_text(encoding="utf-8"))
        drift = metadata["concept_drift"]
        if (drift["container"] != f"lb_thesis_timing-{fault_node}-1"
                or drift["cpu_before"] != CAPACITY[fault_node]
                or drift["cpu_after"] != fault_after_cpus
                or drift["trigger_pct_of_experiment"] != run["fraction"]):
            raise ValueError(f"Metadatos de degradación incompatibles en {path.name}")
        with path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        counts = Counter(row["strategy"] for row in rows)
        if any(counts[strategy] != manifest["n_requests"] for strategy in STRATEGIES):
            raise ValueError(f"Conteo incompleto en {path.name}: {counts}")
        for row in rows:
            if (int(row["task_seed"]) != run["task_seed"]
                    or int(row["arrival_seed"]) != run["arrival_seed"]):
                raise ValueError(f"Semillas de carga incompatibles en {path.name}")
            if row["strategy"] == "ml_qubo_batch_catboost" and int(row["solver_seed"]) != run["solver_seed"]:
                raise ValueError(f"Semilla del solver incompatible en {path.name}")
            error = abs(float(row["latency_ms"]) - sum(float(row[key]) for key in STAGES))
            max_error = max(max_error, error)
        if max_error > .1:
            raise ValueError(f"La latencia no cierra: {max_error:.3f} ms")
        fraction = run["fraction"]
        for strategy in STRATEGIES:
            strategy_rows = [row for row in rows if row["strategy"] == strategy]
            scheduled = [row for row in strategy_rows if row["phase"] == "post"]
            decided = [row for row in strategy_rows if row["decision_phase"] == "post"]
            dispatched = [row for row in strategy_rows if row["dispatch_phase"] == "post"]
            for criterion, subset in (("llegada", scheduled), ("decisión", decided),
                                      ("despacho", dispatched)):
                if not subset:
                    raise ValueError(f"Sin peticiones posteriores en {path.name}: {strategy}, {criterion}")
                groups[(fraction, strategy, criterion)].append({
                    "n": len(subset), "server_ms": mean(subset, "server_latency_ms"),
                    "e2e_ms": mean(subset, "latency_ms"),
                    "j_nominal": jain(subset, False),
                    "j_effective": jain(subset, True, fault_node, fault_after_cpus)})
            crossovers[(fraction, strategy)]["pre_arrival_post_dispatch"] += sum(
                row["phase"] == "pre" and row["dispatch_phase"] == "post"
                for row in strategy_rows)
            crossovers[(fraction, strategy)]["pre_arrival_post_decision"] += sum(
                row["phase"] == "pre" and row["decision_phase"] == "post"
                for row in strategy_rows)
            crossovers[(fraction, strategy)]["pre_arrival"] += sum(
                row["phase"] == "pre" for row in strategy_rows)

    title = ("Sensibilidad al instante de degradación" if fault_node == "node-a"
             else "Degradación de un nodo mediano" if fault_node == "node-d"
             else "Degradación de un nodo pequeño" if fault_node == "node-e"
             else f"Degradación de {fault_node}")
    lines = [f"# {title}", "",
             f"Nodo degradado: {fault_node}, {CAPACITY[fault_node]} → {fault_after_cpus} vCPU.", "",
             f"Diseño: {manifest['reps_per_fraction']} bloques con semillas emparejadas; "
             f"{manifest['n_requests']} peticiones por estrategia y corrida; "
             f"{manifest['rate_req_s']} peticiones/s. "
             f"Error máximo de reconstrucción de latencia: {max_error:.6f} ms.", "",
             "Las cifras con ± son media y desviación estándar **entre corridas**. "
             "Jain se calcula por corrida y luego se resume; por ello no coincide necesariamente "
             "con aplicar Jain a la carga media de todos los nodos, como en la tabla histórica "
             "de la tesis. Este informe descriptivo no calcula valores p.", ""]
    for criterion, title in (("llegada", "Fase posterior por llegada programada"),
                             ("decisión", "Fase posterior por decisión tomada tras el cambio"),
                             ("despacho", "Fase posterior por despacho real")):
        lines += [f"## {title}", "",
                  "| Drift | Estrategia | Peticiones post | Servidor ms | Extremo a extremo ms | Jain nominal | Jain efectivo |",
                  "|---:|---|---:|---:|---:|---:|---:|"]
        for fraction in sorted({run["fraction"] for run in manifest["runs"]}):
            for strategy in STRATEGIES:
                values = groups[(fraction, strategy, criterion)]
                lines.append(f"| {fraction:.0%} | {strategy} | {sum(row['n'] for row in values)} | "
                             f"{fmt([row['server_ms'] for row in values], 2)} | "
                             f"{fmt([row['e2e_ms'] for row in values], 2)} | "
                             f"{fmt([row['j_nominal'] for row in values])} | "
                             f"{fmt([row['j_effective'] for row in values])} |")
        lines.append("")
    lines += ["## Peticiones llegadas antes que se decidieron o despacharon después", "",
              "| Drift | Estrategia | Decididas después / llegadas previas | "
              "Despachadas después / llegadas previas |",
              "|---:|---|---:|---:|"]
    for fraction in sorted({run["fraction"] for run in manifest["runs"]}):
        for strategy in STRATEGIES:
            counts = crossovers[(fraction, strategy)]
            lines.append(f"| {fraction:.0%} | {strategy} | "
                         f"{counts['pre_arrival_post_decision']} / {counts['pre_arrival']} | "
                         f"{counts['pre_arrival_post_dispatch']} / {counts['pre_arrival']} |")
    lines += ["", "La degradación se programa a una fracción del tiempo nominal `n/tasa`; "
              "el cambio físico ocurre al completar `docker update`. "
              "Este experimento descriptivo no aísla por sí solo "
              "el efecto causal del cambio de CPU.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = summarize(args.manifest)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
        print(args.out)
    else:
        print(report)


if __name__ == "__main__":
    main()
