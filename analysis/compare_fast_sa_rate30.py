"""Compare historical and fast simulated annealing in the paired 30 req/s run."""

import argparse
import csv
import json
import statistics as st
from collections import Counter
from pathlib import Path


CAPACITY = {"node-a": 1.0, "node-b": 0.8, "node-c": 0.65,
            "node-d": 0.5, "node-e": 0.4}
STRATEGIES = ("Round Robin", "Weighted Round Robin", "ML-Argmin",
              "ml_qubo_batch_catboost", "ml_qubo_batch_fast_catboost")
STAGES = ("queue_before_decision_ms", "decision_wall_ms",
          "dispatch_after_decision_ms", "http_ms")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mean(rows, key):
    return st.mean(float(row[key]) for row in rows)


def percentile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def jain(rows, effective):
    load = []
    for node, nominal in CAPACITY.items():
        capacity = 0.4 if effective and node == "node-a" else nominal
        work = sum(float(row["task_size"]) for row in rows if row["node"] == node)
        load.append(work / capacity)
    return sum(load) ** 2 / (len(load) * sum(value ** 2 for value in load))


def check_run(rows, meta):
    if meta["n_requests"] != 400 or meta["arrival_rate_req_s"] != 30:
        raise ValueError("Expected the 400-request, 30 req/s protocol")
    if (meta["model_dir"] != "data/rate30" or meta["seeds"] != [42]
            or meta["arrival_seeds"] != [42]
            or meta["change_delay_s"] != 6.0
            or meta["concept_drift"]["cpu_after"] != 0.4
            or meta["qubo_interaction"] != "joint"):
        raise ValueError("Experimental protocol differs from the original 30 req/s run")
    counts = Counter(row["strategy"] for row in rows)
    if counts != {strategy: 400 for strategy in STRATEGIES}:
        raise ValueError(f"Missing or extra strategy records: {counts}")
    groups = {name: [row for row in rows if row["strategy"] == name]
              for name in STRATEGIES}
    reference = [(r["task_size"], r["phase"]) for r in groups[STRATEGIES[0]]]
    for name, group in groups.items():
        if [(r["task_size"], r["phase"]) for r in group] != reference:
            raise ValueError(f"Workload or phases differ for {name}")
    a, b = (groups["ml_qubo_batch_catboost"],
            groups["ml_qubo_batch_fast_catboost"])
    if [(r["batch_id"], r["batch_size"]) for r in a] != [
            (r["batch_id"], r["batch_size"]) for r in b]:
        raise ValueError("QUBO microbatches differ")
    error = max(abs(float(row["latency_ms"]) -
                    sum(float(row[key]) for key in STAGES)) for row in rows)
    if error > 0.1:
        raise ValueError(f"Latency stages do not add up: {error:.3f} ms")
    return groups, error


def summarize(groups):
    result = {}
    for name, rows in groups.items():
        post = [row for row in rows if row["phase"] == "post"]
        result[name] = {
            "n": len(post),
            "jain_effective": jain(post, True),
            "jain_nominal": jain(post, False),
            "server_ms": mean(post, "server_latency_ms"),
            "e2e_ms": mean(post, "latency_ms"),
            "e2e_p95_ms": percentile([float(r["latency_ms"]) for r in post], .95),
            "queue_ms": mean(post, "queue_before_decision_ms"),
            "decision_ms": mean(post, "decision_wall_ms"),
            "pre_arrival_post_decision": sum(
                row["phase"] == "pre" and row["decision_phase"] == "post"
                for row in rows),
        }
        if name.startswith("ml_qubo_batch_"):
            batches = {row["batch_id"]: row for row in rows}
            multi = [row for row in batches.values() if int(row["batch_size"]) > 1]
            result[name]["multi_batches"] = len(multi)
            result[name]["batch_sizes"] = dict(sorted(Counter(
                int(row["batch_size"]) for row in batches.values()).items()))
            result[name]["solver_mean_ms"] = mean(multi, "solver_ms")
            result[name]["solver_total_ms"] = sum(float(row["solver_ms"])
                                                   for row in multi)
            result[name]["num_reads_mean"] = mean(multi, "num_reads")
            result[name]["inference_mean_ms"] = mean(multi, "model_inference_ms")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("FAST_SA_RATE30.md"))
    parser.add_argument("--old-csv", type=Path,
                        default=Path("results/dynamic_experiment_20261125_060158.csv"))
    args = parser.parse_args()
    meta_path = args.new_csv.with_name(args.new_csv.name.replace(
        "dynamic_experiment_", "metadata_").replace(".csv", ".json"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    groups, error = check_run(read_csv(args.new_csv), meta)
    result = summarize(groups)
    old_rows = read_csv(args.old_csv)
    old_qubo = [r for r in old_rows if r["strategy"] == "ml_qubo_batch_catboost"]
    old_post = [r for r in old_qubo if r["phase"] == "post"]
    historical, fast = (result["ml_qubo_batch_catboost"],
                        result["ml_qubo_batch_fast_catboost"])

    labels = {"Round Robin": "RR", "Weighted Round Robin": "WRR",
              "ML-Argmin": "ML-Argmin", "ml_qubo_batch_catboost": "QUBO + SA histórico",
              "ml_qubo_batch_fast_catboost": "QUBO + SA rápido"}
    lines = ["# Recocido rápido frente al histórico a 30 peticiones/s", "",
             "Una repetición de 400 peticiones por estrategia con CatBoost de "
             "`data/rate30/`, semillas de tareas y llegadas 42, ventana de "
             "microlotes de 50 ms, sublotes de hasta 8 tareas y degradación de "
             "A de 1,00 a 0,40 CPU a los 6 s. Las dos variantes QUBO usan la "
             "misma función objetivo, los mismos términos cuadráticos, "
             "las mismas características y la misma decodificación. "
             "Solo cambia la intensidad de `dimod.SimulatedAnnealingSampler`: "
             "histórico `max(20, 5K)` lecturas con barridos predeterminados; "
             "rápido 1 lectura y 10 barridos por sublote de K>1. "
             "Para K=1, ambos usan la misma ruta de decisión individual. "
             "Esta variante rápida difiere de `MLQuboBatchLight`, que además "
             "modifica la función QUBO.", "",
             "Cada estrategia recibió los mismos tamaños y fases de llegada. "
             "Las dos variantes QUBO también tuvieron exactamente los mismos "
             "microlotes. El índice de Jain efectivo usa la suma de tamaños "
             "por nodo dividida por su capacidad tras la degradación. "
             "La fase posterior se determina por la llegada programada. "
             f"Las cuatro etapas de latencia reconstruyen la latencia completa "
             f"con error máximo {error:.4f} ms.", "",
             "## Resultados posteriores al cambio", "",
             "| Estrategia | n | Jain efectivo | Jain nominal | Servidor medio (ms) | Extremo a extremo medio (ms) | P95 extremo a extremo (ms) | Espera antes de decidir (ms) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in STRATEGIES:
        x = result[name]
        lines.append(f"| {labels[name]} | {x['n']} | {x['jain_effective']:.4f} | "
                     f"{x['jain_nominal']:.4f} | {x['server_ms']:.2f} | "
                     f"{x['e2e_ms']:.2f} | {x['e2e_p95_ms']:.2f} | "
                     f"{x['queue_ms']:.2f} |")
    lines += ["", "## Costo del solucionador", "",
              "Los tiempos del solver se cuentan una vez por microlote de "
              "varias tareas; cada estrategia QUBO tuvo 125 de esos microlotes "
              "y 39 de una sola tarea. El tiempo de decisión de la tabla "
              "anterior se atribuye a cada petición que espera el microlote.", "",
              "| Variante | Lecturas medias | Solver medio por microlote múltiple (ms) | Solver total en 125 microlotes (s) | Inferencia ML media por microlote múltiple (ms) |",
              "|---|---:|---:|---:|---:|"]
    for name in ("ml_qubo_batch_catboost", "ml_qubo_batch_fast_catboost"):
        x = result[name]
        lines.append(f"| {labels[name]} | {x['num_reads_mean']:.2f} | "
                     f"{x['solver_mean_ms']:.2f} | {x['solver_total_ms']/1000:.3f} | "
                     f"{x['inference_mean_ms']:.2f} |")
    lines += ["", "## Lectura de la corrida", "",
              f"El solver rápido redujo su tiempo medio por microlote múltiple "
              f"de {historical['solver_mean_ms']:.2f} a "
              f"{fast['solver_mean_ms']:.2f} ms "
              f"({historical['solver_mean_ms']/fast['solver_mean_ms']:.0f} veces). "
              f"La latencia completa media posterior pasó de "
              f"{historical['e2e_ms']/1000:.2f} a {fast['e2e_ms']/1000:.3f} s. "
              f"El Jain efectivo fue {historical['jain_effective']:.4f} con "
              f"el histórico y {fast['jain_effective']:.4f} con el rápido. "
              "Estas diferencias describen esta ejecución, no prueban que "
              "una sola lectura siempre encuentre mejores asignaciones.",
              f"RR mantuvo Jain {result['Round Robin']['jain_effective']:.4f} "
              f"y latencia completa media {result['Round Robin']['e2e_ms']:.2f} ms; "
              "la variante rápida no lo superó en estas métricas. "
              "El servidor de la versión histórica parece más rápido porque "
              "su larga cola de decisión extendió los despachos en el tiempo; "
              "la latencia completa incluye esa espera.",
              f"En la nueva corrida histórica, {historical['pre_arrival_post_decision']} "
              "peticiones programadas antes del cambio se decidieron después; "
              f"con el solver rápido fueron {fast['pre_arrival_post_decision']}. "
              "La cola altera el estado efectivo que observan los algoritmos.",
              f"La corrida histórica previa (`{args.old_csv.name}`) sigue intacta: "
              f"Jain efectivo posterior {jain(old_post, True):.4f} y "
              f"latencia completa media {mean(old_post, 'latency_ms')/1000:.2f} s. "
              "La variación entre corridas y el orden secuencial de estrategias "
              "impiden una conclusión estadística con una sola repetición. "
              "La semilla registrada controla el generador de carga y `random` "
              "de Python; no fija explícitamente el recocido interno de `dimod`. "
              "Tampoco se registró la factibilidad de la muestra binaria, así "
              "que el resultado mide la asignación final despachada, no la "
              "calidad energética de cada solución QUBO.", "",
              f"Datos crudos: `{args.new_csv.as_posix()}`. "
              f"Metadatos: `{meta_path.as_posix()}`. "
              f"Gráfica: `results/dynamic_experiment_plot_{meta['timestamp']}.png`.", ""]
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
