"""Summarize historical-load reruns with additive latency stages.

Usage: python analysis/timing_rate_report.py results/dynamic_experiment_*.csv
The input files must be instrumented runs from this branch.
"""

import argparse
import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path


STAGES = ("queue_before_decision_ms", "decision_wall_ms",
          "dispatch_after_decision_ms", "http_ms")
STRATEGIES = ("Round Robin", "Weighted Round Robin", "ML-Argmin",
              "ml_qubo_batch_catboost")
CAPACITY_NOMINAL = {"node-a": 1.0, "node-b": 0.8, "node-c": 0.65,
                    "node-d": 0.5, "node-e": 0.4}


def average(rows, key):
    return statistics.mean(float(row[key]) for row in rows)


def percentile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def jain_for_phase(rows, effective=False):
    """Apply the thesis rule: mean node workload across reps, then Jain."""
    reps = sorted({(row["run_file"], row["rep"]) for row in rows})
    workloads = {node: [] for node in CAPACITY_NOMINAL}
    for run_file, rep in reps:
        subset = [row for row in rows if row["run_file"] == run_file
                  and row["rep"] == rep]
        for node in CAPACITY_NOMINAL:
            size = sum(float(row["task_size"]) for row in subset
                       if row["node"] == node)
            capacity = (.4 if effective and node == "node-a"
                        else CAPACITY_NOMINAL[node])
            workloads[node].append(size / capacity)
    mean_workloads = [statistics.mean(values) for values in workloads.values()]
    numerator = sum(mean_workloads) ** 2
    denominator = len(mean_workloads) * sum(value ** 2 for value in mean_workloads)
    return numerator / denominator if denominator else float("nan")


def summarize(paths):
    rows = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                row["run_file"] = path.name
                rows.append(row)
    if not rows or not all(all(key in row for key in STAGES) for row in rows):
        raise ValueError("Se requieren CSV instrumentados con las cuatro etapas")
    max_error = max(abs(float(row["latency_ms"]) -
                        sum(float(row[key]) for key in STAGES)) for row in rows)
    if max_error > .1:
        raise ValueError(f"La descomposición no cierra: error máximo {max_error:.3f} ms")

    lines = ["# Repetición instrumentada del experimento histórico", "",
             f"Archivos: {', '.join(path.name for path in paths)}. "
             f"Error máximo de reconstrucción: {max_error:.6f} ms.", "",
             "Cada fila representa una petición. La decisión completa se asigna a "
             "cada petición del lote porque todas la esperan; `overhead_ms` histórico "
             "es ese costo dividido entre el tamaño del lote.", "",
             "| Tasa req/s | Estrategia | Fase por llegada | N | Extremo a extremo ms | "
             "Espera previa ms | Decisión ms | Despacho ms | HTTP ms | Servidor ms |",
             "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    rates = sorted({float(row["rate_req_s"]) for row in rows})
    for rate in rates:
        for strategy in STRATEGIES:
            for phase in ("pre", "post"):
                subset = [row for row in rows if float(row["rate_req_s"]) == rate
                          and row["strategy"] == strategy and row["phase"] == phase]
                if not subset:
                    continue
                keys = ("latency_ms", *STAGES, "server_latency_ms")
                values = [average(subset, key) for key in keys]
                lines.append(f"| {rate:g} | {strategy} | {phase} | {len(subset)} | "
                             + " | ".join(f"{value:.2f}" for value in values) + " |")

    lines += ["", "## Equidad y colas por tasa", "",
              "El índice de Jain sigue la ecuación de la tesis: suma de tamaños "
              "por nodo dividida entre capacidad, promedio de carga por nodo "
              "entre repeticiones y luego cálculo del índice. La fase es la de "
              "llegada programada.", "",
              "| Tasa req/s | Estrategia | Fase | Jain nominal | Jain efectivo | "
              "P95 servidor ms | P95 extremo a extremo ms |",
              "|---:|---|---|---:|---:|---:|---:|"]
    for rate in rates:
        for strategy in STRATEGIES:
            for phase in ("pre", "post"):
                subset = [row for row in rows if float(row["rate_req_s"]) == rate
                          and row["strategy"] == strategy and row["phase"] == phase]
                if not subset:
                    continue
                nominal = jain_for_phase(subset)
                effective = jain_for_phase(subset, effective=True) if phase == "post" else None
                p95_server = percentile([float(row["server_latency_ms"])
                                         for row in subset], .95)
                p95_e2e = percentile([float(row["latency_ms"])
                                      for row in subset], .95)
                effective_text = f"{effective:.3f}" if effective is not None else "—"
                lines.append(f"| {rate:g} | {strategy} | {phase} | {nominal:.3f} | "
                             f"{effective_text} | {p95_server:.2f} | {p95_e2e:.2f} |")

    lines += ["", "## Fase de despacho real", "",
              "La fase histórica usa llegada programada. Aquí se muestra el momento "
              "de despacho respecto al inicio y fin de `docker update`.", "",
              "| Tasa req/s | Estrategia | Llegada pre / despacho post | "
              "Despacho en transición | Llegada post / despacho post |",
              "|---:|---|---:|---:|---:|"]
    for rate in rates:
        for strategy in STRATEGIES:
            subset = [row for row in rows if float(row["rate_req_s"]) == rate
                      and row["strategy"] == strategy]
            if not subset:
                continue
            counts = Counter((row["phase"], row["dispatch_phase"]) for row in subset)
            lines.append(f"| {rate:g} | {strategy} | {counts[('pre', 'post')]} | "
                         f"{sum(value for (_, dispatch), value in counts.items() if dispatch == 'transition')} | "
                         f"{counts[('post', 'post')]} |")

    lines += ["", "## Etapas internas de ML-QUBO", "",
              "Medias por lote (una observación por `batch_id`, repetición y archivo).", "",
              "| Tasa req/s | Fase por despacho | Lotes | Tamaño medio | "
              "Estado/variables ms | CatBoost ms | Formulación ms | Solver ms | Decodificación ms |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for rate in rates:
        for phase in ("pre", "transition", "post"):
            batches = {}
            for row in rows:
                if (float(row["rate_req_s"]) == rate
                        and row["strategy"] == "ml_qubo_batch_catboost"
                        and row["dispatch_phase"] == phase):
                    key = (row["run_file"], row["rep"], row["batch_id"])
                    batches.setdefault(key, row)
            subset = list(batches.values())
            if not subset:
                continue
            keys = ("batch_size", "feature_ms", "model_inference_ms",
                    "qubo_formulation_ms", "solver_ms", "decode_ms")
            values = [average(subset, key) for key in keys]
            lines.append(f"| {rate:g} | {phase} | {len(subset)} | "
                         + " | ".join(f"{value:.2f}" for value in values) + " |")
    lines += ["", "La espera previa incluye atraso acumulado del generador y "
              "espera de agrupación. HTTP fuera del worker incluye red y posibles "
              "colas internas; ninguna de esas subetapas se aisló aquí.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = summarize(args.csv)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
        print(args.out)
    else:
        print(report)


if __name__ == "__main__":
    main()
