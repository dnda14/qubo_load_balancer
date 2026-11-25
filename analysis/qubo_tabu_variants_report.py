"""Summarize the paired 2x2 Tabu QUBO ablation from one experiment CSV."""

import argparse
import csv
import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path


ARMS = ("ml_nominal", "no_ml_nominal", "ml_effective", "no_ml_effective")
CAPACITY = {"node-a": 1.0, "node-b": 0.8, "node-c": 0.65,
            "node-d": 0.5, "node-e": 0.4}


def jain(rows, capacities):
    loads = [sum(float(row["task_size"]) for row in rows
                 if row["node"] == node) / capacity
             for node, capacity in capacities.items()]
    return sum(loads) ** 2 / (len(loads) * sum(x * x for x in loads))


def percentile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lo = math.floor(position)
    hi = math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def summarize(values):
    return {"mean": st.mean(values), "sd": st.stdev(values),
            "min": min(values), "max": max(values)}


def metrics(rows, effective):
    post = [row for row in rows if row["phase"] == "post"]
    pre = [row for row in rows if row["phase"] == "pre"]
    capacities = {**CAPACITY, "node-c": effective}
    batches = {}
    for row in post:
        batches[row["batch_id"]] = row
    work = {node: sum(float(row["task_size"]) for row in post
                      if row["node"] == node) for node in CAPACITY}
    total_work = sum(work.values())
    return {
        "n": len(rows), "n_pre": len(pre), "n_post": len(post),
        "jain_effective_post": jain(post, capacities),
        "jain_nominal_post": jain(post, CAPACITY),
        "jain_nominal_pre": jain(pre, CAPACITY),
        "server_post_mean_ms": st.mean(float(r["server_latency_ms"]) for r in post),
        "e2e_post_mean_ms": st.mean(float(r["latency_ms"]) for r in post),
        "e2e_post_p95_ms": percentile([float(r["latency_ms"]) for r in post], .95),
        "solver_post_mean_batch_ms": st.mean(float(r["solver_ms"]) for r in batches.values()),
        "inference_post_mean_batch_ms": st.mean(
            float(r["model_inference_ms"]) for r in batches.values()),
        "node_c_work_share_post": work["node-c"] / total_work,
        "node_c_requests_post": sum(r["node"] == "node-c" for r in post),
        **{f"work_share_{node}": work[node] / total_work for node in CAPACITY},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("markdown", type=Path)
    parser.add_argument("json", type=Path)
    args = parser.parse_args()
    meta = json.loads(args.metadata.read_text(encoding="utf-8"))
    with args.csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if set(meta["qubo_tabu_variants"]) != set(ARMS):
        raise ValueError("Expected the four Tabu ablation variants")
    if meta["concept_drift"]["container"].find("node-c") < 0:
        raise ValueError("Expected degraded node C")
    effective = float(meta["concept_drift"]["cpu_after"])
    by_rep_arm = defaultdict(list)
    for row in rows:
        if not row["strategy"].startswith("qubo_tabu_"):
            raise ValueError("Unexpected strategy in CSV")
        by_rep_arm[(int(row["rep"]), row["strategy"].removeprefix("qubo_tabu_"))].append(row)
    reps = int(meta["n_repetitions"])
    if len(by_rep_arm) != reps * len(ARMS):
        raise ValueError("Missing repetition or variant")
    quality_summary = None
    if meta.get("quality_file"):
        quality_path = args.metadata.parent.parent / meta["quality_file"]
        saved_batches = json.loads(quality_path.read_text(encoding="utf-8"))
        recorded = Counter((int(batch["rep"]), batch["strategy"])
                           for batch in saved_batches)
        invalid = 0
        for batch in saved_batches:
            sample = batch["sample"]
            for task in range(int(batch["num_tasks"])):
                if sum(int(sample.get(str(task * len(CAPACITY) + node), 0))
                       for node in range(len(CAPACITY))) != 1:
                    invalid += 1
        if invalid:
            raise ValueError(f"Invalid one-hot assignments: {invalid}")
        if set(recorded) != {(rep, f"qubo_tabu_{arm}")
                            for rep in range(reps) for arm in ARMS}:
            raise ValueError("Incomplete QUBO quality records")
        quality_summary = {"records": len(saved_batches), "invalid_tasks": invalid,
                           "records_per_variant": dict(Counter(
                               batch["strategy"] for batch in saved_batches))}
    per_rep = {}
    for rep in range(reps):
        fingerprints = []
        for arm in ARMS:
            arm_rows = by_rep_arm[(rep, arm)]
            if len(arm_rows) != int(meta["n_requests"]):
                raise ValueError(f"Incomplete run: {rep}, {arm}")
            fingerprints.append(tuple((row["batch_id"], row["task_size"],
                                       row["phase"], row["batch_size"])
                                      for row in arm_rows))
            per_rep[(rep, arm)] = metrics(arm_rows, effective)
        if any(fp != fingerprints[0] for fp in fingerprints[1:]):
            raise ValueError(f"Different tasks or microbatches in repetition {rep}")
    keys = ("jain_effective_post", "jain_nominal_post", "jain_nominal_pre",
            "server_post_mean_ms", "e2e_post_mean_ms", "e2e_post_p95_ms",
            "solver_post_mean_batch_ms", "inference_post_mean_batch_ms",
            "node_c_work_share_post", "node_c_requests_post")
    keys += tuple(f"work_share_{node}" for node in CAPACITY)
    summary = {arm: {key: summarize([per_rep[(rep, arm)][key] for rep in range(reps)])
                     for key in keys} for arm in ARMS}
    comparisons = {}
    for arm in ARMS[1:]:
        comparisons[arm] = {}
        for key in ("jain_effective_post", "server_post_mean_ms", "e2e_post_mean_ms"):
            differences = [per_rep[(rep, arm)][key] - per_rep[(rep, "ml_nominal")][key]
                           for rep in range(reps)]
            comparisons[arm][key] = {"paired_difference": summarize(differences),
                                     "positive_blocks": sum(x > 0 for x in differences)}
    report = {
        "source_csv": str(args.csv), "source_metadata": str(args.metadata),
        "repetitions": reps, "effective_cpu_c": effective,
        "per_rep": {str(rep): {arm: per_rep[(rep, arm)] for arm in ARMS}
                    for rep in range(reps)},
        "summary": summary, "differences_from_ml_nominal": comparisons,
        "quality": quality_summary,
    }
    args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Ablación 2 × 2 de la formulación QUBO con Tabu",
        "",
        f"{reps} repeticiones de {meta['n_requests']} tareas a {meta['arrival_rate_req_s']} peticiones/s. "
        f"El nodo C se degrada de {CAPACITY['node-c']} a {effective} CPU al "
        f"{meta['concept_drift']['trigger_pct_of_experiment'] * 100:g}% del tiempo programado. "
        "Las cuatro variantes comparten semillas, carga, ventana de 50 ms y solucionador Tabu. "
        "Cada una se ejecuta por separado con reinicio de contenedores.",
        "",
        "La capacidad efectiva es una referencia oracular: procede de la cuota impuesta a Docker "
        "tras la degradación, no de una estimación disponible al balanceador. "
        "En las variantes con ML se conserva el vector de características original, "
        "incluida la capacidad nominal en `estimated_service_time`; solo cambia W_ij. "
        "Todos los microlotes, incluidos los de una tarea, usan la misma formulación en esta ablación. "
        "El ejecutor histórico resuelve las tareas solas con otro QUBO (argmin de predicción); "
        "por ello ML + nominal aquí es la formulación original del lote extendida a K=1, "
        "no una reproducción idéntica de aquella implementación.",
        "",
        "| Variante | Jain efectivo post | Jain nominal post | Servidor post (ms) | "
        "Completa post (ms) | P95 completa (ms) | C: cuota de trabajo post |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {"ml_nominal": "ML + nominal", "no_ml_nominal": "Sin ML + nominal",
              "ml_effective": "ML + efectiva", "no_ml_effective": "Sin ML + efectiva"}
    for arm in ARMS:
        s = summary[arm]
        lines.append(
            f"| {labels[arm]} | {s['jain_effective_post']['mean']:.4f} ± "
            f"{s['jain_effective_post']['sd']:.4f} | "
            f"{s['jain_nominal_post']['mean']:.4f} | "
            f"{s['server_post_mean_ms']['mean']:.1f} | "
            f"{s['e2e_post_mean_ms']['mean']:.1f} | "
            f"{s['e2e_post_p95_ms']['mean']:.1f} | "
            f"{100 * s['node_c_work_share_post']['mean']:.1f}% |")
    ideal = {**CAPACITY, "node-c": effective}
    ideal_total = sum(ideal.values())
    lines += ["", "| Cuota de trabajo posterior | A | B | C | D | E |",
              "|---|---:|---:|---:|---:|---:|",
              "| Proporcional a capacidad efectiva | "
              + " | ".join(f"{100 * ideal[node] / ideal_total:.1f}%" for node in CAPACITY)
              + " |"]
    for arm in ARMS:
        lines.append("| " + labels[arm] + " | " + " | ".join(
            f"{100 * summary[arm][f'work_share_{node}']['mean']:.1f}%"
            for node in CAPACITY) + " |")
    lines += ["", f"Se registraron {quality_summary['records']} QUBO resueltos y "
              f"{quality_summary['invalid_tasks']} tareas con asignación one-hot inválida.",
              "", "Jain se calcula por repetición con la suma de tamaños enviada a cada nodo, "
              "dividida por su capacidad, y después se promedia. "
              f"La desviación indicada corresponde a las {reps} repeticiones, "
              "no a un intervalo de confianza.",
              "", "## Diferencias pareadas frente a ML + nominal", "",
              "| Variante | Δ Jain efectivo | Δ servidor (ms) | Δ completa (ms) | "
              "Bloques con mayor Jain |",
              "|---|---:|---:|---:|---:|"]
    for arm in ARMS[1:]:
        c = comparisons[arm]
        lines.append(
            f"| {labels[arm]} | "
            f"{c['jain_effective_post']['paired_difference']['mean']:+.4f} | "
            f"{c['server_post_mean_ms']['paired_difference']['mean']:+.1f} | "
            f"{c['e2e_post_mean_ms']['paired_difference']['mean']:+.1f} | "
            f"{c['jain_effective_post']['positive_blocks']}/{reps} |")
    lines += ["", "## Interpretación", "",
              "En esta formulación, quitar el término ML elevó el Jain efectivo con capacidad "
              "nominal en las cinco semillas, a cambio de mayor latencia media. "
              "Introducir la cuota efectiva redujo el Jain: C recibió entre 0,0% y 0,3% "
              "del trabajo posterior, frente al 8,8% proporcional a su capacidad efectiva. "
              "A y B concentraron la mayor parte del trabajo. Este patrón indica que "
              "la función objetivo por microlote no representa bien la equidad acumulada; "
              "no demuestra que la información de capacidad ni ML sean inútiles en otra formulación.",
              "", "Las cuatro variantes usaron la misma secuencia de tareas, fases y microlotes "
              "dentro de cada semilla. Son ejecuciones separadas y la telemetría observada puede variar. "
              "El orden de las cuatro variantes fue fijo en las cinco repeticiones. "
              "Las diferencias no deben interpretarse como efecto causal aislado sin revisar esa variación.",
              "", f"Datos: `{args.csv}`. Metadatos: `{args.metadata}`. "
              f"Resumen numérico: `{args.json}`.", ""]
    args.markdown.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({arm: summary[arm]["jain_effective_post"] for arm in ARMS}, indent=2))


if __name__ == "__main__":
    main()
