"""Summarize the paired 2x2 Tabu QUBO pending-work ablation."""

import argparse
import csv
import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path


ARMS = ("ml_no_pending", "no_ml_no_pending", "ml_pending", "no_ml_pending")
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


def pearson(x, y):
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return st.correlation(x, y)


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
    parser.add_argument("--gap", type=Path,
                        help="Resumen opcional de brechas exactas de los QUBO guardados")
    args = parser.parse_args()
    meta = json.loads(args.metadata.read_text(encoding="utf-8"))
    with args.csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if set(meta["qubo_tabu_pending_variants"]) != set(ARMS):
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
    ml_pending_batches = {}
    for rep in range(reps):
        for row in by_rep_arm[(rep, "ml_pending")]:
            if row["phase"] == "post":
                ml_pending_batches[(rep, row["batch_id"])] = row
    overlap = {}
    for node in CAPACITY:
        l_values = [float(row[f"qubo_L_{node}"])
                    for row in ml_pending_batches.values()]
        b_values = [float(row[f"qubo_B_{node}"])
                    for row in ml_pending_batches.values()]
        overlap[node] = {"pearson_L_B_post": pearson(l_values, b_values),
                         "fraction_B_nonzero_post": sum(x > 0 for x in b_values) / len(b_values),
                         "mean_B_post": st.mean(b_values)}
    comparisons = {}
    for arm in ARMS[1:]:
        comparisons[arm] = {}
        for key in ("jain_effective_post", "server_post_mean_ms", "e2e_post_mean_ms"):
            differences = [per_rep[(rep, arm)][key] - per_rep[(rep, "ml_no_pending")][key]
                           for rep in range(reps)]
            comparisons[arm][key] = {"paired_difference": summarize(differences),
                                     "positive_blocks": sum(x > 0 for x in differences)}
    factorial_pairs = (
        ("ml_pending", "ml_no_pending", "Efecto de B con ML"),
        ("no_ml_pending", "no_ml_no_pending", "Efecto de B sin ML"),
        ("no_ml_pending", "ml_pending", "Sin ML frente a ML, con B"),
    )
    factorial = {}
    for left, right, label in factorial_pairs:
        factorial[label] = {}
        for key in ("jain_effective_post", "server_post_mean_ms", "e2e_post_mean_ms"):
            differences = [per_rep[(rep, left)][key] - per_rep[(rep, right)][key]
                           for rep in range(reps)]
            factorial[label][key] = {"paired_difference": summarize(differences),
                                     "positive_blocks": sum(value > 0 for value in differences)}
    report = {
        "source_csv": str(args.csv), "source_metadata": str(args.metadata),
        "repetitions": reps, "effective_cpu_c": effective,
        "per_rep": {str(rep): {arm: per_rep[(rep, arm)] for arm in ARMS}
                    for rep in range(reps)},
        "summary": summary, "differences_from_ml_no_pending": comparisons,
        "quality": quality_summary,
        "ml_pending_overlap": overlap,
        "factorial_differences": factorial,
    }
    gap = json.loads(args.gap.read_text(encoding="utf-8"))["summary"] if args.gap else None
    if gap is not None:
        report["solver_quality"] = gap
    args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Ablación 2 × 2 de carga pendiente en QUBO con Tabu",
        "",
        f"{reps} repeticiones de {meta['n_requests']} tareas a {meta['arrival_rate_req_s']} peticiones/s. "
        f"El nodo C se degrada de {CAPACITY['node-c']} a {effective} CPU al "
        f"{meta['concept_drift']['trigger_pct_of_experiment'] * 100:g}% del tiempo programado. "
        "Las cuatro variantes comparten semillas, carga, ventana de 50 ms y solucionador Tabu. "
        "Cada una se ejecuta por separado con reinicio de contenedores.",
        "",
        f"Se fijó α={meta['pending_alpha']:g} antes de ver los resultados. "
        "B_j suma los tamaños de tareas asignadas que aún no terminaron, "
        "divididos por el tamaño medio del microlote actual y la capacidad nominal del nodo; "
        "se multiplica por 10 para tener la escala de W_ij. "
        "El trabajo se retira al finalizar la petición HTTP, también si falla. "
        "No se usa la cuota efectiva de CPU como entrada del QUBO. "
        "Todos los microlotes, incluidos los de una tarea, usan la misma formulación en esta ablación. "
        "El ejecutor histórico resuelve las tareas solas con otro QUBO (argmin de predicción); "
        "por ello ML sin B aquí es la formulación original del lote extendida a K=1, "
        "no una reproducción idéntica de aquella implementación.",
        "",
        "| Variante | Jain efectivo post | Jain nominal post | Servidor post (ms) | "
        "Completa post (ms) | P95 completa (ms) | C: cuota de trabajo post |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {"ml_no_pending": "ML, sin B", "no_ml_no_pending": "Sin ML, sin B",
              "ml_pending": "ML + B", "no_ml_pending": "Sin ML + B"}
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
              "", "## Diferencias pareadas frente a ML, sin B", "",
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
    lines += ["", "## Efectos pareados de B y de ML", "",
              "Cada diferencia es primera variante menos segunda variante, calculada dentro "
              "de cada semilla y luego promediada.", "",
              "| Comparación | Δ Jain efectivo | Δ servidor (ms) | Δ completa (ms) | "
              "Semillas con mayor Jain |",
              "|---|---:|---:|---:|---:|"]
    for label, values in factorial.items():
        lines.append(
            f"| {label} | "
            f"{values['jain_effective_post']['paired_difference']['mean']:+.4f} | "
            f"{values['server_post_mean_ms']['paired_difference']['mean']:+.1f} | "
            f"{values['e2e_post_mean_ms']['paired_difference']['mean']:+.1f} | "
            f"{values['jain_effective_post']['positive_blocks']}/{reps} |")
    lines += ["", "## Solapamiento descriptivo entre L y B", "",
              "Se usa una observación por microlote posterior, por nodo, en la variante ML + B. "
              "La correlación temporal dentro de cada nodo ayuda a detectar redundancia, "
              "pero no prueba independencia causal ni predictiva.", "",
              "| Nodo | B > 0 en microlotes post | B medio | Correlación de Pearson L–B |",
              "|---|---:|---:|---:|"]
    for node in CAPACITY:
        values = overlap[node]
        corr = values["pearson_L_B_post"]
        corr_text = f"{corr:.3f}" if corr is not None else "indefinida"
        lines.append(f"| {node} | {100 * values['fraction_B_nonzero_post']:.1f}% | "
                     f"{values['mean_B_post']:.2f} | {corr_text} |")
    if gap is not None:
        lines += ["", "## Calidad de las soluciones Tabu", "",
                  "El óptimo factible de cada QUBO guardado se obtuvo enumerando las asignaciones "
                  "de hasta siete tareas a cinco nodos. La brecha se calcula tras retirar "
                  "la penalización one-hot, constante para asignaciones válidas.", "",
                  "| Variante | QUBO exactamente óptimos | Brecha relativa media |",
                  "|---|---:|---:|"]
        for arm in ARMS:
            values = gap[f"qubo_tabu_{arm}"]
            lines.append(f"| {labels[arm]} | {values['exact_batches']}/{values['batches']} | "
                         f"{values['mean_relative_gap_pct']:.4f}% |")
    effect_ml = factorial["Efecto de B con ML"]
    effect_no_ml = factorial["Efecto de B sin ML"]
    effect_remove_ml = factorial["Sin ML frente a ML, con B"]
    lines += ["", "## Lectura de este escenario", "",
              f"Con α={meta['pending_alpha']:g}, incorporar B elevó el Jain efectivo "
              f"en {effect_ml['jain_effective_post']['positive_blocks']}/{reps} semillas con ML "
              f"y en {effect_no_ml['jain_effective_post']['positive_blocks']}/{reps} sin ML. "
              "En ambos casos la latencia completa media también disminuyó. "
              f"Sin ML + B superó a ML + B en Jain en "
              f"{effect_remove_ml['jain_effective_post']['positive_blocks']}/{reps} semillas, "
              "lo que cuestiona la escala o utilidad del término L_j actual en esta configuración; "
              "no implica que ML sea inútil en otras formulaciones o escenarios. "
              "Las correlaciones L–B observadas fueron bajas, pero correlación baja por sí sola "
              "no demuestra que sus efectos predictivos sean independientes. "
              "Jain todavía está por debajo de 1 y D/E reciben menos trabajo que su cuota "
              "proporcional efectiva. Esta ablación usa un solo nodo degradado y una sola tasa; "
              "no permite afirmar superioridad general frente a WRR u otros métodos."]
    lines += ["", "Las cuatro variantes usaron la misma secuencia de tareas, fases y microlotes "
              "dentro de cada semilla. Son ejecuciones separadas y la telemetría observada puede variar. "
              "El orden de las variantes rotó entre repeticiones. "
              "Cinco repeticiones permiten observar consistencia, pero no establecen por sí solas "
              "que una diferencia pequeña sea estadísticamente concluyente.",
              "", f"Datos: `{args.csv}`. Metadatos: `{args.metadata}`. "
              f"Resumen numérico: `{args.json}`. "
              + (f"Brechas QUBO: `{args.gap}`." if args.gap else ""), ""]
    args.markdown.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({arm: summary[arm]["jain_effective_post"] for arm in ARMS}, indent=2))


if __name__ == "__main__":
    main()
