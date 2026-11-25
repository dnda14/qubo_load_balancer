"""Compare CatBoost feature groups using independent validation and test runs.

The supplied training_data.json is used only for fitting. Validation chooses
the feature group; a later, separately collected run supplies the final test.
The worker node and the nominal/degraded phase are evaluation metadata, never
model inputs. The deployed models and feature builder are left untouched.
"""

import argparse
import json
import math
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import requests
from catboost import CatBoostRegressor

from balancers.strategies import build_features
from common.config import LOCAL_NODES, NODE_SPEED
from common.docker_workers import COMPOSE_PROJECT, restart_node_containers
from common.stats_poller import StatsPoller
from loadgen.generator import generate_task_sizes


ROOT = Path(__file__).resolve().parent
FEATURES = (
    "task_size",
    "active_requests",
    "avg_recent_latency_ms",
    "delta_active_requests",
    "delta_avg_latency_ms",
    "estimated_service_time",
    "staleness_ms",
    "node_utilization",
)
GROUPS = {
    "Original": (0, 1, 2, 3, 4, 5, 6, 7),
    "G1": (0, 5),
    "G2": (0, 5, 1),
    "G3": (0, 5, 2),
    "G4": (0, 5, 1, 2),
    "G5": (0, 5, 1, 2, 3, 4),
    "G6": (0, 5, 1, 2, 3, 4, 6),
}
DESCRIPTIONS = {
    "Original": "Ocho entradas originales, incluida node_utilization redundante",
    "G1": "Base estática: tamaño y trabajo/capacidad nominal",
    "G2": "Base + congestión: solicitudes activas",
    "G3": "Base + historial: latencia reciente",
    "G4": "Estado combinado: congestión e historial",
    "G5": "Estado + tendencias: ambos deltas",
    "G6": "Modelo completo depurado: G5 + antigüedad del estado",
}
COMPOSE = ["docker", "compose", "-f", str(ROOT / "docker-compose.yml"),
           "-p", COMPOSE_PROJECT]


def send_one(node, task_size, poller, phase, index):
    stats = poller.get_stats(node["id"])
    staleness = poller.get_staleness_ms(node["id"])
    features = build_features(stats, task_size, NODE_SPEED[node["id"]],
                              staleness if staleness is not None else 0.0)
    record = {"X": features, "node": node["id"], "phase": phase,
              "request_index": index, "y": None, "error": None}
    try:
        response = requests.post(node["url"] + "/process",
                                 json={"task_size": task_size}, timeout=15)
        response.raise_for_status()
        record["y"] = float(response.json()["latency_ms"])
    except (requests.RequestException, ValueError, KeyError) as exc:
        record["error"] = repr(exc)
    return record


def collect_phase(n, rate, seed, poller, phase, probabilities):
    rng = random.Random(seed)
    sizes = generate_task_sizes(n, seed=seed)
    intervals = np.random.default_rng(seed).exponential(1.0 / rate, size=n)
    arrivals = np.cumsum(intervals)
    start = time.time()
    with ThreadPoolExecutor(max_workers=60) as pool:
        futures = []
        for index, (size, arrival) in enumerate(zip(sizes, arrivals)):
            remaining = start + arrival - time.time()
            if remaining > 0:
                time.sleep(remaining)
            node = rng.choices(LOCAL_NODES, weights=probabilities, k=1)[0]
            futures.append(pool.submit(send_one, node, size, poller, phase, index))
        return [future.result() for future in futures]


def collect_run(n_normal, rate, seed):
    """Use the same workload and drift recipe as train_model.py."""
    restart_node_containers(LOCAL_NODES)
    poller = StatsPoller(LOCAL_NODES, interval_ms=50, concurrent=True)
    speeds = [NODE_SPEED[node["id"]] for node in LOCAL_NODES]
    probabilities = [speed / sum(speeds) for speed in speeds]
    poller.start()
    records = []
    fault_container = f"{COMPOSE_PROJECT}-node-a-1"
    degraded = False
    try:
        records.extend(collect_phase(n_normal, rate, seed, poller,
                                     "normal", probabilities))
        subprocess.run(["docker", "update", "--cpus", "0.4", fault_container],
                       check=True, capture_output=True)
        degraded = True
        time.sleep(2)  # Let the new state reach /stats.
        records.extend(collect_phase(n_normal // 2, rate, seed + 1000, poller,
                                     "degraded", probabilities))
    finally:
        if degraded:
            subprocess.run(["docker", "update", "--cpus",
                            str(NODE_SPEED["node-a"]), fault_container],
                           check=True, capture_output=True)
        poller.stop()
    valid = [record for record in records if record["y"] is not None]
    return valid, len(records) - len(valid)


def matrix(records, columns):
    return np.asarray([[record["X"][column] for column in columns]
                       for record in records], dtype=float)


def fit_models(training):
    models = {}
    for name, columns in GROUPS.items():
        print(f"Entrenando {name}: {', '.join(FEATURES[i] for i in columns)}", flush=True)
        model = CatBoostRegressor(iterations=400, depth=6, learning_rate=0.08,
                                  loss_function="RMSE", verbose=False,
                                  random_seed=42)
        model.fit(matrix(training, columns),
                  np.asarray([row["y"] for row in training], dtype=float))
        models[name] = model
    return models


def error_metrics(records, predictions):
    actual = np.asarray([row["y"] for row in records], dtype=float)
    errors = actual - np.asarray(predictions, dtype=float)
    return {"n": len(records), "mae_ms": float(np.mean(np.abs(errors))),
            "rmse_ms": float(np.sqrt(np.mean(errors ** 2)))}


def evaluate(records, model, columns):
    predictions = np.asarray(model.predict(matrix(records, columns)), dtype=float)
    result = {"overall": error_metrics(records, predictions)}
    for field, values in (("phase", ("normal", "degraded")),
                          ("node", tuple(node["id"] for node in LOCAL_NODES))):
        result[field] = {}
        for value in values:
            indices = [i for i, row in enumerate(records) if row[field] == value]
            if indices:
                result[field][value] = error_metrics(
                    [records[i] for i in indices], predictions[indices])
    # Give normal and degraded conditions equal influence in the selection.
    phase_mse = [result["phase"][p]["rmse_ms"] ** 2
                 for p in ("normal", "degraded")]
    result["balanced_rmse_ms"] = math.sqrt(sum(phase_mse) / 2)

    sample = matrix(records[:min(len(records), 200)], columns)
    model.predict(sample[:1])  # Warm up the prediction path.
    started = time.perf_counter()
    for row in sample:
        model.predict(row.reshape(1, -1))
    result["inference_mean_ms"] = (time.perf_counter() - started) * 1000 / len(sample)
    return result


def fmt(value):
    return f"{value:.2f}"


def results_table(evaluations, names):
    lines = ["| Grupo | n | MAE (ms) | RMSE (ms) | RMSE normal | RMSE degradado | RMSE equilibrado | Inferencia por predicción (ms) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in names:
        result = evaluations[name]
        lines.append("| " + " | ".join([
            name, str(result["overall"]["n"]), fmt(result["overall"]["mae_ms"]),
            fmt(result["overall"]["rmse_ms"]),
            fmt(result["phase"]["normal"]["rmse_ms"]),
            fmt(result["phase"]["degraded"]["rmse_ms"]),
            fmt(result["balanced_rmse_ms"]), fmt(result["inference_mean_ms"]),
        ]) + " |")
    return lines


def detailed_table(evaluations, names, field):
    lines = ["| Grupo | " + ("Fase" if field == "phase" else "Nodo") +
             " | n | MAE (ms) | RMSE (ms) |", "|---|---|---:|---:|---:|"]
    for name in names:
        for key, metrics in evaluations[name][field].items():
            lines.append(f"| {name} | {key} | {metrics['n']} | "
                         f"{fmt(metrics['mae_ms'])} | {fmt(metrics['rmse_ms'])} |")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-normal", type=int, default=400,
                        help="Normal observations per independent run; degraded gets half")
    parser.add_argument("--rate", type=float, default=14.5,
                        help="Requests per second in the independent runs")
    parser.add_argument("--validation-seed", type=int, default=10042)
    parser.add_argument("--test-seed", type=int, default=20042)
    parser.add_argument("--training-data", default="data/training_data.json")
    parser.add_argument("--training-rate", type=float, default=11.0)
    parser.add_argument("--report-path", default="FEATURE_GROUP_STUDY.md")
    parser.add_argument("--output-prefix", default="feature_groups")
    parser.add_argument("--manage-compose", action="store_true")
    args = parser.parse_args()
    if (args.n_normal < 10 or args.rate <= 0 or args.training_rate <= 0
            or args.validation_seed == args.test_seed):
        parser.error("Use n-normal >= 10, positive rates and distinct holdout seeds")

    training_path = ROOT / args.training_data
    source = json.loads(training_path.read_text(encoding="utf-8"))
    if len(source["X"]) != len(source["y"]) or any(len(x) != 8 for x in source["X"]):
        raise ValueError("training_data.json does not have the expected 8-feature schema")
    training = [{"X": x, "y": y} for x, y in zip(source["X"], source["y"])]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = ROOT / "results" / f"{args.output_prefix}_{timestamp}"
    output.mkdir(parents=True)
    if args.manage_compose:
        subprocess.run(COMPOSE + ["up", "-d"], check=True)
    try:
        print("Recolectando validación independiente...", flush=True)
        validation, val_failed = collect_run(args.n_normal, args.rate,
                                             args.validation_seed)
        (output / "validation.json").write_bytes(json.dumps(validation, indent=2).encode("utf-8"))
        if not validation or {r["phase"] for r in validation} != {"normal", "degraded"}:
            raise RuntimeError("Validation run did not cover both phases")

        models = fit_models(training)
        val_scores = {name: evaluate(validation, model, GROUPS[name])
                      for name, model in models.items()}
        candidates = [name for name in GROUPS if name != "Original"]
        rank = lambda name: (val_scores[name]["balanced_rmse_ms"],
                             val_scores[name]["overall"]["mae_ms"])
        best_pruned = min(candidates, key=rank)
        winner = min(GROUPS, key=rank)
        print(f"Mejor grupo depurado: {best_pruned}; ganador general: {winner}", flush=True)

        print("Recolectando prueba final independiente...", flush=True)
        test, test_failed = collect_run(args.n_normal, args.rate, args.test_seed)
        (output / "test.json").write_bytes(json.dumps(test, indent=2).encode("utf-8"))
        if not test or {r["phase"] for r in test} != {"normal", "degraded"}:
            raise RuntimeError("Test run did not cover both phases")
        test_scores = {name: evaluate(test, models[name], GROUPS[name])
                       for name in ("Original", best_pruned)}
        models["Original"].save_model(str(output / "reference_model.cbm"))
        models[best_pruned].save_model(str(output / "selected_model.cbm"))
    finally:
        if args.manage_compose:
            subprocess.run(COMPOSE + ["down"], check=True)

    manifest = {
        "training_source": str(training_path.relative_to(ROOT)),
        "training_observations": len(training),
        "historical_training_phases": {"normal": 1500, "degraded": 750},
        "training_rate_req_s": args.training_rate,
        "holdout_normal_observations_requested": args.n_normal,
        "holdout_degraded_observations_requested": args.n_normal // 2,
        "holdout_rate_req_s": args.rate,
        "validation_seed": args.validation_seed,
        "test_seed": args.test_seed,
        "validation_failures": val_failed,
        "test_failures": test_failed,
        "model": {"type": "CatBoostRegressor", "iterations": 400, "depth": 6,
                  "learning_rate": 0.08, "loss_function": "RMSE", "random_seed": 42,
                  "early_stopping": False},
        "group_features": {name: [FEATURES[i] for i in columns]
                           for name, columns in GROUPS.items()},
        "selection_criterion": "minimum validation balanced_rmse_ms, tie by overall MAE",
        "winner": winner,
        "best_pruned": best_pruned,
        "saved_models": {"reference": "reference_model.cbm",
                         "best_pruned": "selected_model.cbm"},
        "validation": val_scores,
        "test": test_scores,
    }
    (output / "manifest.json").write_bytes(json.dumps(manifest, indent=2).encode("utf-8"))

    lines = ["# Selección de características para CatBoost", "",
             "Comparación exploratoria de seis grupos y el vector original de ocho entradas.",
             "Los grupos candidatos excluyen `node_utilization`, que es exactamente "
             "`active_requests / 8`. El modelo original se reentrenó con el mismo "
             "conjunto y los mismos hiperparámetros para una comparación controlada; "
             "no se usa aquí el modelo desplegado con parada en validación.", "",
             "## Grupos conceptuales", "",
             "| Grupo conceptual | Características disponibles | Función |",
             "|---|---|---|",
             "| Carga de trabajo | `task_size` | Tamaño de la tarea. |",
             "| Capacidad del nodo | `estimated_service_time` | Trabajo dividido por capacidad nominal; no es tiempo medido. |",
             "| Congestión | `active_requests`; originalmente `node_utilization` | Solicitudes activas. La segunda variable es redundante y se excluye de G1–G6. |",
             "| Historial | `avg_recent_latency_ms` | Rendimiento reciente del nodo. |",
             "| Tendencia temporal | `delta_active_requests`, `delta_avg_latency_ms` | Cambios entre consultas de estado. |",
             "| Calidad de información | `staleness_ms` | Tiempo desde la última actualización del estado. |",
             "", "## Grupos comparados", "",
             "| Grupo | Concepto | Características |", "|---|---|---|"]
    for name, columns in GROUPS.items():
        lines.append(f"| {name} | {DESCRIPTIONS[name]} | "
                     f"{', '.join('`' + FEATURES[i] + '`' for i in columns)} |")
    lines.extend(["", "## Datos y protocolo", "",
                  f"Entrenamiento: {len(training)} observaciones de `{args.training_data}` "
                  f"a {args.training_rate} peticiones/s "
                  "(1500 normales y 750 con A degradado). El archivo no "
                  "guarda el nodo ni la fase de cada fila. Objetivo: latencia real "
                  "dentro del servidor, en ms.",
                  f"Validación: {len(validation)} observaciones válidas, "
                  f"semilla {args.validation_seed}, {val_failed} fallos. "
                  f"Prueba final: {len(test)} observaciones válidas, "
                  f"semilla {args.test_seed}, {test_failed} fallos. "
                  f"Ambas corridas tienen {args.n_normal} tareas normales y "
                  f"{args.n_normal // 2} degradadas solicitadas, a {args.rate} peticiones/s, "
                  "y reinician los cinco contenedores antes de comenzar. "
                  "Nodos y fases se registran solo como metadatos de evaluación.",
                  "Las corridas son independientes, aunque comparten el mismo equipo "
                  "físico; sus tiempos exactos pueden variar entre ejecuciones.",
                  "Se fijaron iteraciones=400, profundidad=6, aprendizaje=0.08, "
                  "RMSE y semilla=42. No se ajustaron hiperparámetros ni se usó "
                  "la prueba final para seleccionar características.",
                  "La selección minimiza la RMSE de validación con peso igual "
                  "para las fases normal y degradada: "
                  "sqrt((RMSE_normal² + RMSE_degradado²)/2). "
                  "En caso de empate, se usa MAE global.", "",
                  "## Validación: selección", ""])
    lines.extend(results_table(val_scores, GROUPS))
    lines.extend(["", f"**Mejor grupo depurado: {best_pruned}. "
                  f"Ganador general de validación: {winner}.** "
                  "Ambas decisiones se tomaron antes de la prueba final.",
                  "", "## Prueba final: mejor grupo depurado frente al original", ""])
    lines.extend(results_table(test_scores, ("Original", best_pruned)))
    lines.extend(["", "### Error por fase", ""])
    lines.extend(detailed_table(test_scores, ("Original", best_pruned), "phase"))
    lines.extend(["", "### Error por nodo", ""])
    lines.extend(detailed_table(test_scores, ("Original", best_pruned), "node"))
    original_test = test_scores["Original"]
    pruned_test = test_scores[best_pruned]
    runner_up = min((name for name in candidates if name != best_pruned),
                    key=lambda name: val_scores[name]["balanced_rmse_ms"])
    best_degraded = min(GROUPS, key=lambda name:
                        val_scores[name]["phase"]["degraded"]["rmse_ms"])
    lines.extend(["", "## Interpretación", "",
                  f"En validación, {best_pruned} obtuvo RMSE equilibrado "
                  f"{fmt(val_scores[best_pruned]['balanced_rmse_ms'])} ms y "
                  f"{runner_up} obtuvo {fmt(val_scores[runner_up]['balanced_rmse_ms'])} ms. "
                  f"El ganador general, considerando también el original, fue {winner} "
                  f"con {fmt(val_scores[winner]['balanced_rmse_ms'])} ms. "
                  "Las diferencias deben interpretarse como exploratorias.",
                  f"Si se prioriza exclusivamente el escenario degradado, "
                  f"{best_degraded} tuvo la menor RMSE de validación en esa fase "
                  f"({fmt(val_scores[best_degraded]['phase']['degraded']['rmse_ms'])} ms). "
                  "La prueba final evalúa el original y el mejor depurado.",
                  f"En la prueba final, {best_pruned} tuvo RMSE global "
                  f"{fmt(pruned_test['overall']['rmse_ms'])} ms "
                  f"frente a {fmt(original_test['overall']['rmse_ms'])} ms "
                  f"del original. Su MAE fue {fmt(pruned_test['overall']['mae_ms'])} "
                  f"frente a {fmt(original_test['overall']['mae_ms'])} ms. "
                  f"Durante la degradación, su RMSE fue "
                  f"{fmt(pruned_test['phase']['degraded']['rmse_ms'])} "
                  f"frente a {fmt(original_test['phase']['degraded']['rmse_ms'])} ms. "
                  "Una diferencia pequeña en una "
                  "sola prueba independiente no establece superioridad "
                  "estadística ni justifica sustituir el modelo principal.", "",
                  "El tiempo de inferencia es el promedio de predicciones "
                  "individuales sobre hasta 200 filas de cada conjunto, medido "
                  "en este equipo. No incluye lectura de telemetría ni construcción "
                  "de QUBO. Una mejora predictiva no demuestra por sí sola una "
                  "mejora en Jain o latencia del balanceador: eso requiere otra "
                  "comparación de estrategias.", "",
                  f"Datos y resultados detallados: `results/{output.name}/`.", ""])
    report = "\n".join(lines)
    report_path = ROOT / args.report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_bytes(report.encode("utf-8"))
    print(report, flush=True)


if __name__ == "__main__":
    main()
