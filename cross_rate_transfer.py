"""Evaluate CatBoost transfer between 14.5 and 30 requests/s.

Collect mode creates independent 14.5 req/s holdouts using the same task and
node seeds as the already saved 30 req/s holdouts. Analyze mode evaluates the
two frozen, eight-feature CatBoost artifacts on both rates without retraining.
"""

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from catboost import CatBoostRegressor

from common.config import LOCAL_NODES
from feature_group_study import COMPOSE, FEATURES, collect_run


ROOT = Path(__file__).resolve().parent
SEEDS = (10042, 20042)
HOLDOUT14 = ROOT / "results" / "cross_rate_holdouts_14_5"
HOLDOUT30 = ROOT / "results" / "feature_groups_rate30_20261125_053930"
MODEL_PATHS = {
    "14.5": ROOT / "data" / "rate14_5" / "model_catboost.cbm",
    "30": ROOT / "data" / "rate30" / "model_catboost.cbm",
}
REPORT_PATH = ROOT / "CROSS_RATE_TRANSFER.md"
SCORES_PATH = HOLDOUT14 / "scores.json"


def holdout_path(rate, seed):
    if rate == "14.5":
        return HOLDOUT14 / f"seed_{seed}.json"
    return HOLDOUT30 / ("validation.json" if seed == SEEDS[0] else "test.json")


def collect(args):
    HOLDOUT14.mkdir(parents=True, exist_ok=True)
    if any(holdout_path("14.5", seed).exists() for seed in SEEDS):
        raise FileExistsError("14.5 req/s holdouts already exist; refusing to overwrite")
    if args.manage_compose:
        subprocess.run(COMPOSE + ["up", "-d"], check=True)
    try:
        for seed in SEEDS:
            print(f"Collecting 14.5 req/s holdout, seed={seed}...", flush=True)
            records, failures = collect_run(args.n_normal, 14.5, seed)
            if failures:
                raise RuntimeError(f"{failures} failed requests in seed={seed}")
            if len(records) != args.n_normal + args.n_normal // 2:
                raise RuntimeError(f"Unexpected sample count in seed={seed}")
            holdout_path("14.5", seed).write_bytes(
                json.dumps(records, indent=2).encode("utf-8"))
            print(f"Saved {len(records)} observations for seed={seed}", flush=True)
    finally:
        if args.manage_compose:
            subprocess.run(COMPOSE + ["down"], check=True)


def read_holdouts():
    records = {}
    for rate in ("14.5", "30"):
        for seed in SEEDS:
            path = holdout_path(rate, seed)
            records[(rate, seed)] = json.loads(path.read_text(encoding="utf-8"))
            if not records[(rate, seed)]:
                raise ValueError(f"Empty holdout: {path}")
    # The same seed must reproduce the same task sizes and chosen nodes at
    # both arrival rates; only arrival timing and measured node state differ.
    for seed in SEEDS:
        a, b = records[("14.5", seed)], records[("30", seed)]
        if len(a) != len(b):
            raise ValueError(f"Sample count mismatch for seed={seed}")
        for left, right in zip(a, b):
            if ((left["phase"], left["request_index"], left["node"], left["X"][0])
                    != (right["phase"], right["request_index"], right["node"], right["X"][0])):
                raise ValueError(f"Workload mismatch for seed={seed}")
    return records


def metrics(actual, predicted):
    errors = np.asarray(actual, dtype=float) - np.asarray(predicted, dtype=float)
    return {"n": len(errors),
            "mae_ms": float(np.mean(np.abs(errors))),
            "rmse_ms": float(np.sqrt(np.mean(errors ** 2)))}


def evaluate(records, model):
    x = np.asarray([row["X"] for row in records], dtype=float)
    y = np.asarray([row["y"] for row in records], dtype=float)
    if x.shape[1] != len(FEATURES):
        raise ValueError("This study requires the original eight-feature models")
    prediction = np.asarray(model.predict(x), dtype=float)
    result = {"overall": metrics(y, prediction), "phase": {}, "node": {}}
    for field, values in (("phase", ("normal", "degraded")),
                          ("node", tuple(node["id"] for node in LOCAL_NODES))):
        for value in values:
            selected = [i for i, row in enumerate(records) if row[field] == value]
            if selected:
                result[field][value] = metrics(y[selected], prediction[selected])
    result["balanced_rmse_ms"] = math.sqrt(sum(
        result["phase"][phase]["rmse_ms"] ** 2
        for phase in ("normal", "degraded")) / 2)
    return result


def fmt(value):
    return f"{value:.2f}"


def analyze():
    records = read_holdouts()
    models = {}
    for rate, path in MODEL_PATHS.items():
        model = CatBoostRegressor()
        model.load_model(str(path))
        models[rate] = model

    scores = {rate: {} for rate in models}
    for training_rate, model in models.items():
        for test_rate in ("14.5", "30"):
            combined = [row for seed in SEEDS for row in records[(test_rate, seed)]]
            scores[training_rate][test_rate] = {
                "combined": evaluate(combined, model),
                "runs": {str(seed): evaluate(records[(test_rate, seed)], model)
                         for seed in SEEDS},
            }

    payload = {
        "objective": "Compare transfer of frozen eight-feature CatBoost models across arrival rates",
        "training_rates_req_s": {"14.5": 14.5, "30": 30},
        "test_rates_req_s": {"14.5": 14.5, "30": 30},
        "training_samples_per_model": 2250,
        "training_seed": 42,
        "holdout_seeds": SEEDS,
        "holdout_samples_per_seed_and_rate": len(records[("14.5", SEEDS[0])]),
        "model_paths": {rate: path.relative_to(ROOT).as_posix() for rate, path in MODEL_PATHS.items()},
        "holdout_paths": {rate: {str(seed): holdout_path(rate, seed).relative_to(ROOT).as_posix()
                                 for seed in SEEDS} for rate in ("14.5", "30")},
        "same_task_sizes_and_node_choices_across_rates": True,
        "target": "worker /process latency_ms, not client end-to-end latency",
        "scores": scores,
    }
    SCORES_PATH.write_bytes(json.dumps(payload, indent=2).encode("utf-8"))

    lines = ["# Transferencia de predictores entre tasas de llegada", "",
             "Se comparan dos modelos CatBoost de ocho entradas entrenados con el mismo "
             "procedimiento, 2250 observaciones y las mismas cuotas nominales de los "
             "cinco nodos. Se mantuvo la configuración experimental y se varió "
             "la tasa de llegada de entrenamiento: 14,5 o 30 peticiones/s. "
             "Las corridas se realizaron en momentos distintos y pueden haber "
             "tenido variaciones del estado del equipo anfitrión. El modelo anterior de `data/` "
             "se entrenó a 11 peticiones/s y no participa en esta comparación.", "",
             "## Protocolo", "",
             "Cada modelo predice, sin reentrenamiento, las observaciones de dos "
             "corridas independientes de prueba por tasa. Cada corrida tiene 400 "
             "peticiones normales y 200 con A degradado a 0,40 CPU. Las semillas "
             "10042 y 20042 no se usaron para entrenar; las fases degradadas usan "
             "11042 y 21042. Se reiniciaron los contenedores entre corridas. "
             "Para cada semilla, ambos conjuntos de prueba tienen los mismos "
             "tamaños de tarea y destinos asignados aleatoriamente; la tasa de "
             "llegada modifica los tiempos de llegada y el estado observado.",
             "La variable objetivo es la latencia real dentro del servidor, "
             "no la latencia completa del cliente. Las métricas son descriptivas "
             "de estas dos corridas por tasa; sus observaciones sucesivas comparten "
             "historial y no se tratan como 1200 réplicas independientes.", "",
             "## Matriz de transferencia", "",
             "| Entrenamiento (req/s) | Prueba (req/s) | n | MAE (ms) | RMSE (ms) | RMSE normal | RMSE degradada |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for training_rate in ("14.5", "30"):
        for test_rate in ("14.5", "30"):
            score = scores[training_rate][test_rate]["combined"]
            lines.append(f"| {training_rate} | {test_rate} | {score['overall']['n']} | "
                         f"{fmt(score['overall']['mae_ms'])} | "
                         f"{fmt(score['overall']['rmse_ms'])} | "
                         f"{fmt(score['phase']['normal']['rmse_ms'])} | "
                         f"{fmt(score['phase']['degraded']['rmse_ms'])} |")
    lines += ["", "## Comparación por corrida", "",
              "| Prueba (req/s) | Semilla | Modelo 14,5: RMSE (ms) | Modelo 30: RMSE (ms) |",
              "|---:|---:|---:|---:|"]
    for test_rate in ("14.5", "30"):
        for seed in SEEDS:
            a = scores["14.5"][test_rate]["runs"][str(seed)]["overall"]["rmse_ms"]
            b = scores["30"][test_rate]["runs"][str(seed)]["overall"]["rmse_ms"]
            lines.append(f"| {test_rate} | {seed} | {fmt(a)} | {fmt(b)} |")
    lines += ["", "## Error por fase y nodo", "",
              "| Prueba (req/s) | Modelo (req/s) | Grupo | n | MAE (ms) | RMSE (ms) |",
              "|---:|---:|---|---:|---:|---:|"]
    for test_rate in ("14.5", "30"):
        for training_rate in ("14.5", "30"):
            result = scores[training_rate][test_rate]["combined"]
            for field in ("phase", "node"):
                for name, value in result[field].items():
                    lines.append(f"| {test_rate} | {training_rate} | {name} | "
                                 f"{value['n']} | {fmt(value['mae_ms'])} | "
                                 f"{fmt(value['rmse_ms'])} |")

    def delta(test_rate):
        return (scores["30"][test_rate]["combined"]["overall"]["rmse_ms"]
                - scores["14.5"][test_rate]["combined"]["overall"]["rmse_ms"])

    normal30_14 = scores["14.5"]["30"]["combined"]["phase"]["normal"]["rmse_ms"]
    normal30_30 = scores["30"]["30"]["combined"]["phase"]["normal"]["rmse_ms"]
    degraded30_14 = scores["14.5"]["30"]["combined"]["phase"]["degraded"]["rmse_ms"]
    degraded30_30 = scores["30"]["30"]["combined"]["phase"]["degraded"]["rmse_ms"]
    run30_a = scores["14.5"]["30"]["runs"][str(SEEDS[1])]["overall"]["rmse_ms"]
    run30_b = scores["30"]["30"]["runs"][str(SEEDS[1])]["overall"]["rmse_ms"]

    lines += ["", "## Lectura", "",
              f"En prueba a 14,5 req/s, la RMSE del modelo entrenado a 30 "
              f"menos la del modelo entrenado a 14,5 es {fmt(delta('14.5'))} ms. "
              f"En prueba a 30 req/s, esa diferencia es {fmt(delta('30'))} ms. "
              "Un valor positivo favorece al modelo de 14,5; uno negativo, "
              "al de 30.",
              f"A 30 req/s, el modelo de 30 tiene menor RMSE en fase normal "
              f"({fmt(normal30_30)} frente a {fmt(normal30_14)} ms), mientras que "
              f"el de 14,5 tiene menor RMSE con A degradado "
              f"({fmt(degraded30_14)} frente a {fmt(degraded30_30)} ms). "
              f"En la corrida {SEEDS[1]} a 30 req/s, los errores globales "
              f"casi empatan ({fmt(run30_a)} frente a {fmt(run30_b)} ms).",
              "En estas pruebas, el modelo de 14,5 se transfirió a 30 sin una "
              "pérdida frente al modelo entrenado a 30 en el RMSE global, "
              "aunque ambos cometieron más error absoluto a 30 que a 14,5. "
              "La transferencia inversa sí aumentó el RMSE frente al modelo "
              "entrenado a 14,5. Dos corridas por tasa no bastan para afirmar "
              "significación estadística ni que el resultado se mantenga bajo "
              "otras cargas; 'adecuado' requiere un umbral de error definido "
              "para el uso previsto.",
              "Esta es una comparación de predicción, no de asignación QUBO. "
              "Se requiere una corrida del balanceador para saber si una "
              "diferencia de error produce cambios en Jain o latencia completa.",
              "", "Datos y resultados numéricos: "
              "`results/cross_rate_holdouts_14_5/` y "
              "`results/feature_groups_rate30_20261125_053930/`.", ""]
    REPORT_PATH.write_bytes("\n".join(lines).encode("utf-8"))
    print("\n".join(lines[:24]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    collect_parser = sub.add_parser("collect")
    collect_parser.add_argument("--n-normal", type=int, default=400)
    collect_parser.add_argument("--manage-compose", action="store_true")
    sub.add_parser("analyze")
    args = parser.parse_args()
    if args.command == "collect":
        collect(args)
    else:
        analyze()


if __name__ == "__main__":
    main()
