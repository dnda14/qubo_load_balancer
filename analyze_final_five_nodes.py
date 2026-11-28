"""Analyze the completed five-node, six-policy campaign without pooling tasks as reps."""

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "final_baselines_five_nodes"
NODES = ("node-a", "node-b", "node-c", "node-d", "node-e")
ARMS = ("tabu", "greedy", "rr", "wrr", "argmin", "lwl")
SEEDS = (42, 43, 44, 45, 46)
CAP = {"node-a": 1.0, "node-b": .8, "node-c": .65,
       "node-d": .5, "node-e": .4}
METRICS = ("jain_effective", "e2e_mean_ms", "server_mean_ms",
           "decision_mean_ms")


def rows_for(node, seed, arm):
    path = OUT / f"{node}_seed_{seed}_{arm}.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def fmt(values, digits):
    values = [value for value in values if value is not None]
    if not values:
        return "n/d"
    mean, sd = mean_sd(values)
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def jain(rows, cap):
    work = {node: 0.0 for node in NODES}
    for row in rows:
        work[row["node"]] += float(row["task_size"])
    normalized = [work[node] / cap[node] for node in NODES]
    total = sum(normalized)
    return total * total / (len(NODES) * sum(x*x for x in normalized))


def by_dispatch(rows, node, phase):
    selected = [row for row in rows if row["dispatch_phase"] == phase]
    if not selected:
        return None
    cap = CAP.copy()
    if phase == "post":
        cap[node] *= .4
    completed = [row for row in selected
                 if row["ok"].lower() in ("true", "1")]
    return {
        "n": len(selected),
        "n_failed": len(selected) - len(completed),
        "jain_effective": jain(selected, cap),
        "e2e_mean_ms": statistics.mean(float(row["latency_ms"])
                                      for row in selected),
        "server_mean_ms": statistics.mean(
            float(row["server_latency_ms"]) for row in completed
        ) if completed else None,
    }


def main():
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    incomplete = [run["label"] for run in manifest["runs"]
                  if run["status"] != "complete"]
    if incomplete:
        raise SystemExit(f"{len(incomplete)} runs incomplete; first: {incomplete[0]}")
    records = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    index = {(row["fault_node"], row["seed"], row["arm"], row["phase"]): row
             for row in records}
    assert len(index) == 150*2
    raw = {}
    drift_lag = []
    transition_counts = defaultdict(int)
    for node in NODES:
        for seed in SEEDS:
            reference = None
            for arm in ARMS:
                rows = rows_for(node, seed, arm)
                assert len(rows) == 400
                pattern = [(row["task_size"], row["phase"], row["batch_id"],
                            row["batch_size"]) for row in rows]
                if reference is None:
                    reference = pattern
                else:
                    assert pattern == reference, (node, seed, arm)
                assert {row["phase"] for row in rows} == {"pre", "post"}
                assert len({row["fault_applied_rel_s"] for row in rows}) == 1
                raw[node, seed, arm] = rows
                drift_lag.append(float(rows[0]["fault_applied_rel_s"]) - 6.0)
                transition_counts["arrival_pre_decided_after_start"] += sum(
                    row["phase"] == "pre" and row["decision_phase"] != "pre"
                    for row in rows)
                transition_counts["dispatch_transition"] += sum(
                    row["dispatch_phase"] == "transition" for row in rows)
    lines = [
        "# Comparación final: Tabú, voraz, RR, WRR, ML-Argmin y Least Work Left",
        "",
        "Cinco escenarios separados, degradando A, B, C, D o E al 40 % de su "
        "cuota nominal. En cada escenario se ejecutaron cinco semillas "
        "(42–46), 400 tareas por política y semilla, a 30 peticiones/s. "
        "Todas las políticas usaron ventanas de 50 ms y despacho HTTP concurrente.",
        "Las seis políticas de una misma semilla recibieron tamaños, "
        "fases y agrupaciones idénticos (verificación exacta de 25 bloques).",
        "RR y WRR usaron sus reglas habituales; ML-Argmin utilizó CatBoost "
        "entrenado a 30 peticiones/s; Least Work Left eligió el menor "
        "trabajo pendiente normalizado por capacidad nominal. Tabú y voraz "
        "usaron B_j, L_j=0 y la misma función QUBO.",
        "",
        "## Métricas por fase de llegada programada",
        "",
        "La fase pre/post se define por llegada programada respecto de los "
        "6,0 s nominales. Jain se calcula *por corrida*, con capacidades "
        "nominales antes y efectivas después de la degradación. "
        "El tiempo de decisión se promedia por microlote único. "
        "Jain contabiliza los destinos asignados, incluso cuando la solicitud "
        "HTTP falla; E2E incluye el tiempo hasta el fallo y la latencia de "
        "servidor solo incluye respuestas correctas.",
        "",
        "| Nodo | Fase | Política | Fallos/corrida | Jain asignado | "
        "E2E incl. fallos (ms) | Servidor, éxitos (ms) | "
        "Decisión (ms/lote) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for node in NODES:
        for phase in ("pre", "post"):
            for arm in ARMS:
                group = [index[node, seed, arm, phase] for seed in SEEDS]
                lines.append(
                    f"| {node} | {phase} | {arm} | "
                    f"{fmt([r['n_failed'] for r in group], 1)} | "
                    f"{fmt([r['jain_effective'] for r in group], 4)} | "
                    f"{fmt([r['e2e_mean_ms'] for r in group], 2)} | "
                    f"{fmt([r['server_mean_ms'] for r in group], 2)} | "
                    f"{fmt([r['decision_mean_ms'] for r in group], 3)} |"
                )
    lines += [
        "",
        "## Diferencias pareadas posteriores",
        "",
        "Δ = Tabú menos referencia dentro de la misma semilla y nodo. "
        "Jain asignado positivo favorece a Tabú; E2E negativo favorece a Tabú. "
        "El conteo favorable de Jain se refiere a cinco parejas, no a "
        "microlotes individuales.",
        "",
        "| Nodo | Referencia | Δ Jain efectivo | Favorables | "
        "Rango Δ Jain | Δ E2E (ms) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    pairs = []
    for node in NODES:
        for arm in ARMS[1:]:
            delta_j = [index[node, seed, "tabu", "post"]["jain_effective"] -
                       index[node, seed, arm, "post"]["jain_effective"]
                       for seed in SEEDS]
            delta_e = [index[node, seed, "tabu", "post"]["e2e_mean_ms"] -
                       index[node, seed, arm, "post"]["e2e_mean_ms"]
                       for seed in SEEDS]
            pairs.append({"node": node, "reference": arm,
                          "delta_jain": delta_j, "delta_e2e_ms": delta_e})
            lines.append(
                f"| {node} | {arm} | {fmt(delta_j, 4)} | "
                f"{sum(value > 0 for value in delta_j)}/5 | "
                f"{min(delta_j):+.4f} a {max(delta_j):+.4f} | "
                f"{fmt(delta_e, 2)} |"
            )
    lines += [
        "",
        "## Sensibilidad a la fase de despacho real",
        "",
        "Se clasifican las tareas por el despacho anterior o posterior a la "
        "aplicación física del cambio de CPU. Las tareas despachadas durante "
        "la actualización de Docker quedan fuera de esta sensibilidad. "
        "Una tarea despachada antes aún puede terminar después.",
        "",
        "| Nodo | Fase de despacho | Política | Peticiones/corrida | "
        "Fallos/corrida | Jain asignado | E2E incl. fallos (ms) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for node in NODES:
        for phase in ("pre", "post"):
            for arm in ARMS:
                values = [by_dispatch(raw[node, seed, arm], node, phase)
                          for seed in SEEDS]
                assert all(value is not None for value in values)
                lines.append(
                    f"| {node} | {phase} | {arm} | "
                    f"{fmt([v['n'] for v in values], 1)} | "
                    f"{fmt([v['n_failed'] for v in values], 1)} | "
                    f"{fmt([v['jain_effective'] for v in values], 4)} | "
                    f"{fmt([v['e2e_mean_ms'] for v in values], 2)} |"
                )
    lines += [
        "",
        "## Control de la ejecución",
        "",
        "Se completaron 150/150 corridas de 400 solicitudes cada una. "
        "Cada arm reinició los contenedores y restauró la cuota nominal al "
        "terminar. Ningún dato anterior se sobrescribió.",
        f"Fallos HTTP registrados: "
        f"{sum(row['ok'].lower() not in ('true','1') for rows in raw.values() for row in rows)} "
        "sobre 60 000 solicitudes.",
        f"El retraso medio entre los 6,0 s programados y la confirmación "
        f"de Docker fue {statistics.mean(drift_lag)*1000:.1f} ms "
        f"(rango {min(drift_lag)*1000:.1f}–{max(drift_lag)*1000:.1f} ms).",
        f"Hubo {transition_counts['arrival_pre_decided_after_start']} "
        "peticiones etiquetadas pre cuya decisión no terminó antes del "
        "inicio físico del cambio, sobre 60 000 peticiones en total.",
        f"Hubo {transition_counts['dispatch_transition']} despachos durante "
        "el intervalo de actualización de Docker.",
        "Las unidades de repetición son las cinco corridas por escenario. "
        "Las peticiones y microlotes de una corrida comparten estado; "
        "estos resultados no deben presentarse como 60 000 repeticiones "
        "independientes. Las 25 comparaciones por política frente a Tabú "
        "son exploratorias y requieren interpretar la incertidumbre "
        "y las comparaciones múltiples.",
    ]
    (OUT / "ANALYSIS.md").write_text("\n".join(lines) + "\n",
                                     encoding="utf-8")
    (OUT / "PAIRED_DIFFERENCES.json").write_text(
        json.dumps(pairs, indent=2) + "\n", encoding="utf-8")
    print("ANALYSIS.md and PAIRED_DIFFERENCES.json written")


if __name__ == "__main__":
    main()
