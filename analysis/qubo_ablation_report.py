"""Summarize paired joint-versus-independent QUBO assignment runs."""

import argparse
import csv
import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

CAPACITY = {"node-a": 1.0, "node-b": 0.8, "node-c": 0.65,
            "node-d": 0.5, "node-e": 0.4}
AFTER = {"node-a": 0.4, "node-d": 0.2, "node-e": 0.16}
ARMS = ("joint", "independent")


def percentile(values, p):
    x = sorted(values)
    position = (len(x) - 1) * p / 100
    lo, hi = math.floor(position), math.ceil(position)
    return x[lo] + (x[hi] - x[lo]) * (position - lo)


def jain(rows, capacities):
    work = {node: sum(float(row["task_size"]) for row in rows
                      if row["node"] == node) for node in capacities}
    loads = [work[node] / cap for node, cap in capacities.items()]
    return sum(loads) ** 2 / (len(loads) * sum(value ** 2 for value in loads))


def mean_field(rows, key):
    return st.mean(float(row[key]) for row in rows)


def metrics(rows, node):
    post = [row for row in rows if row["phase"] == "post"]
    pre = [row for row in rows if row["phase"] == "pre"]
    multi = [row for row in post if int(row["batch_size"]) > 1]
    effective = {**CAPACITY, node: AFTER[node]}
    assert len(rows) == 400 and len(post) > 0 and len(pre) > 0
    batches = defaultdict(list)
    for row in post:
        batches[row["batch_id"]].append(row["node"])
    same_node_pairs = sum(
        sum(math.comb(count, 2) for count in Counter(destinations).values())
        for destinations in batches.values())
    all_pairs = sum(math.comb(len(destinations), 2)
                    for destinations in batches.values())
    assert all_pairs > 0
    return {
        "jain_effective_post": jain(post, effective),
        "jain_nominal_post": jain(post, CAPACITY),
        "jain_effective_post_multi": jain(multi, effective),
        "jain_nominal_pre": jain(pre, CAPACITY),
        "multi_tasks_post": len(multi),
        "same_node_pair_pct_post": 100 * same_node_pairs / all_pairs,
        "target_request_pct_post": 100 * sum(r["node"] == node for r in post) / len(post),
        "server_mean_post_ms": mean_field(post, "server_latency_ms"),
        "server_p99_post_ms": percentile(
            [float(r["server_latency_ms"]) for r in post], 99),
        "e2e_mean_post_ms": mean_field(post, "latency_ms"),
        "e2e_p99_post_ms": percentile(
            [float(r["latency_ms"]) for r in post], 99),
        "queue_mean_post_ms": mean_field(post, "queue_before_decision_ms"),
        "decision_mean_post_ms": mean_field(post, "decision_wall_ms"),
        "solver_mean_post_ms": mean_field(post, "solver_ms"),
        "pre_arrival_post_decision": sum(
            r["phase"] == "pre" and r["decision_phase"] == "post" for r in rows),
    }


def summarize(values):
    return {"mean": st.mean(values),
            "sd": st.stdev(values) if len(values) > 1 else None,
            "min": min(values), "max": max(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if any(entry["status"] != "complete" for entry in manifest["runs"]):
        parser.error("The paired experiment is incomplete")

    runs = {}
    fingerprints = {}
    for entry in manifest["runs"]:
        node, block, arm = entry["node"], entry["block"], entry["arm"]
        path = folder / entry["csv"]
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        meta = json.loads((folder / entry["metadata"]).read_text(encoding="utf-8"))
        assert meta["qubo_interaction"] == arm
        assert meta["arrival_seeds"] == [entry["arrival_seed"]]
        assert meta["solver_seeds"] == [entry["solver_seed"]]
        assert meta["concept_drift"]["cpu_after"] == AFTER[node]
        assert len(rows) == 400
        assert {r["strategy"] for r in rows} == {"ml_qubo_batch_catboost"}
        assert {int(r["task_seed"]) for r in rows} == {entry["task_seed"]}
        assert {int(r["arrival_seed"]) for r in rows} == {entry["arrival_seed"]}
        assert {int(r["solver_seed"]) for r in rows} == {entry["solver_seed"]}
        runs[(node, block, arm)] = metrics(rows, node)
        fingerprints[(node, block, arm)] = Counter(
            (r["task_size"], r["phase"], r["batch_size"]) for r in rows)

    for node in AFTER:
        for block in range(1, manifest["reps_per_node"] + 1):
            assert fingerprints[(node, block, "joint")] == fingerprints[
                (node, block, "independent")], (node, block, "workloads differ")

    report = {"design": manifest["design"], "nodes": {}}
    fields = ["jain_effective_post", "jain_nominal_post",
              "jain_effective_post_multi", "server_mean_post_ms",
              "server_p99_post_ms", "e2e_mean_post_ms",
              "e2e_p99_post_ms", "queue_mean_post_ms",
              "decision_mean_post_ms", "solver_mean_post_ms",
              "target_request_pct_post", "multi_tasks_post",
              "same_node_pair_pct_post",
              "pre_arrival_post_decision"]
    lines = [
        "# Ablación de la interacción entre tareas del QUBO",
        "",
        "Diseño: tres nodos degradados, cinco bloques emparejados por nodo,",
        "400 peticiones por variante y bloque, 14.5 peticiones/s, cambio al 45 %",
        "del tiempo nominal. Ambas variantes usan CatBoost, la misma ventana",
        "de 50 ms, el mismo recocido y sus semillas. Solo cambia el término",
        "cuadrático entre tareas distintas asignadas al mismo nodo.",
        "",
        "Se usa la fase según la llegada programada. Jain se calcula por corrida",
        "y después se promedia. Los percentiles se calculan por corrida.",
        "Las diferencias son conjunta menos sin interacción y se describen",
        "sin inferencia confirmatoria.",
        "",
        "| Nodo | Jain efectivo conjunto | Jain efectivo sin interacción | Diferencia pareada | Bloques favorables | Servidor conjunto / control (ms) | Extremo a extremo conjunto / control (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for node in AFTER:
        blocks = range(1, manifest["reps_per_node"] + 1)
        data = {arm: [runs[(node, block, arm)] for block in blocks] for arm in ARMS}
        assert len(data["joint"]) == len(data["independent"])
        node_result = {"arms": {}, "paired_differences": {}, "blocks": {}}
        for arm in ARMS:
            node_result["arms"][arm] = {
                key: summarize([run[key] for run in data[arm]]) for key in fields}
        for key in fields:
            delta = [a[key] - b[key] for a, b in
                     zip(data["joint"], data["independent"])]
            node_result["paired_differences"][key] = summarize(delta)
        wins = sum(a["jain_effective_post"] > b["jain_effective_post"]
                   for a, b in zip(data["joint"], data["independent"]))
        node_result["jain_effective_post_wins"] = wins
        for block in blocks:
            node_result["blocks"][str(block)] = {
                arm: runs[(node, block, arm)] for arm in ARMS}
        report["nodes"][node] = node_result

        j = node_result["arms"]["joint"]
        i = node_result["arms"]["independent"]
        d = node_result["paired_differences"]["jain_effective_post"]
        delta_sd = f"{d['sd']:.4f}" if d["sd"] is not None else "NA"
        lines.append(
            f"| {node} | {j['jain_effective_post']['mean']:.4f} | "
            f"{i['jain_effective_post']['mean']:.4f} | "
            f"{d['mean']:+.4f} ± {delta_sd} | {wins}/{len(data['joint'])} | "
            f"{j['server_mean_post_ms']['mean']:.2f} / "
            f"{i['server_mean_post_ms']['mean']:.2f} | "
            f"{j['e2e_mean_post_ms']['mean']/1000:.2f} / "
            f"{i['e2e_mean_post_ms']['mean']/1000:.2f} |")

    for node, result in report["nodes"].items():
        lines += ["", f"## {node}", "",
                  "| Bloque | Jain conjunto | Jain sin interacción | Diferencia |",
                  "|---:|---:|---:|---:|"]
        for block, pair in result["blocks"].items():
            j = pair["joint"]["jain_effective_post"]
            i = pair["independent"]["jain_effective_post"]
            lines.append(f"| {block} | {j:.4f} | {i:.4f} | {j-i:+.4f} |")
        lines += [
            "",
            f"Jain efectivo entre tareas de sub-lotes múltiples: "
            f"{result['arms']['joint']['jain_effective_post_multi']['mean']:.4f} "
            f"frente a "
            f"{result['arms']['independent']['jain_effective_post_multi']['mean']:.4f}.",
            f"Pares del mismo sub-lote enviados al mismo nodo: "
            f"{result['arms']['joint']['same_node_pair_pct_post']['mean']:.1f} % "
            f"frente a "
            f"{result['arms']['independent']['same_node_pair_pct_post']['mean']:.1f} %.",
            "",
        ]
    lines += [
        "## Límites",
        "",
        "Cinco bloques por nodo y una sola tasa/instante de degradación.",
        "El recocido simulado introduce variación; la semilla se fijó para",
        "cada pareja, pero la dinámica del clúster puede diferir después",
        "de la primera asignación. Esta ablación atribuye diferencias al",
        "término de interacción dentro de esta implementación, no a toda",
        "formulación QUBO ni al recocido cuántico.",
    ]
    with (folder / "report.json").open(
            "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(report, indent=2))
    with (folder / "report.md").open(
            "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines[:25]))


if __name__ == "__main__":
    main()
