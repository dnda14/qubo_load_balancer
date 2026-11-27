"""Report frozen-QUBO quality and live outcomes for Tabu vs greedy with B_j."""

import argparse
import csv
import itertools
import json
import statistics as st
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from balancers.tabu_search import greedy_assignment, tabu_assignment


NODES = 5
ARMS = ("tabu", "greedy")
STRATEGIES = {"tabu": "qubo_tabu_no_ml_pending",
              "greedy": "qubo_greedy_greedy_no_ml_pending"}


def mean(rows, key):
    return st.mean(float(row[key]) for row in rows)


def jain(rows, capacity):
    work = [sum(float(row["task_size"]) for row in rows
                if row["node"] == node) / quota
            for node, quota in capacity.items()]
    return sum(work) ** 2 / (len(work) * sum(value * value for value in work))


def fmt(values, decimals):
    return f"{st.mean(values):.{decimals}f} ± {st.stdev(values):.{decimals}f}"


def quantile(values, probability):
    ordered = sorted(values)
    at = (len(ordered) - 1) * probability
    lower = int(at)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] * (upper - at) + ordered[upper] * (at - lower)


def summarize_live(rows, capacity, fault_node, fault_after):
    post = [row for row in rows if row["phase"] == "post"]
    pre = [row for row in rows if row["phase"] == "pre"]
    batches = {row["batch_id"]: row for row in rows}
    post_batches = [row for row in batches.values() if row["phase"] == "post"]
    effective_capacity = dict(capacity)
    effective_capacity[fault_node] = fault_after
    decision_stages = ("feature_ms", "model_inference_ms",
                       "qubo_formulation_ms", "solver_ms", "decode_ms")
    return {
        "post_count": len(post),
        "jain_effective_post": jain(post, effective_capacity),
        "jain_nominal_post": jain(post, capacity),
        "jain_nominal_pre": jain(pre, capacity),
        "server_post_ms": mean(post, "server_latency_ms"),
        "e2e_post_ms": mean(post, "latency_ms"),
        "e2e_post_p95_ms": quantile([float(row["latency_ms"]) for row in post], .95),
        "decision_post_batch_ms": st.mean(sum(float(row[stage])
                                               for stage in decision_stages)
                                           for row in post_batches),
        "solver_post_batch_ms": st.mean(float(row["solver_ms"])
                                         for row in post_batches),
        "multi_post_tasks": sum(int(row["batch_size"]) >= 2 for row in post),
        "pre_arrival_post_decision": sum(
            row["phase"] == "pre" and row["decision_phase"] == "post"
            for row in rows),
    }


def frozen_case(record, csv_batch, source, block):
    k = int(record["num_tasks"])
    if len(csv_batch) != k:
        raise ValueError(f"BQM task count differs from CSV: {source}, {block}")
    linear = {int(variable): float(bias) for variable, bias in record["linear"]}
    quadratic = {(min(int(u), int(v)), max(int(u), int(v))): float(bias)
                 for u, v, bias in record["quadratic"]}
    penalty = quadratic[(0, 1)] / 2.0

    def pair(u, v):
        return quadratic.get((min(u, v), max(u, v)), 0.0)

    def energy(assignment):
        selected = [i * NODES + node for i, node in enumerate(assignment)]
        return (sum(linear[variable] + penalty for variable in selected)
                + sum(pair(u, v) for i, u in enumerate(selected)
                      for v in selected[i + 1:]))

    sample = record["sample"]
    recorded = []
    for i in range(k):
        chosen = [j for j in range(NODES)
                  if int(sample.get(str(i * NODES + j), 0)) == 1]
        if len(chosen) != 1:
            raise ValueError("Recorded sample is not one-hot")
        recorded.append(chosen[0])
    dispatched = ["abcde".index(row["node"][-1]) for row in csv_batch]
    if recorded != dispatched:
        raise ValueError("Recorded assignment differs from HTTP dispatch")

    start = time.perf_counter()
    greedy = greedy_assignment(linear, quadratic, k, NODES)
    greedy_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    tabu = tabu_assignment(linear, quadratic, k, NODES)
    tabu_ms = (time.perf_counter() - start) * 1000
    expected_recorded = tabu if source == "tabu" else greedy
    if recorded != expected_recorded:
        raise ValueError("Recorded solver result differs on frozen QUBO")
    greedy_energy = energy(greedy)
    tabu_energy = energy(tabu)
    if tabu_energy > greedy_energy + 1e-7:
        raise ValueError("Tabu returned higher energy than its greedy start")

    # All feasible marginal costs in this no-ML, positive-B formulation are
    # nonnegative; the current best therefore gives a valid exact DFS bound.
    for variable in linear:
        if linear[variable] + penalty < -1e-7:
            raise ValueError("Negative marginal cost invalidates exact pruning")
    if any(bias < -1e-7 for (u, v), bias in quadratic.items()
           if u // NODES != v // NODES):
        raise ValueError("Negative task interaction invalidates exact pruning")
    best = min(greedy_energy, tabu_energy)
    selected = []

    def search(i, current):
        nonlocal best
        if i == k:
            best = min(best, current)
            return
        candidates = []
        for node in range(NODES):
            variable = i * NODES + node
            increment = linear[variable] + penalty + sum(
                pair(variable, previous) for previous in selected)
            candidates.append((increment, variable))
        for increment, variable in sorted(candidates):
            if current + increment >= best - 1e-8:
                continue
            selected.append(variable)
            search(i + 1, current + increment)
            selected.pop()

    search(0, 0.0)
    if best <= 0:
        raise ValueError("Nonpositive optimum is incompatible with relative gaps")
    return {"source": source, "block": block, "k": k,
            "greedy_energy": greedy_energy, "tabu_energy": tabu_energy,
            "optimum": best,
            "greedy_gap_pct": 100 * max(0, greedy_energy - best) / best,
            "tabu_gap_pct": 100 * max(0, tabu_energy - best) / best,
            "greedy_ms": greedy_ms, "tabu_ms": tabu_ms}


def build(manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if any(entry["status"] != "complete" for entry in manifest["runs"]):
        raise ValueError("The live experiment is incomplete")
    if manifest["rate_req_s"] != 30 or manifest["pending_alpha"] != 1.0:
        raise ValueError("Unexpected rate or B_j weight")
    fault_node = manifest["fault_node"]
    fault_after = manifest["fault_after_cpus"]
    if fault_node not in ("node-a", "node-c", "node-e") or not (
            0 < fault_after < manifest["nominal_cpu"][fault_node]):
        raise ValueError("Unexpected degraded node or CPU quota")
    live = defaultdict(dict)
    offline = []
    max_latency_error = 0.0
    for entry in manifest["runs"]:
        folder = manifest_path.parent
        with (folder / entry["csv"]).open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        metadata = json.loads((folder / entry["metadata"]).read_text(encoding="utf-8"))
        quality = json.loads((folder / entry["quality"]).read_text(encoding="utf-8"))
        if len(rows) != manifest["n_requests"]:
            raise ValueError("Incomplete CSV")
        if {row["strategy"] for row in rows} != {STRATEGIES[entry["arm"]]}:
            raise ValueError("Wrong strategy in CSV")
        if metadata["pending_alpha"] != 1.0 or metadata["qubo_interaction"] != "joint":
            raise ValueError("Wrong B_j or interaction metadata")
        if (metadata["concept_drift"]["cpu_after"] != fault_after or
                not metadata["concept_drift"]["container"].endswith(f"-{fault_node}-1")):
            raise ValueError("Drift metadata differs from experiment manifest")
        for row in rows:
            max_latency_error = max(max_latency_error, abs(
                float(row["latency_ms"]) - sum(float(row[key]) for key in (
                    "queue_before_decision_ms", "decision_wall_ms",
                    "dispatch_after_decision_ms", "http_ms"))))
        live[entry["block"]][entry["arm"]] = summarize_live(
            rows, manifest["nominal_cpu"], fault_node, fault_after)
        batches = defaultdict(list)
        for row in rows:
            batches[row["batch_id"]].append(row)
        if len(quality) != len(batches):
            raise ValueError("BQM count differs from microbatch count")
        for record, csv_batch in zip(quality, batches.values()):
            offline.append(frozen_case(record, csv_batch, entry["arm"], entry["block"]))
    if max_latency_error > .1:
        raise ValueError(f"Latency components do not close: {max_latency_error}")
    if any(set(live[block]) != set(ARMS) for block in range(1, manifest["reps"] + 1)):
        raise ValueError("Missing live paired arm")
    for block in range(1, manifest["reps"] + 1):
        first, second = [entry for entry in manifest["runs"] if entry["block"] == block]
        with (manifest_path.parent / first["csv"]).open(newline="", encoding="utf-8") as handle:
            first_rows = list(csv.DictReader(handle))
        with (manifest_path.parent / second["csv"]).open(newline="", encoding="utf-8") as handle:
            second_rows = list(csv.DictReader(handle))
        for a, b in zip(first_rows, second_rows):
            if (a["task_size"], a["batch_size"], a["phase"]) != (
                    b["task_size"], b["batch_size"], b["phase"]):
                raise ValueError(f"Workload or microbatch mismatch in block {block}")

    lines = ["# Tabú conjunto frente a voraz secuencial con carga pendiente", "",
             "Cinco bloques de 400 tareas a **30 peticiones/s**, microlotes de 50 ms "
             f"y degradación de {fault_node} de "
             f"{manifest['nominal_cpu'][fault_node]:.2f} a {fault_after:.2f} vCPU "
             "al 45 % de la duración "
             "nominal. Ambos brazos usan capacidad nominal, `L_j=0`, `α=1` y la "
             "misma función QUBO con `B_j`. El voraz procesa las tareas en orden "
             "de llegada dentro del mismo microlote y después despacha el lote; "
             "Tabú empieza en esa misma solución voraz y busca mejoras.", "",
             "## A. Calidad sobre QUBO congelados", "",
             "Cada QUBO registrado durante cualquiera de las dos políticas se "
             "resolvió fuera de línea con ambos algoritmos y se comparó con el "
             "óptimo factible mediante búsqueda exacta con poda. Este cálculo queda fuera de la "
             "latencia en vivo. Las cifras de esta tabla corresponden a microlotes "
             "de **dos o más tareas**; los de una tarea no permiten optimización "
             "conjunta.", "",
             "| Origen del QUBO | Microlotes | Tabú mejora al voraz | "
             "Óptimos Tabú/voraz | Brecha media Tabú/voraz | "
             "Solver fuera de línea Tabú/voraz (ms) |",
             "|---|---:|---:|---:|---:|---:|"]
    offline_summary = {}
    for source in ARMS:
        cases = [case for case in offline if case["source"] == source and case["k"] >= 2]
        offline_summary[source] = {
            "multi_batches": len(cases),
            "tabu_better": sum(case["tabu_energy"] < case["greedy_energy"] - 1e-7
                               for case in cases),
            "tabu_exact": sum(case["tabu_gap_pct"] < 1e-7 for case in cases),
            "greedy_exact": sum(case["greedy_gap_pct"] < 1e-7 for case in cases),
            "tabu_gap_pct": st.mean(case["tabu_gap_pct"] for case in cases),
            "greedy_gap_pct": st.mean(case["greedy_gap_pct"] for case in cases),
            "tabu_ms": st.mean(case["tabu_ms"] for case in cases),
            "greedy_ms": st.mean(case["greedy_ms"] for case in cases),
        }
        value = offline_summary[source]
        lines.append(f"| {source} | {value['multi_batches']} | "
                     f"{value['tabu_better']}/{value['multi_batches']} | "
                     f"{value['tabu_exact']}/{value['multi_batches']} / "
                     f"{value['greedy_exact']}/{value['multi_batches']} | "
                     f"{value['tabu_gap_pct']:.4f}% / {value['greedy_gap_pct']:.4f}% | "
                     f"{value['tabu_ms']:.3f} / {value['greedy_ms']:.3f} |")
    lines += ["", "Los QUBO de cada origen reflejan el estado generado por esa "
              "política. Dentro de cada fila, Tabú y voraz reciben exactamente "
              "los mismos coeficientes; comparar las filas entre sí mezcla "
              "estados distintos del sistema. El tiempo fuera de línea es "
              "solo del solucionador y puede variar con el equipo.", "",
              "## B. Rendimiento en el balanceador", "",
              "Jain se calcula por corrida sobre las peticiones posteriores "
              "dividiendo trabajo asignado por capacidad efectiva, y después "
              "se resume entre los cinco bloques. Δ es Tabú menos voraz. "
              "La latencia completa incluye cola, decisión y HTTP. El costo "
              "de decisión de la tabla suma las fases medidas con "
              "`perf_counter`; `decision_wall_ms` usa un reloj de menor "
              "resolución y puede redondear decisiones breves a cero.", "",
              "| Brazo | Jain efectivo post | Jain nominal post | "
              "Servidor post (ms) | Completa post (ms) | P95 completa post (ms) | "
              "Decisión por microlote post (ms) | Solver post (ms) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        values = [live[block][arm] for block in range(1, manifest["reps"] + 1)]
        lines.append(f"| {arm} | {fmt([v['jain_effective_post'] for v in values], 4)} | "
                     f"{fmt([v['jain_nominal_post'] for v in values], 4)} | "
                     f"{fmt([v['server_post_ms'] for v in values], 2)} | "
                     f"{fmt([v['e2e_post_ms'] for v in values], 2)} | "
                     f"{fmt([v['e2e_post_p95_ms'] for v in values], 2)} | "
                     f"{fmt([v['decision_post_batch_ms'] for v in values], 3)} | "
                     f"{fmt([v['solver_post_batch_ms'] for v in values], 3)} |")
    jain_diff = [live[block]["tabu"]["jain_effective_post"] -
                 live[block]["greedy"]["jain_effective_post"]
                 for block in range(1, manifest["reps"] + 1)]
    server_diff = [live[block]["tabu"]["server_post_ms"] -
                   live[block]["greedy"]["server_post_ms"]
                   for block in range(1, manifest["reps"] + 1)]
    e2e_diff = [live[block]["tabu"]["e2e_post_ms"] -
                live[block]["greedy"]["e2e_post_ms"]
                for block in range(1, manifest["reps"] + 1)]
    lines += ["", f"Diferencia pareada Tabú−voraz: Jain efectivo "
              f"**{fmt(jain_diff, 4)}** ({sum(x > 0 for x in jain_diff)}/"
              f"{len(jain_diff)} bloques a favor de Tabú); servidor "
              f"**{fmt(server_diff, 2)} ms**; latencia completa "
              f"**{fmt(e2e_diff, 2)} ms**.", "",
              "| Bloque | Jain Tabú | Jain voraz | Δ Jain | "
              "Servidor Tabú/voraz (ms) | Completa Tabú/voraz (ms) |",
              "|---:|---:|---:|---:|---:|---:|"]
    for block in range(1, manifest["reps"] + 1):
        tabu = live[block]["tabu"]
        greedy = live[block]["greedy"]
        lines.append(f"| {block} | {tabu['jain_effective_post']:.4f} | "
                     f"{greedy['jain_effective_post']:.4f} | "
                     f"{tabu['jain_effective_post'] - greedy['jain_effective_post']:+.4f} | "
                     f"{tabu['server_post_ms']:.2f}/{greedy['server_post_ms']:.2f} | "
                     f"{tabu['e2e_post_ms']:.2f}/{greedy['e2e_post_ms']:.2f} |")
    lines += ["", "## Lectura", "",
              "El análisis fuera de línea aísla la calidad matemática sobre "
              "coeficientes fijos. La ejecución real mide el efecto operativo "
              "completo: `B_j` evoluciona "
              "de manera distinta porque cada política envía tareas diferentes. "
              "Una brecha menor del QUBO no implica por sí sola más Jain o "
              "menor latencia. Con cinco bloques y un único nodo degradado, "
              "el resultado es descriptivo y no demuestra ventaja general.", "",
              f"Se verificaron {len(offline)} QUBO y 400 respuestas por brazo y "
              f"bloque. Error máximo de reconstrucción E2E: "
              f"{max_latency_error:.6f} ms.", ""]
    return "\n".join(lines), {
        "source_manifest": str(manifest_path), "live": live,
        "offline_summary": offline_summary, "offline_details": offline,
        "max_latency_reconstruction_error_ms": max_latency_error,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    report, data = build(args.manifest)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
        print(args.out)
    else:
        print(report)
    if args.json_out:
        args.json_out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(args.json_out)


if __name__ == "__main__":
    main()
