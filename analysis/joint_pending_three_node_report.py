"""Consolidate the paired Tabu-vs-greedy B_j experiments for A, C and E."""

import argparse
import json
import statistics as st
from pathlib import Path


NODES = ("node-a", "node-c", "node-e")
FOLDERS = {"node-a": "joint_pending_comparison_node_a",
           "node-c": "joint_pending_comparison",
           "node-e": "joint_pending_comparison_node_e"}
REPORTS = {"node-a": "JOINT_PENDING_NODE_A_RESULTS.json",
           "node-c": "JOINT_PENDING_COMPARISON_RESULTS.json",
           "node-e": "JOINT_PENDING_NODE_E_RESULTS.json"}


def fmt(values, decimals=4):
    return f"{st.mean(values):.{decimals}f} ± {st.stdev(values):.{decimals}f}"


def build(root):
    source = {}
    for node in NODES:
        manifest_path = root / "results" / FOLDERS[node] / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        report = json.loads((root / REPORTS[node]).read_text(encoding="utf-8"))
        if (manifest["fault_node"] != node or manifest["rate_req_s"] != 30 or
                manifest["reps"] != 5 or manifest["n_requests"] != 400 or
                manifest["batch_window_ms"] != 50 or manifest["pending_alpha"] != 1 or
                manifest["ml_base"] != 0):
            raise ValueError(f"Protocol mismatch for {node}")
        if any(entry["status"] != "complete" for entry in manifest["runs"]):
            raise ValueError(f"Incomplete experiment for {node}")
        if len(report["offline_details"]) == 0 or len(report["live"]) != 5:
            raise ValueError(f"Incomplete quality or live summary for {node}")
        source[node] = (manifest, report)

    lines = ["# Optimización conjunta frente a asignación voraz con carga pendiente", "",
             "Se compararon Tabú y su construcción voraz inicial con el mismo QUBO "
             "en tres degradaciones separadas: A, C y E. Cada escenario tuvo cinco "
             "parejas de 400 tareas a 30 peticiones/s, microlotes de 50 ms, "
             "`L_j=0`, `α=1` y degradación del 60 % programada al 45 % "
             "de la duración nominal. Las parejas compartieron semillas 42–46 "
             "y alternaron el orden de los brazos.", "",
             "## Resultado operativo por escenario", "",
             "Jain efectivo se calcula por corrida sobre las peticiones posteriores "
             "a la llegada programada. Cada Δ es Tabú menos voraz, emparejado por "
             "semilla. Las cifras con ± son media y desviación estándar de cinco "
             "corridas, no de peticiones ni de microlotes.", "",
             "| Nodo degradado | Jain Tabú | Jain voraz | Δ Jain pareado | "
             "Bloques favorables | Rango Δ Jain | Δ E2E (ms) | "
             "Decisión Tabú/voraz (ms) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    outcomes = {}
    for node in NODES:
        manifest, report = source[node]
        live = report["live"]
        tabu = [live[str(block)]["tabu"] for block in range(1, 6)]
        greedy = [live[str(block)]["greedy"] for block in range(1, 6)]
        jdiff = [a["jain_effective_post"] - b["jain_effective_post"]
                 for a, b in zip(tabu, greedy)]
        e2e_diff = [a["e2e_post_ms"] - b["e2e_post_ms"]
                    for a, b in zip(tabu, greedy)]
        offline = report["offline_summary"]
        multiple = sum(offline[arm]["multi_batches"] for arm in ("tabu", "greedy"))
        tabu_exact = sum(offline[arm]["tabu_exact"] for arm in ("tabu", "greedy"))
        greedy_exact = sum(offline[arm]["greedy_exact"] for arm in ("tabu", "greedy"))
        tabu_better = sum(offline[arm]["tabu_better"] for arm in ("tabu", "greedy"))
        outcomes[node] = {"jain_paired_differences": jdiff,
                          "e2e_paired_differences_ms": e2e_diff,
                          "tabu_exact": tabu_exact, "greedy_exact": greedy_exact,
                          "tabu_better": tabu_better, "multi_batches": multiple}
        lines.append(f"| {node}: {manifest['nominal_cpu'][node]:.2f}→"
                     f"{manifest['fault_after_cpus']:.2f} | "
                     f"{fmt([v['jain_effective_post'] for v in tabu])} | "
                     f"{fmt([v['jain_effective_post'] for v in greedy])} | "
                     f"{fmt(jdiff)} | {sum(d > 0 for d in jdiff)}/5 | "
                     f"{min(jdiff):+.4f} a {max(jdiff):+.4f} | "
                     f"{fmt(e2e_diff, 2)} | "
                     f"{fmt([v['decision_post_batch_ms'] for v in tabu], 3)} / "
                     f"{fmt([v['decision_post_batch_ms'] for v in greedy], 3)} |")
    lines += ["", "## Calidad sobre las mismas instancias congeladas", "",
              "En cada QUBO guardado durante cualquiera de las dos políticas se "
              "ejecutaron ambos algoritmos y se obtuvo el óptimo factible por "
              "búsqueda exacta. La tabla considera solo microlotes de dos o más "
              "tareas. Este análisis aísla la búsqueda sobre coeficientes fijos; "
              "el rendimiento real incluye la evolución diferente de `B_j`.", "",
              "| Nodo | QUBO múltiples evaluados | Tabú mejora la energía | "
              "Óptimos Tabú | Óptimos voraz |",
              "|---|---:|---:|---:|---:|"]
    for node in NODES:
        value = outcomes[node]
        lines.append(f"| {node} | {value['multi_batches']} | "
                     f"{value['tabu_better']}/{value['multi_batches']} | "
                     f"{value['tabu_exact']}/{value['multi_batches']} | "
                     f"{value['greedy_exact']}/{value['multi_batches']} |")
    lines += ["", "## Diferencias por pareja", "",
              "| Nodo | Semilla | Δ Jain efectivo | Δ E2E (ms) |",
              "|---|---:|---:|---:|"]
    for node in NODES:
        value = outcomes[node]
        for block in range(5):
            lines.append(f"| {node} | {42 + block} | "
                         f"{value['jain_paired_differences'][block]:+.4f} | "
                         f"{value['e2e_paired_differences_ms'][block]:+.2f} |")
    lines += ["", "## Ablación previa de ML y carga pendiente", "",
              "En una campaña 2×2 separada, con C degradado y la misma tasa de "
              "30 peticiones/s, se hicieron cinco corridas por variante usando "
              "Tabú. Las medias posteriores fueron:", "",
              "| Variante | Jain efectivo | E2E (ms) |",
              "|---|---:|---:|",
              "| ML, sin `B_j` | 0.6263 | 165.1 |",
              "| Sin ML, sin `B_j` | 0.6687 | 189.9 |",
              "| ML + `B_j` | 0.7672 | 115.1 |",
              "| Sin ML + `B_j` | 0.8604 | 102.9 |", "",
              "Agregar `B_j` elevó Jain en las cinco semillas, tanto con ML "
              "como sin ML. Con `B_j`, la variante sin ML también superó a la "
              "variante con ML en las cinco semillas. Este resultado cuestiona "
              "la utilidad o escala de `L_j` en esta configuración; no evalúa "
              "otros predictores ni otras formulaciones. Los valores proceden "
              "de otra campaña y no se combinan numéricamente con la tabla "
              "Tabú-voraz. Detalles en [QUBO_PENDING_NODE_C_RATE30.md]"
              "(QUBO_PENDING_NODE_C_RATE30.md)."]
    lines += ["", "## Alcance", "",
              "Las cinco corridas emparejadas de cada nodo son las unidades de "
              "repetición. Los QUBO de una misma corrida comparten estado y carga; "
              "no son repeticiones independientes del sistema. Se reutilizaron "
              "las mismas semillas en los tres escenarios, ejecutados en "
              "sesiones distintas, por lo que no se calcula una prueba "
              "confirmatoria conjunta de 15 observaciones independientes. "
              "El resultado evalúa la búsqueda conjunta con Tabú para esta "
              "función objetivo; no demuestra que QUBO sea superior a toda "
              "formulación clásica.", "",
              "La ablación histórica de `L_j` a 14,5 peticiones/s y con SA "
              "está en [HISTORICAL_ML_ABLATION_RESULTS.md]"
              "(HISTORICAL_ML_ABLATION_RESULTS.md); sus cifras no se "
              "promedian con las de esta comparación.", ""]
    return "\n".join(lines), outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report, _ = build(args.root)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
        print(args.out)
    else:
        print(report)


if __name__ == "__main__":
    main()
