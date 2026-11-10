import os
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    # Seleccionar la corrida dinámica más reciente desde cualquier directorio.
    project_root = Path(__file__).resolve().parent.parent
    results_dir = project_root / "results"
    runs = sorted(results_dir.glob("dynamic_experiment_*.csv"))
    input_csv = str(runs[-1] if runs else results_dir / "dynamic_experiment.csv")
    out_dir = str(results_dir / "thesis_figures")

    if not os.path.exists(input_csv):
        print(f"Error: No se encontró {input_csv}. Por favor corre el experimento dinámico primero.")
        return

    os.makedirs(out_dir, exist_ok=True)

    # Cargar datos
    print("Cargando datos...")
    df = pd.read_csv(input_csv)

    # Estilo académico para gráficas
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

    # 1. Gráfica de Serie de Tiempo (Ventana Móvil)
    print("Generando dynamic_timeseries.png...")
    plt.figure(figsize=(10, 5))

    # Ordenar y calcular media móvil por estrategia
    df_sorted = df.sort_values("rel_time")

    strategies = df["strategy"].unique()
    for strat in strategies:
        strat_df = df_sorted[df_sorted["strategy"] == strat].copy()
        # Rolling average de 20 peticiones para suavizar la línea
        strat_df["rolling_latency"] = strat_df["latency_ms"].rolling(window=40, min_periods=1).mean()
        sns.lineplot(data=strat_df, x="rel_time", y="rolling_latency", label=strat, errorbar=None, linewidth=2)

    # Buscar el punto de quiebre aproximado (donde empieza 'post')
    post_start = df[df["phase"] == "post"]["rel_time"].min()
    if pd.notna(post_start):
        plt.axvline(x=post_start, color="red", linestyle="--", label="Inyección de Falla")

    plt.title("Resiliencia del Sistema: Latencia a través del tiempo")
    plt.xlabel("Tiempo del Experimento (segundos)")
    plt.ylabel("Latencia (Media móvil, ms)")
    plt.legend(title="Estrategia")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "dynamic_timeseries.png"), dpi=300)
    plt.close()

    # 2. Barras Pre vs Post
    print("Generando pre_vs_post_bars.png...")
    plt.figure(figsize=(9, 5))

    # Asegurar que el orden en la gráfica sea lógico
    phase_order = ["pre", "post"]
    sns.barplot(data=df, x="strategy", y="latency_ms", hue="phase", hue_order=phase_order, errorbar="ci", capsize=0.1)

    plt.title("Impacto de la Falla: Latencia Promedio (Pre vs Post)")
    plt.xlabel("Estrategia")
    plt.ylabel("Latencia Promedio (ms)")
    plt.legend(title="Fase del Experimento")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pre_vs_post_bars.png"), dpi=300)
    plt.close()

    # 3. CDF de Latencia en el Post-Fase (Cola de latencias)
    print("Generando latency_cdf_post.png...")
    df_post = df[df["phase"] == "post"]
    if not df_post.empty:
        plt.figure(figsize=(8, 5))
        sns.ecdfplot(data=df_post, x="latency_ms", hue="strategy")
        plt.title("Función de Distribución Acumulada (CDF) durante la Falla")
        plt.xlabel("Latencia (ms)")
        plt.ylabel("Proporción de Peticiones")
        # Limitar X para no ver outliers extremos que arruinan la gráfica
        q99 = df_post["latency_ms"].quantile(0.99)
        plt.xlim(0, q99)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "latency_cdf_post.png"), dpi=300)
        plt.close()

    # 4. Gráfica de Barras Apiladas: Distribución de Tráfico (Post-Fase)
    print("Generando traffic_distribution_post.png...")
    if not df_post.empty:
        plt.figure(figsize=(10, 6))
        # Contar peticiones por estrategia y nodo
        traffic_counts = df_post.groupby(['strategy', 'node']).size().reset_index(name='count')
        # Calcular el porcentaje para cada estrategia
        traffic_totals = traffic_counts.groupby('strategy')['count'].sum().reset_index(name='total')
        traffic_pct = pd.merge(traffic_counts, traffic_totals, on='strategy')
        traffic_pct['percentage'] = (traffic_pct['count'] / traffic_pct['total']) * 100

        # Pivotar para el gráfico de barras apiladas
        pivot_df = traffic_pct.pivot(index='strategy', columns='node', values='percentage').fillna(0)

        # Dibujar gráfico
        pivot_df.plot(kind='bar', stacked=True, colormap='Set2', figsize=(10, 6))

        plt.title("Distribución de Tráfico durante la Falla (Porcentaje por Nodo)")
        plt.xlabel("Estrategia")
        plt.ylabel("Porcentaje de Peticiones (%)")
        plt.legend(title="Nodo Asignado", bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "traffic_distribution_post.png"), dpi=300, bbox_inches="tight")
        plt.close()

    # 5. Tabla Markdown con Estadísticas
    print("Generando dynamic_summary_table.md...")
    table_path = os.path.join(out_dir, "dynamic_summary_table.md")

    with open(table_path, "w", encoding="utf-8") as f:
        f.write("# Tabla Resumen: Latencias Pre y Post Falla\n\n")
        f.write("| Estrategia | Fase | Media (ms) | Mediana (ms) | P90 (ms) | P99 (ms) | Total Peticiones |\n")
        f.write("|------------|------|------------|--------------|----------|----------|------------------|\n")

        # Agrupar
        grouped = df.groupby(["strategy", "phase"])
        for (strat, phase), group in grouped:
            mean = group["latency_ms"].mean()
            median = group["latency_ms"].median()
            p90 = group["latency_ms"].quantile(0.90)
            p99 = group["latency_ms"].quantile(0.99)
            count = len(group)
            f.write(f"| {strat} | {phase.upper()} | {mean:.1f} | {median:.1f} | {p90:.1f} | {p99:.1f} | {count} |\n")

    print(f"\n¡Análisis completado! Revisa la carpeta: {os.path.abspath(out_dir)}")

if __name__ == "__main__":
    main()
