import sys
import os
import time
import subprocess
import threading
import argparse
import csv
import random
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from catboost import CatBoostRegressor
import xgboost as xgb
import lightgbm as lgb

from common.config import LOCAL_NODES, NODE_SPEED, WRR_WEIGHTS
from common.docker_workers import COMPOSE_PROJECT, ensure_docker_nodes, restart_node_containers
from common.stats_poller import StatsPoller
from loadgen.generator import generate_task_sizes
from loadgen.client import run_load, run_load_batched
from balancers.strategies import RoundRobin, WeightedRoundRobin, MLArgmin, MLSoftmax, LeastConnection, PowerOfTwoChoices


class RecordingSampler:
    """Keep each BQM and returned sample for offline quality analysis."""

    def __init__(self, sampler):
        self.sampler = sampler
        self.records = []

    def sample(self, bqm, **kwargs):
        sampleset = self.sampler.sample(bqm, **kwargs)
        self.records.append((bqm, dict(sampleset.first.sample), dict(kwargs)))
        return sampleset


FAULT_NODE = "node-a"
FAULT_CPU_BEFORE = 1.0
FAULT_CPU_AFTER = 0.4
FAULT_CONTAINER = f"{COMPOSE_PROJECT}-{FAULT_NODE}-1"


def change_cpu_limit(container, cpus):
    print(f"\n[!] Cambiando limite de CPU de {container} a {cpus}...")
    subprocess.run(["docker", "update", "--cpus", str(cpus), container], check=True, capture_output=True)
    print(f"[!] Limite actualizado a {cpus}.")


def run_with_dynamic_change(strategy, task_sizes, arrival_rate, change_delay_s,
                            arrival_seed=42):
    # Restaurar a 1.0 antes de empezar
    change_cpu_limit(FAULT_CONTAINER, FAULT_CPU_BEFORE)
    
    # Hilo para aplicar la degradacion
    fault_times = {}
    def degradator():
        time.sleep(change_delay_s)
        fault_times["start"] = time.time()
        change_cpu_limit(FAULT_CONTAINER, FAULT_CPU_AFTER)
        fault_times["applied"] = time.time()

    t = threading.Thread(target=degradator)
    t.start()
    
    t0_exp = time.time()
    try:
        res = run_load(strategy, task_sizes, arrival_rate_per_s=arrival_rate,
                       seed=arrival_seed)
    except BaseException:
        t.join()
        change_cpu_limit(FAULT_CONTAINER, FAULT_CPU_BEFORE)
        raise
    
    # Asegurar que el hilo termine
    t.join()
    
    # Calcular timestamp relativo a 0 y asignar fase
    for r in res:
        if r and r["ok"]:
            r["rel_time"] = r["t_start"] - t0_exp
            r["phase"] = "post" if r["rel_time"] >= change_delay_s else "pre"
            r["fault_start_rel_s"] = fault_times["start"] - t0_exp
            r["fault_applied_rel_s"] = fault_times["applied"] - t0_exp
            r["dispatch_phase"] = ("pre" if r["t_dispatch"] < fault_times["start"]
                                   else "transition" if r["t_dispatch"] < fault_times["applied"]
                                   else "post")
            r["decision_phase"] = (
                "pre" if r["t_decision_end"] <= fault_times["start"]
                else "post" if r["t_decision_start"] >= fault_times["applied"]
                else "transition")
            
    # Restaurar otra vez al terminar
    change_cpu_limit(FAULT_CONTAINER, FAULT_CPU_BEFORE)
    
    return [r for r in res if r and r["ok"]]


def run_with_dynamic_change_batched(strategy, task_sizes, arrival_rate, change_delay_s,
                                    batch_window_ms=50, arrival_seed=42):
    """Igual que run_with_dynamic_change pero usando micro-batching real.
    Las peticiones se agrupan en ventanas temporales y se envían al solver
    como un lote completo, permitiendo que QUBO optimice la distribución global."""
    change_cpu_limit(FAULT_CONTAINER, FAULT_CPU_BEFORE)
    if hasattr(strategy, "set_effective_capacity"):
        strategy.set_effective_capacity(FAULT_NODE, FAULT_CPU_BEFORE)
    
    fault_times = {}
    def degradator():
        time.sleep(change_delay_s)
        fault_times["start"] = time.time()
        change_cpu_limit(FAULT_CONTAINER, FAULT_CPU_AFTER)
        if hasattr(strategy, "set_effective_capacity"):
            strategy.set_effective_capacity(FAULT_NODE, FAULT_CPU_AFTER)
        fault_times["applied"] = time.time()

    t = threading.Thread(target=degradator)
    t.start()
    
    t0_exp = time.time()
    try:
        res = run_load_batched(strategy, task_sizes, arrival_rate_per_s=arrival_rate,
                               seed=arrival_seed, batch_window_ms=batch_window_ms)
    except BaseException:
        t.join()
        change_cpu_limit(FAULT_CONTAINER, FAULT_CPU_BEFORE)
        if hasattr(strategy, "set_effective_capacity"):
            strategy.set_effective_capacity(FAULT_NODE, FAULT_CPU_BEFORE)
        raise
    
    t.join()
    
    for r in res:
        if r and r["ok"]:
            r["rel_time"] = r["t_start"] - t0_exp
            r["phase"] = "post" if r["rel_time"] >= change_delay_s else "pre"
            r["fault_start_rel_s"] = fault_times["start"] - t0_exp
            r["fault_applied_rel_s"] = fault_times["applied"] - t0_exp
            r["dispatch_phase"] = ("pre" if r["t_dispatch"] < fault_times["start"]
                                   else "transition" if r["t_dispatch"] < fault_times["applied"]
                                   else "post")
            r["decision_phase"] = (
                "pre" if r["t_decision_end"] <= fault_times["start"]
                else "post" if r["t_decision_start"] >= fault_times["applied"]
                else "transition")
            
    change_cpu_limit(FAULT_CONTAINER, FAULT_CPU_BEFORE)
    if hasattr(strategy, "set_effective_capacity"):
        strategy.set_effective_capacity(FAULT_NODE, FAULT_CPU_BEFORE)
    
    return [r for r in res if r and r["ok"]]


def main():
    parser = argparse.ArgumentParser(description="Escenario 5: Fluctuaciones Dinámicas (Concept Drift)")
    parser.add_argument("--reps", type=int, default=5, help="Número de repeticiones")
    parser.add_argument("--n", type=int, default=400, help="Peticiones por repetición")
    parser.add_argument("--rate", type=float, default=14.5, help="Tasa de llegada (peticiones/seg)")
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--arrival-seed-mode", choices=("fixed", "per-rep"), default="fixed")
    parser.add_argument("--solver-seed-start", type=int, default=None,
                        help="Semilla base de random para QUBO; sin valor conserva el recocido histórico no fijado")
    parser.add_argument("--qubo-interaction", choices=("joint", "independent"),
                        default="joint",
                        help="Ablación: quitar solo las interacciones entre tareas del mismo nodo")
    parser.add_argument("--fault-fraction", type=float, default=0.45)
    parser.add_argument("--fault-node", choices=tuple(NODE_SPEED), default="node-a")
    parser.add_argument("--fault-after-cpus", type=float, default=0.4)
    parser.add_argument("--model-dir", default="data",
                        help="Carpeta de modelos; por defecto usa los modelos originales")
    parser.add_argument("--record-qubo-quality", action="store_true",
                        help="Guardar BQM y muestra de cada sublote QUBO para análisis fuera de línea")
    parser.add_argument("--strategies", nargs="*", default=["rr", "wrr", "lc", "p2c", "argmin", "softmax", "qubo_batch", "pure_qubo_batch", "ml_qubo_light", "pure_qubo_light"],
                        help="Estrategias a ejecutar (ej. --strategies argmin softmax)")
    parser.add_argument("--qubo-tabu-variants", nargs="+", default=[],
                        choices=("ml_nominal", "no_ml_nominal", "ml_effective",
                                 "no_ml_effective"),
                        help="Ablación 2x2 de L_j y W_ij con búsqueda tabú fija")
    parser.add_argument("--qubo-tabu-pending-variants", nargs="+", default=[],
                        choices=("ml_no_pending", "no_ml_no_pending",
                                 "ml_pending", "no_ml_pending",
                                 "greedy_no_ml_pending"),
                        help="Variantes de L_j y B_j con Tabu o voraz constructivo")
    parser.add_argument("--historical-ml-arm",
                        choices=("with_ml", "without_ml"),
                        help="Ablación de L_j en el QUBO conjunto histórico; K=1 conserva ML")
    parser.add_argument("--pending-alpha", type=float, default=1.0,
                        help="Peso de B_j; 1 equivale a contabilizar por completo el trabajo pendiente")
    args = parser.parse_args()
    if args.n < 1 or args.reps < 1 or args.rate <= 0 or not 0 < args.fault_fraction < 1:
        parser.error("n, reps y rate deben ser positivos; fault-fraction debe estar entre 0 y 1")
    if (not args.strategies and not args.qubo_tabu_variants
            and not args.qubo_tabu_pending_variants and not args.historical_ml_arm):
        parser.error("selecciona al menos una estrategia o una variante QUBO")
    if args.pending_alpha < 0:
        parser.error("pending-alpha debe ser no negativo")

    if not 0 < args.fault_after_cpus < NODE_SPEED[args.fault_node]:
        parser.error("fault-after-cpus debe estar entre 0 y la capacidad nominal del nodo")
    global FAULT_NODE, FAULT_CPU_BEFORE, FAULT_CPU_AFTER, FAULT_CONTAINER
    FAULT_NODE = args.fault_node
    FAULT_CPU_BEFORE = NODE_SPEED[FAULT_NODE]
    FAULT_CPU_AFTER = args.fault_after_cpus
    FAULT_CONTAINER = f"{COMPOSE_PROJECT}-{FAULT_NODE}-1"

    print(f"Iniciando escenario dinamico con {args.reps} repeticiones de {args.n} peticiones a {args.rate} req/s...")
    
    # Degradar aprox a la mitad del experimento
    change_delay_s = (args.n / args.rate) * args.fault_fraction
    print(f"La degradación ocurrirá a los {change_delay_s:.1f} segundos.")
    
    ensure_docker_nodes(LOCAL_NODES)
    
    model_cat = CatBoostRegressor()
    model_cat.load_model(os.path.join(args.model_dir, "model_catboost.cbm"))
    
    model_xgb = xgb.XGBRegressor()
    model_xgb.load_model(os.path.join(args.model_dir, "model_xgboost.json"))
    
    model_lgb = lgb.Booster(model_file=os.path.join(args.model_dir, "model_lightgbm.txt"))
    
    ml_models = [
        ("catboost", model_cat),
        ("xgboost", model_xgb),
        ("lightgbm", model_lgb)
    ]
    
    all_raw_data = []
    quality_records = []

    for rep in range(args.reps):
        seed = args.seed_start + rep
        arrival_seed = 42 if args.arrival_seed_mode == "fixed" else seed
        print(f"\n========== REPETICIÓN {rep + 1}/{args.reps} (seed={seed}) ==========")
        task_sizes = generate_task_sizes(args.n, seed=seed)
        
        # 1. Round Robin
        if "rr" in args.strategies:
            print("\n--- Ejecutando Round Robin ---")
            restart_node_containers(LOCAL_NODES)
            rr_strat = RoundRobin(LOCAL_NODES)
            res_rr = run_with_dynamic_change(rr_strat, task_sizes, args.rate, change_delay_s, arrival_seed=arrival_seed)
            for r in res_rr:
                all_raw_data.append({"strategy": "Round Robin", "rep": rep, **r})
            
        # 2. Weighted Round Robin
        if "wrr" in args.strategies:
            print("\n--- Ejecutando Weighted Round Robin ---")
            restart_node_containers(LOCAL_NODES)
            wrr_strat = WeightedRoundRobin(LOCAL_NODES, WRR_WEIGHTS)
            res_wrr = run_with_dynamic_change(wrr_strat, task_sizes, args.rate, change_delay_s, arrival_seed=arrival_seed)
            for r in res_wrr:
                all_raw_data.append({"strategy": "Weighted Round Robin", "rep": rep, **r})
            
        # 3. Least Connection
        if "lc" in args.strategies:
            print("\n--- Ejecutando Least Connection ---")
            restart_node_containers(LOCAL_NODES)
            poller_lc = StatsPoller(LOCAL_NODES, interval_ms=100, concurrent=True)
            poller_lc.start()
            try:
                lc_strat = LeastConnection(LOCAL_NODES, poller_lc)
                res_lc = run_with_dynamic_change(lc_strat, task_sizes, args.rate, change_delay_s, arrival_seed=arrival_seed)
                for r in res_lc:
                    all_raw_data.append({"strategy": "Least Connection", "rep": rep, **r})
            finally:
                poller_lc.stop()
            
        # 4. Power of Two Choices
        if "p2c" in args.strategies:
            print("\n--- Ejecutando Power of Two Choices ---")
            restart_node_containers(LOCAL_NODES)
            poller_p2c = StatsPoller(LOCAL_NODES, interval_ms=100, concurrent=True)
            poller_p2c.start()
            try:
                p2c_strat = PowerOfTwoChoices(LOCAL_NODES, poller_p2c)
                res_p2c = run_with_dynamic_change(p2c_strat, task_sizes, args.rate, change_delay_s, arrival_seed=arrival_seed)
                for r in res_p2c:
                    all_raw_data.append({"strategy": "Power of Two Choices", "rep": rep, **r})
            finally:
                poller_p2c.stop()
            
        # 5. ML-argmin (baseline)
        if "argmin" in args.strategies:
            print("\n--- Ejecutando ML-Argmin ---")
            restart_node_containers(LOCAL_NODES)
            poller_argmin = StatsPoller(LOCAL_NODES, interval_ms=100, concurrent=False)
            poller_argmin.start()
            try:
                argmin_strat = MLArgmin(LOCAL_NODES, model_cat, poller_argmin, NODE_SPEED, model_name="catboost")
                res_argmin = run_with_dynamic_change(argmin_strat, task_sizes, args.rate, change_delay_s, arrival_seed=arrival_seed)
                for r in res_argmin:
                    all_raw_data.append({"strategy": "ML-Argmin", "rep": rep, **r})
            finally:
                poller_argmin.stop()
            
        # 6. ML-softmax (propuesto)
        if "softmax" in args.strategies:
            for model_name, model_obj in ml_models:
                print(f"\n--- Ejecutando ML-Softmax ({model_name}) ---")
                restart_node_containers(LOCAL_NODES)
                poller_softmax = StatsPoller(LOCAL_NODES, interval_ms=50, concurrent=True)
                poller_softmax.start()
                try:
                    softmax_strat = MLSoftmax(LOCAL_NODES, model_obj, poller_softmax, NODE_SPEED, temperature_fraction=0.20, model_name=model_name)
                    res_softmax = run_with_dynamic_change(softmax_strat, task_sizes, args.rate, change_delay_s, arrival_seed=arrival_seed)
                    for r in res_softmax:
                        all_raw_data.append({"strategy": softmax_strat.name, "rep": rep, **r})
                finally:
                    poller_softmax.stop()

        # 7. QUBO Batch (MICRO-BATCHING REAL)
        if "qubo_batch" in args.strategies:
            print(f"\n--- Ejecutando QUBO Batch (catboost) ---")
            restart_node_containers(LOCAL_NODES)
            if args.solver_seed_start is not None:
                random.seed(args.solver_seed_start + rep)
            poller_qubo = StatsPoller(LOCAL_NODES, interval_ms=50, concurrent=True)
            poller_qubo.start()
            try:
                from balancers.strategies import MLQuboBatch
                qubo_strat = MLQuboBatch(
                    LOCAL_NODES, model_cat, poller_qubo, NODE_SPEED,
                    model_name="catboost",
                    include_pairwise=(args.qubo_interaction == "joint"))
                if args.record_qubo_quality:
                    qubo_strat.sampler = RecordingSampler(qubo_strat.sampler)
                
                # Fix 1: Usar micro-batching real (ventanas de 50ms)
                res_qubo = run_with_dynamic_change_batched(qubo_strat, task_sizes, args.rate, change_delay_s, batch_window_ms=50, arrival_seed=arrival_seed)
                for r in res_qubo:
                    all_raw_data.append({"strategy": qubo_strat.name, "rep": rep, **r})
                if args.record_qubo_quality:
                    quality_records.extend((rep, qubo_strat.name, *record)
                                           for record in qubo_strat.sampler.records)
            finally:
                poller_qubo.stop()

        # Same thesis configuration for both arms; only L_j in K>=2 changes.
        if args.historical_ml_arm:
            arm = args.historical_ml_arm
            print(f"\n--- Ablación QUBO histórico: {arm} ---")
            restart_node_containers(LOCAL_NODES)
            if args.solver_seed_start is not None:
                random.seed(args.solver_seed_start + rep)
            poller_historical = StatsPoller(LOCAL_NODES, interval_ms=50, concurrent=True)
            poller_historical.start()
            try:
                from balancers.strategies import MLQuboBatch
                strat_historical = MLQuboBatch(
                    LOCAL_NODES, model_cat, poller_historical, NODE_SPEED,
                    model_name="catboost", include_pairwise=True,
                    use_ml_base=True, use_legacy_single_task=True,
                    zero_ml_objective_term=(arm == "without_ml"))
                strat_historical.name = f"ml_qubo_historical_{arm}"
                if args.record_qubo_quality:
                    strat_historical.sampler = RecordingSampler(strat_historical.sampler)
                res_historical = run_with_dynamic_change_batched(
                    strat_historical, task_sizes, args.rate, change_delay_s,
                    batch_window_ms=50, arrival_seed=arrival_seed)
                for r in res_historical:
                    all_raw_data.append({"strategy": strat_historical.name, "rep": rep, **r})
                if args.record_qubo_quality:
                    quality_records.extend((rep, strat_historical.name, *record)
                                           for record in strat_historical.sampler.records)
            finally:
                poller_historical.stop()

        # Mismo QUBO y decodificación que MLQuboBatch; solo cambia la
        # intensidad del recocido para aislar el efecto del solver.
        if "qubo_batch_fast" in args.strategies:
            print("\n--- Ejecutando QUBO Batch (SA: 1 lectura, 10 barridos) ---")
            restart_node_containers(LOCAL_NODES)
            if args.solver_seed_start is not None:
                random.seed(args.solver_seed_start + rep)
            poller_qubo_fast = StatsPoller(LOCAL_NODES, interval_ms=50, concurrent=True)
            poller_qubo_fast.start()
            try:
                from balancers.strategies import MLQuboBatch
                qubo_fast_strat = MLQuboBatch(
                    LOCAL_NODES, model_cat, poller_qubo_fast, NODE_SPEED,
                    model_name="catboost",
                    include_pairwise=(args.qubo_interaction == "joint"),
                    sa_num_reads=1, sa_num_sweeps=10)
                qubo_fast_strat.name = "ml_qubo_batch_fast_catboost"
                if args.record_qubo_quality:
                    qubo_fast_strat.sampler = RecordingSampler(qubo_fast_strat.sampler)
                res_qubo_fast = run_with_dynamic_change_batched(
                    qubo_fast_strat, task_sizes, args.rate, change_delay_s,
                    batch_window_ms=50, arrival_seed=arrival_seed)
                for r in res_qubo_fast:
                    all_raw_data.append({"strategy": qubo_fast_strat.name, "rep": rep, **r})
                if args.record_qubo_quality:
                    quality_records.extend((rep, qubo_fast_strat.name, *record) for record in
                                           qubo_fast_strat.sampler.records)
            finally:
                poller_qubo_fast.stop()

        # Misma formulación QUBO, con búsqueda local factible y determinista.
        if "qubo_batch_local" in args.strategies:
            print("\n--- Ejecutando QUBO Batch (descenso local) ---")
            restart_node_containers(LOCAL_NODES)
            poller_qubo_local = StatsPoller(LOCAL_NODES, interval_ms=50, concurrent=True)
            poller_qubo_local.start()
            try:
                from balancers.strategies import MLQuboBatch
                from balancers.local_descent import OneHotLocalDescentSampler
                local_sampler = OneHotLocalDescentSampler(len(LOCAL_NODES))
                qubo_local_strat = MLQuboBatch(
                    LOCAL_NODES, model_cat, poller_qubo_local, NODE_SPEED,
                    model_name="catboost",
                    include_pairwise=(args.qubo_interaction == "joint"),
                    sa_num_reads=0, single_task_sampler=local_sampler)
                qubo_local_strat.name = "ml_qubo_batch_local_catboost"
                qubo_local_strat.sampler = (RecordingSampler(local_sampler)
                                           if args.record_qubo_quality else local_sampler)
                res_qubo_local = run_with_dynamic_change_batched(
                    qubo_local_strat, task_sizes, args.rate, change_delay_s,
                    batch_window_ms=50, arrival_seed=arrival_seed)
                for r in res_qubo_local:
                    all_raw_data.append({"strategy": qubo_local_strat.name, "rep": rep, **r})
                if args.record_qubo_quality:
                    quality_records.extend((rep, qubo_local_strat.name, *record)
                                           for record in qubo_local_strat.sampler.records)
            finally:
                poller_qubo_local.stop()

        # Misma formulación QUBO, con búsqueda tabú que conserva one-hot.
        if "qubo_batch_tabu" in args.strategies:
            print("\n--- Ejecutando QUBO Batch (búsqueda tabú) ---")
            restart_node_containers(LOCAL_NODES)
            poller_qubo_tabu = StatsPoller(LOCAL_NODES, interval_ms=50, concurrent=True)
            poller_qubo_tabu.start()
            try:
                from balancers.strategies import MLQuboBatch
                from balancers.tabu_search import OneHotTabuSampler
                tabu_sampler = OneHotTabuSampler(len(LOCAL_NODES))
                qubo_tabu_strat = MLQuboBatch(
                    LOCAL_NODES, model_cat, poller_qubo_tabu, NODE_SPEED,
                    model_name="catboost",
                    include_pairwise=(args.qubo_interaction == "joint"),
                    sa_num_reads=0, single_task_sampler=tabu_sampler)
                qubo_tabu_strat.name = "ml_qubo_batch_tabu_catboost"
                qubo_tabu_strat.sampler = (RecordingSampler(tabu_sampler)
                                          if args.record_qubo_quality else tabu_sampler)
                res_qubo_tabu = run_with_dynamic_change_batched(
                    qubo_tabu_strat, task_sizes, args.rate, change_delay_s,
                    batch_window_ms=50, arrival_seed=arrival_seed)
                for r in res_qubo_tabu:
                    all_raw_data.append({"strategy": qubo_tabu_strat.name, "rep": rep, **r})
                if args.record_qubo_quality:
                    quality_records.extend((rep, qubo_tabu_strat.name, *record)
                                           for record in qubo_tabu_strat.sampler.records)
            finally:
                poller_qubo_tabu.stop()

        # Ablación 2x2: mismo solver, misma carga y mismo tratamiento de K=1.
        for variant in args.qubo_tabu_variants:
            print(f"\n--- Ejecutando QUBO Tabu, variante {variant} ---")
            restart_node_containers(LOCAL_NODES)
            poller_variant = StatsPoller(LOCAL_NODES, interval_ms=50, concurrent=True)
            poller_variant.start()
            try:
                from balancers.strategies import MLQuboBatch
                from balancers.tabu_search import OneHotTabuSampler
                tabu_sampler = OneHotTabuSampler(len(LOCAL_NODES))
                use_ml = variant.startswith("ml_")
                use_effective = variant.endswith("_effective")
                variant_strat = MLQuboBatch(
                    LOCAL_NODES, model_cat, poller_variant, NODE_SPEED,
                    model_name="catboost",
                    include_pairwise=(args.qubo_interaction == "joint"),
                    sa_num_reads=0, single_task_sampler=tabu_sampler,
                    use_ml_base=use_ml,
                    effective_node_speed=(NODE_SPEED if use_effective else None),
                    use_legacy_single_task=False)
                variant_strat.name = f"qubo_tabu_{variant}"
                variant_strat.sampler = (RecordingSampler(tabu_sampler)
                                         if args.record_qubo_quality else tabu_sampler)
                results = run_with_dynamic_change_batched(
                    variant_strat, task_sizes, args.rate, change_delay_s,
                    batch_window_ms=50, arrival_seed=arrival_seed)
                all_raw_data.extend({"strategy": variant_strat.name, "rep": rep, **r}
                                    for r in results)
                if args.record_qubo_quality:
                    quality_records.extend((rep, variant_strat.name, *record)
                                           for record in variant_strat.sampler.records)
            finally:
                poller_variant.stop()

        # Ablación de carga pendiente con la misma formulación QUBO.
        pending_variants = args.qubo_tabu_pending_variants
        if pending_variants:
            shift = rep % len(pending_variants)
            pending_variants = pending_variants[shift:] + pending_variants[:shift]
        for variant in pending_variants:
            print(f"\n--- Ejecutando QUBO, carga pendiente: {variant} ---")
            restart_node_containers(LOCAL_NODES)
            poller_pending = StatsPoller(LOCAL_NODES, interval_ms=50, concurrent=True)
            poller_pending.start()
            try:
                from balancers.strategies import MLQuboBatch
                from balancers.tabu_search import OneHotGreedySampler, OneHotTabuSampler
                solver_name = "greedy" if variant.startswith("greedy_") else "tabu"
                sampler_class = (OneHotGreedySampler if solver_name == "greedy"
                                 else OneHotTabuSampler)
                pending_sampler = sampler_class(len(LOCAL_NODES))
                use_ml = variant.startswith("ml_")
                use_pending = variant in ("ml_pending", "no_ml_pending",
                                          "greedy_no_ml_pending")
                pending_strat = MLQuboBatch(
                    LOCAL_NODES, model_cat, poller_pending, NODE_SPEED,
                    model_name="catboost",
                    include_pairwise=(args.qubo_interaction == "joint"),
                    sa_num_reads=0, single_task_sampler=pending_sampler,
                    use_ml_base=use_ml, use_legacy_single_task=False,
                    pending_alpha=(args.pending_alpha if use_pending else 0.0))
                pending_strat.name = f"qubo_{solver_name}_{variant}"
                pending_strat.sampler = (RecordingSampler(pending_sampler)
                                         if args.record_qubo_quality else pending_sampler)
                results = run_with_dynamic_change_batched(
                    pending_strat, task_sizes, args.rate, change_delay_s,
                    batch_window_ms=50, arrival_seed=arrival_seed)
                all_raw_data.extend({"strategy": pending_strat.name, "rep": rep, **r}
                                    for r in results)
                if args.record_qubo_quality:
                    quality_records.extend((rep, pending_strat.name, *record)
                                           for record in pending_strat.sampler.records)
            finally:
                poller_pending.stop()

        # 8. PURE QUBO Batch (MICRO-BATCHING REAL)
        if "pure_qubo_batch" in args.strategies:
            print(f"\n--- Ejecutando Pure QUBO Batch ---")
            restart_node_containers(LOCAL_NODES)
            poller_pure_qubo = StatsPoller(LOCAL_NODES, interval_ms=50, concurrent=True)
            poller_pure_qubo.start()
            try:
                from balancers.strategies import PureQuboBatch
                pure_qubo_strat = PureQuboBatch(LOCAL_NODES, poller_pure_qubo, NODE_SPEED)
                
                # Fix 1: Usar micro-batching real
                res_pure_qubo = run_with_dynamic_change_batched(pure_qubo_strat, task_sizes, args.rate, change_delay_s, batch_window_ms=50, arrival_seed=arrival_seed)
                for r in res_pure_qubo:
                    all_raw_data.append({"strategy": pure_qubo_strat.name, "rep": rep, **r})
            finally:
                poller_pure_qubo.stop()

        # 9. ML QUBO Light (num_reads=1, num_sweeps=10, MICRO-BATCHING REAL)
        if "ml_qubo_light" in args.strategies:
            print(f"\n--- Ejecutando ML QUBO Light (catboost, sweeps=10) ---")
            restart_node_containers(LOCAL_NODES)
            poller_ml_light = StatsPoller(LOCAL_NODES, interval_ms=50, concurrent=True)
            poller_ml_light.start()
            try:
                from balancers.strategies import MLQuboBatchLight
                ml_light_strat = MLQuboBatchLight(LOCAL_NODES, model_cat, poller_ml_light, NODE_SPEED, model_name="catboost")
                
                # Fix 1: Usar micro-batching real
                res_ml_light = run_with_dynamic_change_batched(ml_light_strat, task_sizes, args.rate, change_delay_s, batch_window_ms=50, arrival_seed=arrival_seed)
                for r in res_ml_light:
                    all_raw_data.append({"strategy": ml_light_strat.name, "rep": rep, **r})
            finally:
                poller_ml_light.stop()

        # 10. Pure QUBO Light (num_reads=1, num_sweeps=10, MICRO-BATCHING REAL)
        if "pure_qubo_light" in args.strategies:
            print(f"\n--- Ejecutando Pure QUBO Light (sweeps=10) ---")
            restart_node_containers(LOCAL_NODES)
            poller_pure_light = StatsPoller(LOCAL_NODES, interval_ms=50, concurrent=True)
            poller_pure_light.start()
            try:
                from balancers.strategies import PureQuboBatchLight
                pure_light_strat = PureQuboBatchLight(LOCAL_NODES, poller_pure_light, NODE_SPEED)
                
                # Fix 1: Usar micro-batching real
                res_pure_light = run_with_dynamic_change_batched(pure_light_strat, task_sizes, args.rate, change_delay_s, batch_window_ms=50, arrival_seed=arrival_seed)
                for r in res_pure_light:
                    all_raw_data.append({"strategy": pure_light_strat.name, "rep": rep, **r})
            finally:
                poller_pure_light.stop()

    # Guardar CSV: conservar las columnas históricas y añadir medidas por etapa.
    for row in all_raw_data:
        row["rate_req_s"] = args.rate
        row["task_seed"] = args.seed_start + row["rep"]
        row["arrival_seed"] = (42 if args.arrival_seed_mode == "fixed"
                               else args.seed_start + row["rep"])
        row["solver_seed"] = (args.solver_seed_start + row["rep"]
                              if args.solver_seed_start is not None
                              and row["strategy"] in ("ml_qubo_batch_catboost",
                                                      "ml_qubo_batch_fast_catboost",
                                                      "ml_qubo_historical_with_ml",
                                                      "ml_qubo_historical_without_ml") else "")
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("results", exist_ok=True)
    csv_path = f"results/dynamic_experiment_{timestamp}.csv"
    fields = ["strategy", "rep", "phase", "rel_time", "node", "task_size",
              "latency_ms", "overhead_ms", "server_latency_ms",
              "rate_req_s", "task_seed", "arrival_seed", "solver_seed",
              "decision_phase", "dispatch_phase", "fault_start_rel_s",
              "fault_applied_rel_s", "t_start", "t_decision_start",
              "t_decision_end", "t_dispatch", "t_complete", "queue_before_decision_ms",
              "decision_wall_ms", "dispatch_after_decision_ms", "http_ms",
              "http_outside_worker_ms", "batch_id", "batch_size",
              "feature_ms", "model_inference_ms", "qubo_formulation_ms",
              "solver_ms", "decode_ms", "num_reads"]
    fields += sorted({key for row in all_raw_data for key in row
                      if key.startswith(("qubo_L_", "qubo_B_"))})
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in all_raw_data:
            writer.writerow({field: r.get(field, "") for field in fields})

    print(f"\n[V] Datos crudos de {args.reps} repeticiones guardados en {csv_path}")

    # Guardar metadatos de la corrida junto al CSV
    import json as _json
    from balancers.strategies import MLQuboBatch as _MLQuboBatch
    metadata = {
        "timestamp": timestamp,
        "csv_file": csv_path,
        # --- Parámetros de carga ---
        "n_requests": args.n,
        "arrival_rate_req_s": args.rate,
        "model_dir": args.model_dir,
        "n_repetitions": args.reps,
        "seeds": [args.seed_start + r for r in range(args.reps)],
        "arrival_seed_mode": args.arrival_seed_mode,
        "arrival_seeds": ([42] * args.reps if args.arrival_seed_mode == "fixed"
                          else [args.seed_start + r for r in range(args.reps)]),
        "solver_seed_start": args.solver_seed_start,
        "solver_seeds": ([args.solver_seed_start + r for r in range(args.reps)]
                         if args.solver_seed_start is not None else None),
        "batch_window_ms": 50,
        # --- Parámetros de degradación ---
        "change_delay_s": change_delay_s,
        "concept_drift": {
            "container": FAULT_CONTAINER,
            "cpu_before": FAULT_CPU_BEFORE,
            "cpu_after": FAULT_CPU_AFTER,
            "trigger_pct_of_experiment": args.fault_fraction,
        },
        # --- Parámetros del SA (MLQuboBatch) ---
        "sa_sampler": "dimod.SimulatedAnnealingSampler",
        "sa_num_reads_formula": "max(20, K * 5)",
        "sa_num_reads_max_batch": max(20, _MLQuboBatch.MAX_BATCH_SIZE * 5),
        "sa_num_sweeps": "dimod default",
        "fast_sa": {"strategy": "ml_qubo_batch_fast_catboost",
                    "num_reads": 1, "num_sweeps": 10,
                    "qubo_formulation": "same as ml_qubo_batch_catboost"},
        "qubo_interaction": args.qubo_interaction,
        "max_batch_size_M": _MLQuboBatch.MAX_BATCH_SIZE,
        # --- Nodos del clúster ---
        "nodes": [
            {"id": n["id"], "url": n["url"], "cpu_nominal": n["speed"]}
            for n in LOCAL_NODES
        ],
        # --- Estrategias ejecutadas ---
        "strategies_run": args.strategies,
        "historical_ml_arm": args.historical_ml_arm,
        "node_profile": os.environ.get("LB_NODE_PROFILE", "current"),
        "historical_ml_design": {
            "single_task": "legacy MLQubo with ML in both arms",
            "joint_task": "CatBoost inference in both arms; zero only L_j in objective",
            "one_hot_penalty": "same predicted-L-based coefficient in both arms",
            "solver": "historical dimod SA, same reads and default sweeps",
        } if args.historical_ml_arm else None,
        "qubo_tabu_variants": args.qubo_tabu_variants,
        "qubo_tabu_variants_design": {
            "solver": "OneHotTabuSampler; same parameters for all four variants",
            "ml_base": "L_j = CatBoost prediction / 10, or zero",
            "capacity": "W_ij = 10 * (task_size_i / mean_batch_size) / C_j",
            "effective_capacity": "oracle CPU quota after docker update; not observed by a deployable balancer",
            "single_task": "same QUBO formulation for K=1 in all four variants",
            "microbatch_window_ms": 50,
        },
        "qubo_tabu_pending_variants": args.qubo_tabu_pending_variants,
        "pending_alpha": args.pending_alpha,
        "pending_variant_solver": {
            variant: ("OneHotGreedySampler: Tabu's task-order initial assignment"
                      if variant.startswith("greedy_") else "OneHotTabuSampler")
            for variant in args.qubo_tabu_pending_variants},
        "pending_variant_order": "CLI order rotated by repetition within one invocation",
        "pending_work_definition": (
            "B_j = 10 * sum(task_size of assigned unfinished tasks) / "
            "(mean current microbatch task_size * nominal CPU capacity_j); "
            "snapshot taken before solving each microbatch; removed at HTTP completion"),
    }
    if "qubo_batch_fast" not in args.strategies:
        metadata.pop("fast_sa")
    if "qubo_batch_local" in args.strategies:
        metadata["local_descent"] = {
            "strategy": "ml_qubo_batch_local_catboost",
            "initialization": "greedy feasible assignment in task order",
            "neighborhood": "single-task moves and pair swaps",
            "selection": "best improvement until local minimum, max 100 iterations",
            "num_reads": 0,
            "qubo_formulation": "same as ml_qubo_batch_catboost",
        }
    if "qubo_batch_tabu" in args.strategies:
        metadata["tabu_search"] = {
            "strategy": "ml_qubo_batch_tabu_catboost",
            "initialization": "greedy feasible assignment in task order",
            "neighborhood": "single-task moves and pair swaps",
            "selection": "best admissible neighbor; retain best seen",
            "tabu_attribute": "reverse task-node move",
            "tenure": "max(2, K // 2)",
            "max_iterations": "10 * K",
            "stall_limit": "3 * K iterations without best improvement",
            "aspiration": "allow tabu move if it improves global best",
            "num_reads": 0,
            "qubo_formulation": "same as ml_qubo_batch_catboost",
        }
    if (not args.historical_ml_arm and not any(
            s in args.strategies for s in ("qubo_batch", "qubo_batch_fast"))):
        for key in ("sa_sampler", "sa_num_reads_formula", "sa_num_reads_max_batch",
                    "sa_num_sweeps"):
            metadata.pop(key)
    if args.record_qubo_quality:
        quality_path = f"results/qubo_quality_{timestamp}.json"
        serializable = []
        for rep, strategy, bqm, sample, kwargs in quality_records:
            serializable.append({
                "rep": rep,
                "strategy": strategy,
                "num_tasks": len(bqm.variables) // len(LOCAL_NODES),
                "linear": [[int(v), float(bias)] for v, bias in bqm.linear.items()],
                "quadratic": [[int(u), int(v), float(bias)]
                              for (u, v), bias in bqm.quadratic.items()],
                "offset": float(bqm.offset),
                "sample": {str(int(v)): int(value) for v, value in sample.items()},
                "sampler_args": kwargs,
            })
        with open(quality_path, "w", encoding="utf-8") as f:
            _json.dump(serializable, f, indent=2)
        metadata["quality_file"] = quality_path
        metadata["quality_scope"] = (
            "all recorded QUBO sublots, including K=1; "
            "historical strategies may omit K=1")
        print(f"[V] QUBO y muestras guardados en {quality_path}")
    meta_path = f"results/metadata_{timestamp}.json"
    with open(meta_path, "w") as f:
        _json.dump(metadata, f, indent=2)
    print(f"[V] Metadatos de la corrida guardados en {meta_path}")

    # Generar grafico promediado
    plt.figure(figsize=(12, 6))
    
    # Agrupar por estrategia y bucket de tiempo (segundo exacto)
    bucketed_data = defaultdict(lambda: defaultdict(list))
    for r in all_raw_data:
        bucket = int(r["rel_time"])
        bucketed_data[r["strategy"]][bucket].append(r["latency_ms"])
        
    colors = {
        "Round Robin": "gray",
        "Weighted Round Robin": "red",
        "Least Connection": "purple",
        "Power of Two Choices": "green",
        "ML-Argmin": "orange",
        "ml_softmax_catboost": "blue",
        "ml_softmax_xgboost": "dodgerblue",
        "ml_softmax_lightgbm": "cyan"
    }

    def moving_average(x, w):
        return np.convolve(x, np.ones(w), 'valid') / w

    for strat, buckets in bucketed_data.items():
        sorted_buckets = sorted(buckets.keys())
        avg_latencies = [np.mean(buckets[b]) for b in sorted_buckets]
        
        w = 3 # Ventana de media móvil más pequeña porque ya agrupamos por segundo
        if len(sorted_buckets) > w:
            plt.plot(sorted_buckets[w-1:], moving_average(avg_latencies, w), 
                     label=strat, color=colors.get(strat, "black"), linewidth=2)
        
    plt.axvline(x=change_delay_s, color='black', linestyle='--', label=f'Degradacion {FAULT_NODE} (t={change_delay_s:.1f}s)')
    
    plt.title(f"Adaptabilidad ante fallas de capacidad (Promedio sobre {args.reps} repeticiones)")
    plt.xlabel("Tiempo del experimento (segundos)")
    plt.ylabel("Latencia Promedio (ms)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = f"results/dynamic_experiment_plot_{timestamp}.png"
    plt.savefig(plot_path)
    print(f"[V] Grafico promediado guardado en {plot_path}")

if __name__ == "__main__":
    main()
