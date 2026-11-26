import time
import numpy as np
import requests
from concurrent.futures import ThreadPoolExecutor


def _send(node, task_size, out, idx, on_complete=None, target_time=None,
          overhead_ms=0.0, timing=None, on_work_complete=None):
    t0 = time.time()
    try:
        r = requests.post(node["url"] + "/process", json={"task_size": task_size}, timeout=15)
        r.raise_for_status()
        server_latency = r.json().get("latency_ms")
        ok = True
        err = None
    except Exception as e:
        server_latency = None
        ok = False
        err = repr(e)
    
    t1 = time.time()
    # Si se provee target_time, medimos end-to-end desde que la petición "llegó" teóricamente
    start_measurement = target_time if target_time is not None else t0
    total_ms = (t1 - start_measurement) * 1000.0
    timing = timing or {}
    decision_start = timing.get("decision_start", t0)
    decision_end = timing.get("decision_end", t0)
    http_ms = (t1 - t0) * 1000.0
    
    out[idx] = {
        "task_size": task_size,
        "node": node["id"],
        "latency_ms": total_ms,
        "server_latency_ms": server_latency,
        "overhead_ms": overhead_ms,
        "ok": ok,
        "error": err,
        "t_start": start_measurement,
        "t_dispatch": t0,
        "t_complete": t1,
        "t_decision_start": decision_start,
        "t_decision_end": decision_end,
        "queue_before_decision_ms": max(0.0, (decision_start - start_measurement) * 1000.0),
        "decision_wall_ms": timing.get("decision_ms", 0.0),
        "dispatch_after_decision_ms": max(0.0, (t0 - decision_end) * 1000.0),
        "http_ms": http_ms,
        "http_outside_worker_ms": (http_ms - server_latency
                                   if server_latency is not None else None),
        "batch_id": timing.get("batch_id", ""),
        "batch_size": timing.get("batch_size", 1),
        "feature_ms": timing.get("feature_ms", ""),
        "model_inference_ms": timing.get("model_inference_ms", ""),
        "qubo_formulation_ms": timing.get("qubo_formulation_ms", ""),
        "solver_ms": timing.get("solver_ms", ""),
        "decode_ms": timing.get("decode_ms", ""),
        "num_reads": timing.get("num_reads", ""),
        **{key: value for key, value in timing.items()
           if key.startswith(("qubo_L_", "qubo_B_"))},
    }
    if on_complete:
        on_complete(node["id"])
    if on_work_complete:
        on_work_complete(node["id"], task_size)


def run_load(strategy, task_sizes, arrival_rate_per_s=15.0, max_workers=60, seed=None):
    """Despacha task_sizes contra la estrategia dada, con llegadas Poisson
    (inter-arrival exponencial) para simular tráfico concurrente realista."""
    rng = np.random.default_rng(seed)
    n = len(task_sizes)
    inter_arrivals = rng.exponential(1.0 / arrival_rate_per_s, size=n)
    arrival_times = np.cumsum(inter_arrivals)

    results = [None] * n
    t_start = time.time()

    on_complete = getattr(strategy, 'on_complete', None)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = []
        for i, task_size in enumerate(task_sizes):
            target_time = t_start + arrival_times[i]
            now = time.time()
            if target_time > now:
                time.sleep(target_time - now)
            t_algo_start = time.time()
            node, _preds = strategy.select(task_size)
            t_algo_end = time.time()
            overhead_ms = (t_algo_end - t_algo_start) * 1000.0
            timing = {"decision_start": t_algo_start, "decision_end": t_algo_end,
                      "decision_ms": (t_algo_end - t_algo_start) * 1000.0,
                      "batch_id": i, "batch_size": 1}
            futures.append(ex.submit(_send, node, task_size, results, i,
                                     on_complete, target_time, overhead_ms, timing))
        for f in futures:
            f.result()

    return results

def run_load_batched(strategy, task_sizes, arrival_rate_per_s=15.0, max_workers=60, seed=None, batch_window_ms=50):
    """
    Despacha task_sizes pero los agrupa en micro-lotes en ventanas de batch_window_ms.
    El balanceador (strategy) recibe un lote completo para decidir de forma conjunta,
    optimizando la carga global de los nodos de destino.
    """
    rng = np.random.default_rng(seed)
    n = len(task_sizes)
    inter_arrivals = rng.exponential(1.0 / arrival_rate_per_s, size=n)
    arrival_times = np.cumsum(inter_arrivals)

    results = [None] * n
    t_start = time.time()

    on_complete = getattr(strategy, 'on_complete', None)
    on_work_complete = getattr(strategy, 'on_work_complete', None)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = []
        i = 0
        batch_id = 0
        while i < n:
            target_time = t_start + arrival_times[i]
            now = time.time()
            if target_time > now:
                time.sleep(target_time - now)
            
            # Agrupar peticiones que caen dentro de la misma ventana de micro-batching
            batch_start_time = arrival_times[i]
            batch_indices = []
            while i < n and arrival_times[i] <= batch_start_time + (batch_window_ms / 1000.0):
                batch_indices.append(i)
                i += 1
            
            # Asegurar que todas las peticiones del batch hayan llegado cronológicamente
            last_target = t_start + arrival_times[batch_indices[-1]]
            now = time.time()
            if last_target > now:
                time.sleep(last_target - now)

            batch_task_sizes = [task_sizes[j] for j in batch_indices]
            
            t_algo_start = time.time()
            batch_decisions = strategy.select_batch(batch_task_sizes)
            t_algo_end = time.time()
            decision_ms = (t_algo_end - t_algo_start) * 1000.0
            overhead_ms_per_task = decision_ms / len(batch_task_sizes)
            timing = {"decision_start": t_algo_start, "decision_end": t_algo_end,
                      "decision_ms": decision_ms, "batch_id": batch_id,
                      "batch_size": len(batch_task_sizes),
                      **getattr(strategy, "last_batch_info", {})}
            
            for j_idx, idx in enumerate(batch_indices):
                node, _preds = batch_decisions[j_idx]
                req_target_time = t_start + arrival_times[idx]
                futures.append(ex.submit(_send, node, batch_task_sizes[j_idx],
                                         results, idx, on_complete, req_target_time,
                                         overhead_ms_per_task, timing,
                                         on_work_complete))
            batch_id += 1
                
        for f in futures:
            f.result()

    return results
