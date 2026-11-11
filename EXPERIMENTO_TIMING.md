# Repetición instrumentada del escenario de la tesis

Esta rama parte de `f5136bb`, el estado que produjo `dynamic_experiment_20261106_015612.csv`. Los cambios añaden marcas de tiempo y un proyecto Docker aislado. Se usan los mismos modelos CatBoost históricos y el mismo `dimod.SimulatedAnnealingSampler` sin semilla fijada. Por ello, la repetición permite comparar tendencias y etapas, aunque no debe producir el mismo CSV bit por bit.

## Escenario

- Cinco nodos con capacidades nominales 1.0, 0.7, 0.45, 0.5 y 0.4 vCPU.
- 400 peticiones por repetición, tamaños lognormales, llegadas Poisson.
- Reducción de `node-a` de 1.0 a 0.4 vCPU en `0.45 × 400 / tasa` segundos.
- Cinco repeticiones, semillas 42–46 para tamaños. El modo `fixed` mantiene la semilla 42 para la secuencia normalizada de llegadas de cada repetición, como en el código histórico.
- Estrategias: RR, WRR, ML-Argmin y ML-QUBO con ventana de 50 ms.

Las tasas de prueba son 14.5, 21.75 y 29 peticiones/s (1×, 1.5×, 2×). Con ventana de 50 ms, `λw` vale 0.725, 1.0875 y 1.45. En un proceso Poisson, el número esperado de peticiones en la ventana anclada por la primera llegada es `1 + λw`: 1.725, 2.0875 y 2.45. La probabilidad de que llegue al menos otra petición en esos 50 ms es `1 − exp(−λw)`: 51.6 %, 66.3 % y 76.5 %. Esto explica por qué las tres tasas prueban grados distintos de agrupación. **Es una justificación analítica posterior**: el repositorio histórico no documenta que 14.5 se eligiera mediante ese cálculo ni mediante una calibración de capacidad del clúster.

## Reproducción

Desde este worktree, ejecutar el entorno Python del proyecto y:

```text
docker compose -f docker-compose.timing.yml -p lb_thesis_timing up -d --no-build --pull never
python run_dynamic_experiment.py --reps 5 --n 400 --rate 14.5 --strategies rr wrr argmin qubo_batch
python run_dynamic_experiment.py --reps 5 --n 400 --rate 21.75 --strategies rr wrr argmin qubo_batch
python run_dynamic_experiment.py --reps 5 --n 400 --rate 29 --strategies rr wrr argmin qubo_batch
python analysis/timing_rate_report.py results/dynamic_experiment_<corrida_14.5>.csv results/dynamic_experiment_<corrida_21.75>.csv results/dynamic_experiment_<corrida_29>.csv --out results/timing_rate_report.md
```

Este compose usa puertos 15001–15003 y 16004–16005 y nombres `lb_thesis_timing-*`. `common/config.py` y `common/docker_workers.py` apuntan a esos recursos por defecto en esta rama. Los archivos de modelos históricos deben estar en `data/` (excluido de Git).

## Interpretación de los tiempos

Para cada petición se comprueba:

`latency_ms = queue_before_decision_ms + decision_wall_ms + dispatch_after_decision_ms + http_ms`.

`queue_before_decision_ms` incluye la espera de agrupación y el atraso acumulado del generador. `decision_wall_ms` es el tiempo completo de decisión del lote que sufrió cada petición. El `overhead_ms` histórico divide ese tiempo entre las peticiones del lote, por lo que no representa la espera individual. `http_ms` incluye tiempo dentro y fuera del trabajador; `server_latency_ms` es el tiempo reportado por el trabajador. Las etapas internas de QUBO se miden una vez por lote: características/estado, predicción CatBoost, formulación, solver y decodificación.

La columna `phase` conserva el criterio histórico basado en la llegada programada. `dispatch_phase` usa el instante real de envío respecto al comienzo y fin de `docker update`. Una petición etiquetada como previa puede despacharse después de la degradación si estuvo esperando la decisión. Las comparaciones de fases de la tesis deben conservar esta distinción.

El índice de Jain del informe sigue exactamente el cálculo de la tesis: primero promedia la carga normalizada de cada nodo entre repeticiones, luego calcula Jain. Se muestran referencias nominal y efectiva para la fase posterior.
