# Recocido histórico con degradación del nodo C a 30 peticiones/s

Se repitió la carga de 400 peticiones, semillas 42, CatBoost de `data/rate30/`, microlotes de 50 ms y degradación de C de **0,65 a 0,26 CPU** a los 6 s. Esta corrida ejecutó `MLQuboBatch` con el recocido histórico de `dimod`: `max(20, 5K)` lecturas por microlote de (K>1) tareas y barridos predeterminados. Se registraron sus modelos QUBO y muestras para calcular la brecha exacta **fuera** del tiempo de decisión.

La corrida anterior con [recocido rápido](FAST_SA_NODE_C_RATE30.md) recibió la misma secuencia de tamaños y llegadas; ambas tuvieron 125 microlotes de varias tareas y 39 de una tarea. Se ejecutaron en momentos distintos: las colas y la telemetría que entraron al QUBO pudieron ser diferentes. El modelo predictivo se entrenó con degradación de A y no se reentrenó para C.

| Variante con C degradado | Jain nominal posterior | Jain efectivo posterior | Servidor medio (ms) | Latencia completa media (ms) | Espera antes de decidir (ms) | Solver medio por microlote múltiple (ms) |
|---|---:|---:|---:|---:|---:|---:|
| SA rápido: 1 lectura, 10 barridos | 0,7670 | 0,7628 | 287,55 | 1066,99 | 14,45 | 1,79 |
| SA histórico: 20–30 lecturas, barridos predeterminados | 0,8845 | **0,8623** | 60,12 | **95 876,10** | **94 488,92** | 1106,07 |

El histórico alcanzó mayor Jain efectivo en esta repetición, pero acumuló una espera de aproximadamente **94,49 s** por petición posterior; por eso su latencia completa media fue **95,88 s**. La baja latencia medida dentro del servidor refleja en parte que las peticiones se despacharon a lo largo de un intervalo mucho mayor. De las 187 peticiones programadas antes del cambio, **168 se decidieron después** en la corrida histórica; con el rápido fueron cero. El histórico envió **28/187** peticiones a C antes de la degradación y **34/213** después.

Como referencia, WRR obtuvo Jain efectivo **0,8611** y latencia completa media **293,05 ms** en la corrida con el solver rápido. La diferencia de Jain entre WRR y el histórico (**0,0012**) es demasiado pequeña para interpretarse con una sola repetición y se midió en corridas distintas.

## Calidad de las soluciones QUBO

En ambos casos se enumeraron todas las asignaciones factibles de cada microlote múltiple, como máximo (5^6=15,625) posibilidades. La brecha es la diferencia entre el objetivo de la asignación efectivamente despachada y el mínimo factible del **QUBO observado en esa corrida**. La penalización one-hot es constante para toda asignación factible y se omite al calcular la brecha relativa. Los microlotes de una tarea usan otra ruta y no entran en esta comparación.

| Variante | Muestras one-hot válidas | Brecha absoluta media | Brecha relativa media | C asignado tras el cambio / óptimo exacto, microlotes múltiples |
|---|---:|---:|---:|---:|
| SA rápido | 125/125 | 1921,05 | 232,24 % | 38/192 frente a 5/192 |
| SA histórico | 125/125 | **268,98** | **28,44 %** | 33/192 frente a 30/192 |

El recocido histórico se acercó mucho más al mínimo de los QUBO que recibió, con un costo de solución unas **617 veces** mayor por microlote múltiple (1106,07 frente a 1,79 ms). Las brechas de ambas filas **no provienen de QUBO idénticos**: la larga espera del histórico cambió el estado observado y, con él, los coeficientes construidos durante la corrida. Por ello, esta comparación muestra el comportamiento completo de cada variante bajo la misma carga, pero no aísla experimentalmente la calidad del solver sobre un mismo conjunto congelado de QUBO.

Una repetición no permite concluir que la diferencia de Jain o brecha sea estable. La semilla registrada controla las tareas, llegadas y `random` de Python; no se pasó una semilla explícita al recocido interno de `dimod`.

CSV: `results/dynamic_experiment_20261125_082617.csv`; QUBO y muestras: `results/qubo_quality_20261125_082617.json`; brechas por microlote: `results/qubo_gap_node_c_historical_rate30.json`; metadatos: `results/metadata_20261125_082617.json`.
