# Búsqueda tabú para QUBO con degradación del nodo C

Se ejecutó una repetición de **400 peticiones a 30 peticiones/s**, con degradación de C de **0,65 a 0,26 CPU** a los 6 s. Se mantuvieron las semillas 42 para tareas y llegadas, CatBoost de `data/rate30/`, la ventana de microlotes de 50 ms y la formulación QUBO original. El modelo se entrenó con degradación de A y no se reentrenó para C.

La búsqueda tabú comienza con una asignación voraz factible en el orden de llegada. En cada iteración elige el mejor vecino admisible entre cambios de nodo de una tarea y permutas de destinos de dos tareas. Prohíbe temporalmente revertir un cambio durante `max(2, K // 2)` pasos, salvo si la reversión mejora el mejor costo conocido. Guarda la mejor asignación encontrada y termina tras `10K` iteraciones o `3K` sin mejorarla, para un microlote de (K) tareas. Todas las asignaciones mantienen la restricción de un nodo por tarea. El algoritmo es determinista; `solver_seed_start` no afecta su búsqueda. El código está en `balancers/tabu_search.py`.

Las 400 tareas, fases de llegada y tamaños de microlote coincidieron con las corridas anteriores. Los resultados posteriores usan las 213 peticiones cuya llegada programada ocurrió después del cambio. Jain nominal usa C=0,65; Jain efectivo usa C=0,26.

| Estrategia | Jain nominal posterior | Jain efectivo posterior | Servidor medio (ms) | Latencia completa media (ms) | P95 completo (ms) |
|---|---:|---:|---:|---:|---:|
| RR¹ | 0,8974 | 0,7935 | 166,83 | 484,72 | 3015,41 |
| WRR¹ | 0,9976 | 0,8611 | 146,14 | 293,05 | 1468,75 |
| ML-Argmin¹ | 0,5688 | 0,6454 | 123,63 | 571,24 | 1652,65 |
| QUBO + recocido rápido¹ | 0,7670 | 0,7628 | 287,55 | 1066,99 | 3297,85 |
| QUBO + recocido histórico² | 0,8845 | 0,8623 | 60,12 | 95 876,10 | 125 154,90 |
| QUBO + descenso local³ | 0,6744 | 0,7443 | 125,88 | **200,93** | 560,95 |
| **QUBO + búsqueda tabú** | 0,7481 | 0,8325 | 132,07 | 207,28 | **497,47** |

¹ Resultados de la corrida de [recocido rápido](FAST_SA_NODE_C_RATE30.md). ² [Recocido histórico](HISTORICAL_SA_NODE_C_RATE30.md). ³ [Descenso local](LOCAL_DESCENT_NODE_C_RATE30.md). Todas usaron la misma carga y degradación, pero se ejecutaron en momentos distintos; una repetición por estrategia no permite estimar variabilidad ni significación estadística.

## Calidad de solución y costo

Se guardaron el QUBO y la asignación de los **125 microlotes con 2–6 tareas**. El óptimo factible de cada uno se obtuvo por enumeración completa de hasta (5^6=15,625) asignaciones. La brecha relativa compara la asignación despachada con el óptimo del **QUBO observado en esa corrida**, tras retirar la penalización one-hot, constante en repartos factibles. Los 39 microlotes de una tarea no entran en este cálculo.

| Solucionador | Brecha relativa media | Microlotes exactamente óptimos | Tiempo medio por microlote múltiple |
|---|---:|---:|---:|
| Recocido rápido¹ | 232,24 % | — | 1,79 ms |
| Recocido histórico² | 28,44 % | — | 1106,07 ms |
| Descenso local³ | 0,033 % | 118/125 | **0,37 ms** |
| **Búsqueda tabú** | **0,000 %** | **125/125** | 1,52 ms |

Las 125 muestras tabú cumplieron la restricción one-hot. Entre las **192 tareas posteriores** en microlotes múltiples, tanto el óptimo de los QUBO de esta corrida como la búsqueda tabú asignaron **17 a C**. En las 400 peticiones, C recibió **22/187 antes** y **17/213 después** de degradarse. El descenso local asignó 25/213 a C tras el cambio, pero vio una telemetría diferente.

Para separar la calidad del solver del cambio de telemetría entre corridas, se aplicó la búsqueda tabú **fuera de línea a los mismos 125 QUBO congelados de la corrida de recocido rápido**. Alcanzó el óptimo en **125/125**, mientras que el descenso local alcanzó **119/125**. El cálculo se puede reproducir con `analysis/offline_tabu_gap.py` y `analysis/offline_local_gap.py`. Las brechas medidas durante las ejecuciones reales no son pareadas sobre QUBO idénticos.

En esta repetición, tabú combinó una brecha QUBO nula con latencia completa similar a la del descenso local y Jain efectivo mayor (**0,8325 frente a 0,7443**). Aun así, WRR obtuvo mayor Jain (**0,8611**). Resolver exactamente estos microlotes tampoco demuestra que la función objetivo QUBO maximice el Jain global. Hacen falta más semillas para saber si la ventaja observada de tabú sobre el descenso local se sostiene.

Datos crudos: `results/dynamic_experiment_20261125_122754.csv`; QUBO y asignaciones: `results/qubo_quality_20261125_122754.json`; brechas por microlote: `results/qubo_gap_node_c_tabu_rate30.json`; metadatos: `results/metadata_20261125_122754.json`.
