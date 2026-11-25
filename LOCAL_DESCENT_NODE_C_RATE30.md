# Descenso local para QUBO con degradación del nodo C

Se ejecutó una repetición de **400 peticiones a 30 peticiones/s**, con C degradado de **0,65 a 0,26 CPU** a los 6 s. Se conservaron las semillas 42 de tareas y llegadas, el CatBoost de `data/rate30/`, la ventana de 50 ms, el límite de ocho tareas por sublote y la formulación QUBO original. El modelo se entrenó con A degradado; no se reentrenó para C.

El nuevo solucionador inicia cada microlote con una asignación voraz factible en el orden de llegada de las tareas y aplica **descenso local de mejor mejora**: prueba mover una tarea a otro nodo y permutar los destinos de dos tareas, hasta que ninguna operación reduzca el objetivo o se alcancen 100 iteraciones. Mantiene exactamente una asignación por tarea. Para microlotes de una sola tarea, resuelve la formulación individual mediante la misma elección local. El código está en `balancers/local_descent.py`.

Las 400 tareas, fases de llegada y tamaños de microlote coincidieron con las pruebas previas de C. Las cifras posteriores corresponden a las 213 peticiones cuya llegada programada ocurrió después del cambio. Jain efectivo usa C=0,26; Jain nominal usa C=0,65.

| Estrategia | Jain nominal posterior | Jain efectivo posterior | Servidor medio (ms) | Latencia completa media (ms) | P95 completo (ms) |
|---|---:|---:|---:|---:|---:|
| RR¹ | 0,8974 | 0,7935 | 166,83 | 484,72 | 3015,41 |
| WRR¹ | 0,9976 | **0,8611** | 146,14 | 293,05 | 1468,75 |
| ML-Argmin¹ | 0,5688 | 0,6454 | 123,63 | 571,24 | 1652,65 |
| QUBO + recocido rápido¹ | 0,7670 | 0,7628 | 287,55 | 1066,99 | 3297,85 |
| QUBO + recocido histórico² | 0,8845 | 0,8623 | 60,12 | 95 876,10 | 125 154,90 |
| **QUBO + descenso local** | 0,6744 | 0,7443 | 125,88 | **200,93** | **560,95** |

¹ Datos de la corrida de [recocido rápido](FAST_SA_NODE_C_RATE30.md). ² Datos de la corrida de [recocido histórico](HISTORICAL_SA_NODE_C_RATE30.md). Las estrategias se ejecutaron en momentos distintos, aunque recibieron la misma carga y la misma degradación; estas cifras describen una repetición por variante, no una comparación estadística.

## Calidad de solución y tiempo

Se guardó cada QUBO y su asignación para los **125 microlotes de 2 a 6 tareas**. El óptimo factible de cada uno se obtuvo enumerando como máximo (5^6=15,625) repartos. La brecha es la diferencia entre el objetivo de la asignación despachada y el mínimo del QUBO observado en **esa misma corrida**; para el porcentaje se omite la penalización one-hot, constante entre repartos factibles. Los 39 microlotes de una tarea no entran en este cálculo.

| Solucionador | Brecha relativa media | Brecha absoluta media | Microlotes exactamente óptimos | Tiempo medio por microlote múltiple |
|---|---:|---:|---:|---:|
| Recocido rápido¹ | 232,24 % | 1921,05 | — | 1,79 ms |
| Recocido histórico² | 28,44 % | 268,98 | — | 1106,07 ms |
| **Descenso local** | **0,033 %** | **0,73** | **118/125** | **0,37 ms** |

Las 125 asignaciones del descenso local fueron válidas. Entre las **192 tareas posteriores** pertenecientes a microlotes múltiples, el óptimo de sus QUBO asignó **22 a C** y el descenso local también asignó **22**. En las 400 peticiones, C recibió **46/187 antes** y **25/213 después** de degradarse.

El resultado aclara un límite de la formulación: **minimizar casi exactamente el objetivo QUBO no maximizó el Jain efectivo global**. En la fase posterior, el descenso local no asignó ninguna petición al nodo E y concentró 152 de 213 en A y B; por eso su Jain efectivo fue 0,7443, inferior al de RR y WRR. Al mismo tiempo obtuvo la menor latencia completa media de las corridas observadas. La latencia del servidor fue 125,88 ms, cercana a la de ML-Argmin y menor que la de RR y WRR en sus corridas.

Las brechas de los tres solucionadores no se calcularon sobre QUBO idénticos: cada corrida observó colas y telemetría distintas. La comparación previa fuera de línea sobre los **mismos QUBO congelados** de la corrida rápida mostró que este descenso local alcanzó el óptimo en 119/125 microlotes, con brecha relativa media de 0,052 %. El cálculo se puede repetir con `analysis/offline_local_gap.py`. Esto apoya que el algoritmo local resuelve bien **esa función objetivo**, pero no demuestra que mejore Jain en repetidas ejecuciones. Se necesitan más semillas para evaluar estabilidad.

Datos crudos: `results/dynamic_experiment_20261125_121714.csv`; QUBO y asignaciones: `results/qubo_quality_20261125_121714.json`; brechas por microlote: `results/qubo_gap_node_c_local_rate30.json`; metadatos: `results/metadata_20261125_121714.json`.
