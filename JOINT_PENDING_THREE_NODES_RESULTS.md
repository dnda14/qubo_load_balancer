# Optimización conjunta frente a asignación voraz con carga pendiente

Se compararon Tabú y su construcción voraz inicial con el mismo QUBO en tres degradaciones separadas: A, C y E. Cada escenario tuvo cinco parejas de 400 tareas a 30 peticiones/s, microlotes de 50 ms, `L_j=0`, `α=1` y degradación del 60 % programada al 45 % de la duración nominal. Las parejas compartieron semillas 42–46 y alternaron el orden de los brazos.

## Resultado operativo por escenario

Jain efectivo se calcula por corrida sobre las peticiones posteriores a la llegada programada. Cada Δ es Tabú menos voraz, emparejado por semilla. Las cifras con ± son media y desviación estándar de cinco corridas, no de peticiones ni de microlotes.

| Nodo degradado | Jain Tabú | Jain voraz | Δ Jain pareado | Bloques favorables | Rango Δ Jain | Δ E2E (ms) | Decisión Tabú/voraz (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| node-a: 1.00→0.40 | 0.8266 ± 0.0646 | 0.8033 ± 0.0224 | 0.0233 ± 0.0498 | 3/5 | -0.0203 a +0.1009 | 3.23 ± 28.18 | 1.549 ± 0.311 / 0.390 ± 0.015 |
| node-c: 0.65→0.26 | 0.8521 ± 0.0277 | 0.8161 ± 0.0258 | 0.0360 ± 0.0217 | 5/5 | +0.0136 a +0.0722 | -3.33 ± 10.91 | 1.570 ± 0.175 / 0.444 ± 0.017 |
| node-e: 0.40→0.16 | 0.9117 ± 0.0438 | 0.8440 ± 0.0294 | 0.0677 ± 0.0313 | 5/5 | +0.0292 a +0.1119 | 2.81 ± 8.64 | 1.621 ± 0.337 / 0.372 ± 0.011 |

## Calidad sobre las mismas instancias congeladas

En cada QUBO guardado durante cualquiera de las dos políticas se ejecutaron ambos algoritmos y se obtuvo el óptimo factible por búsqueda exacta. La tabla considera solo microlotes de dos o más tareas. Este análisis aísla la búsqueda sobre coeficientes fijos; el rendimiento real incluye la evolución diferente de `B_j`.

| Nodo | QUBO múltiples evaluados | Tabú mejora la energía | Óptimos Tabú | Óptimos voraz |
|---|---:|---:|---:|---:|
| node-a | 1228 | 849/1228 | 1226/1228 | 379/1228 |
| node-c | 1228 | 842/1228 | 1224/1228 | 386/1228 |
| node-e | 1228 | 857/1228 | 1226/1228 | 371/1228 |

## Diferencias por pareja

| Nodo | Semilla | Δ Jain efectivo | Δ E2E (ms) |
|---|---:|---:|---:|
| node-a | 42 | -0.0203 | -18.36 |
| node-a | 43 | +0.0209 | -2.96 |
| node-a | 44 | +0.1009 | +52.62 |
| node-a | 45 | +0.0350 | -7.39 |
| node-a | 46 | -0.0198 | -7.78 |
| node-c | 42 | +0.0322 | -5.37 |
| node-c | 43 | +0.0136 | -4.22 |
| node-c | 44 | +0.0722 | -9.19 |
| node-c | 45 | +0.0296 | +15.17 |
| node-c | 46 | +0.0323 | -13.04 |
| node-e | 42 | +0.0567 | -1.49 |
| node-e | 43 | +0.0292 | +4.13 |
| node-e | 44 | +0.1119 | -5.08 |
| node-e | 45 | +0.0833 | +17.10 |
| node-e | 46 | +0.0571 | -0.61 |

## Ablación previa de ML y carga pendiente

En una campaña 2×2 separada, con C degradado y la misma tasa de 30 peticiones/s, se hicieron cinco corridas por variante usando Tabú. Las medias posteriores fueron:

| Variante | Jain efectivo | E2E (ms) |
|---|---:|---:|
| ML, sin `B_j` | 0.6263 | 165.1 |
| Sin ML, sin `B_j` | 0.6687 | 189.9 |
| ML + `B_j` | 0.7672 | 115.1 |
| Sin ML + `B_j` | 0.8604 | 102.9 |

Agregar `B_j` elevó Jain en las cinco semillas, tanto con ML como sin ML. Con `B_j`, la variante sin ML también superó a la variante con ML en las cinco semillas. Este resultado cuestiona la utilidad o escala de `L_j` en esta configuración; no evalúa otros predictores ni otras formulaciones. Los valores proceden de otra campaña y no se combinan numéricamente con la tabla Tabú-voraz. Detalles en [QUBO_PENDING_NODE_C_RATE30.md](QUBO_PENDING_NODE_C_RATE30.md).

## Alcance

Las cinco corridas emparejadas de cada nodo son las unidades de repetición. Los QUBO de una misma corrida comparten estado y carga; no son repeticiones independientes del sistema. Se reutilizaron las mismas semillas en los tres escenarios, ejecutados en sesiones distintas, por lo que no se calcula una prueba confirmatoria conjunta de 15 observaciones independientes. El resultado evalúa la búsqueda conjunta con Tabú para esta función objetivo; no demuestra que QUBO sea superior a toda formulación clásica.

La ablación histórica de `L_j` a 14,5 peticiones/s y con SA está en [HISTORICAL_ML_ABLATION_RESULTS.md](HISTORICAL_ML_ABLATION_RESULTS.md); sus cifras no se promedian con las de esta comparación.
