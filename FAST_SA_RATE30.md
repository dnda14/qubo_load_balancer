# Recocido rápido frente al histórico a 30 peticiones/s

Una repetición de 400 peticiones por estrategia con CatBoost de `data/rate30/`, semillas de tareas y llegadas 42, ventana de microlotes de 50 ms, sublotes de hasta 8 tareas y degradación de A de 1,00 a 0,40 CPU a los 6 s. Las dos variantes QUBO usan la misma función objetivo, los mismos términos cuadráticos, las mismas características y la misma decodificación. Solo cambia la intensidad de `dimod.SimulatedAnnealingSampler`: histórico `max(20, 5K)` lecturas con barridos predeterminados; rápido 1 lectura y 10 barridos por sublote de K>1. Para K=1, ambos usan la misma ruta de decisión individual. Esta variante rápida difiere de `MLQuboBatchLight`, que además modifica la función QUBO.

Cada estrategia recibió los mismos tamaños y fases de llegada. Las dos variantes QUBO también tuvieron exactamente los mismos microlotes. El índice de Jain efectivo usa la suma de tamaños por nodo dividida por su capacidad tras la degradación. La fase posterior se determina por la llegada programada. Las cuatro etapas de latencia reconstruyen la latencia completa con error máximo 0.0000 ms.

## Resultados posteriores al cambio

| Estrategia | n | Jain efectivo | Jain nominal | Servidor medio (ms) | Extremo a extremo medio (ms) | P95 extremo a extremo (ms) | Espera antes de decidir (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| RR | 213 | 0.9360 | 0.8974 | 101.52 | 141.61 | 401.37 | 0.41 |
| WRR | 213 | 0.8384 | 0.9976 | 156.47 | 455.94 | 1921.91 | 0.46 |
| ML-Argmin | 213 | 0.4481 | 0.4152 | 201.97 | 3045.61 | 7561.84 | 1.20 |
| QUBO + SA histórico | 213 | 0.7339 | 0.8836 | 59.73 | 103063.40 | 133028.57 | 101652.12 |
| QUBO + SA rápido | 213 | 0.8384 | 0.7670 | 157.63 | 436.53 | 1847.85 | 14.41 |

## Costo del solucionador

Los tiempos del solver se cuentan una vez por microlote de varias tareas; cada estrategia QUBO tuvo 125 de esos microlotes y 39 de una sola tarea. El tiempo de decisión de la tabla anterior se atribuye a cada petición que espera el microlote.

| Variante | Lecturas medias | Solver medio por microlote múltiple (ms) | Solver total en 125 microlotes (s) | Inferencia ML media por microlote múltiple (ms) |
|---|---:|---:|---:|---:|
| QUBO + SA histórico | 20.56 | 1169.28 | 146.160 | 8.06 |
| QUBO + SA rápido | 1.00 | 1.46 | 0.183 | 4.54 |

## Lectura de la corrida

El solver rápido redujo su tiempo medio por microlote múltiple de 1169.28 a 1.46 ms (800 veces). La latencia completa media posterior pasó de 103.06 a 0.437 s. El Jain efectivo fue 0.7339 con el histórico y 0.8384 con el rápido. Estas diferencias describen esta ejecución, no prueban que una sola lectura siempre encuentre mejores asignaciones.
RR mantuvo Jain 0.9360 y latencia completa media 141.61 ms; la variante rápida no lo superó en estas métricas. El servidor de la versión histórica parece más rápido porque su larga cola de decisión extendió los despachos en el tiempo; la latencia completa incluye esa espera.
En la nueva corrida histórica, 168 peticiones programadas antes del cambio se decidieron después; con el solver rápido fueron 0. La cola altera el estado efectivo que observan los algoritmos.
La corrida histórica previa (`dynamic_experiment_20261125_060158.csv`) sigue intacta: Jain efectivo posterior 0.7276 y latencia completa media 98.27 s. La variación entre corridas y el orden secuencial de estrategias impiden una conclusión estadística con una sola repetición. La semilla registrada controla el generador de carga y `random` de Python; no fija explícitamente el recocido interno de `dimod`. Tampoco se registró la factibilidad de la muestra binaria, así que el resultado mide la asignación final despachada, no la calidad energética de cada solución QUBO.

Datos crudos: `results/dynamic_experiment_20261125_073104.csv`. Metadatos: `results/metadata_20261125_073104.json`. Gráfica: `results/dynamic_experiment_plot_20261125_073104.png`.

## Nota tras la prueba con C degradado

Al repetir la carga con C degradado, los 400 destinos de QUBO rápido coincidieron exactamente con los de esta corrida con A degradado. Por ello, el cambio en la proporción de tareas enviadas a A entre las fases de esta única corrida no demuestra adaptación a la degradación. La prueba de C y la brecha frente al óptimo del propio QUBO están en `FAST_SA_NODE_C_RATE30.md`.
