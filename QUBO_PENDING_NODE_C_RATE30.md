# Ablación 2 × 2 de carga pendiente en QUBO con Tabu

5 repeticiones de 400 tareas a 30.0 peticiones/s. El nodo C se degrada de 0.65 a 0.26 CPU al 45% del tiempo programado. Las cuatro variantes comparten semillas, carga, ventana de 50 ms y solucionador Tabu. Cada una se ejecuta por separado con reinicio de contenedores.

Se fijó α=1 antes de ver los resultados. B_j suma los tamaños de tareas asignadas que aún no terminaron, divididos por el tamaño medio del microlote actual y la capacidad nominal del nodo; se multiplica por 10 para tener la escala de W_ij. El trabajo se retira al finalizar la petición HTTP, también si falla. No se usa la cuota efectiva de CPU como entrada del QUBO. Todos los microlotes, incluidos los de una tarea, usan la misma formulación en esta ablación. El ejecutor histórico resuelve las tareas solas con otro QUBO (argmin de predicción); por ello ML sin B aquí es la formulación original del lote extendida a K=1, no una reproducción idéntica de aquella implementación.

| Variante | Jain efectivo post | Jain nominal post | Servidor post (ms) | Completa post (ms) | P95 completa (ms) | C: cuota de trabajo post |
|---|---:|---:|---:|---:|---:|---:|
| ML, sin B | 0.6263 ± 0.0154 | 0.5615 | 90.4 | 165.1 | 416.3 | 12.1% |
| Sin ML, sin B | 0.6687 ± 0.0153 | 0.6229 | 97.9 | 189.9 | 681.8 | 12.9% |
| ML + B | 0.7672 ± 0.0383 | 0.7380 | 71.1 | 115.1 | 245.8 | 12.6% |
| Sin ML + B | 0.8604 ± 0.0395 | 0.8541 | 66.7 | 102.9 | 222.6 | 12.6% |

| Cuota de trabajo posterior | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|
| Proporcional a capacidad efectiva | 33.8% | 27.0% | 8.8% | 16.9% | 13.5% |
| ML, sin B | 53.1% | 32.5% | 12.1% | 2.1% | 0.1% |
| Sin ML, sin B | 53.7% | 28.1% | 12.9% | 4.4% | 0.8% |
| ML + B | 44.5% | 32.3% | 12.6% | 8.8% | 1.8% |
| Sin ML + B | 41.4% | 29.6% | 12.6% | 11.4% | 5.1% |

Se registraron 3224 QUBO resueltos y 0 tareas con asignación one-hot inválida.

Jain se calcula por repetición con la suma de tamaños enviada a cada nodo, dividida por su capacidad, y después se promedia. La desviación indicada corresponde a las 5 repeticiones, no a un intervalo de confianza.

## Diferencias pareadas frente a ML, sin B

| Variante | Δ Jain efectivo | Δ servidor (ms) | Δ completa (ms) | Bloques con mayor Jain |
|---|---:|---:|---:|---:|
| Sin ML, sin B | +0.0424 | +7.5 | +24.8 | 5/5 |
| ML + B | +0.1409 | -19.4 | -50.0 | 5/5 |
| Sin ML + B | +0.2341 | -23.7 | -62.2 | 5/5 |

## Efectos pareados de B y de ML

Cada diferencia es primera variante menos segunda variante, calculada dentro de cada semilla y luego promediada.

| Comparación | Δ Jain efectivo | Δ servidor (ms) | Δ completa (ms) | Semillas con mayor Jain |
|---|---:|---:|---:|---:|
| Efecto de B con ML | +0.1409 | -19.4 | -50.0 | 5/5 |
| Efecto de B sin ML | +0.1917 | -31.2 | -87.0 | 5/5 |
| Sin ML frente a ML, con B | +0.0932 | -4.3 | -12.1 | 5/5 |

## Solapamiento descriptivo entre L y B

Se usa una observación por microlote posterior, por nodo, en la variante ML + B. La correlación temporal dentro de cada nodo ayuda a detectar redundancia, pero no prueba independencia causal ni predictiva.

| Nodo | B > 0 en microlotes post | B medio | Correlación de Pearson L–B |
|---|---:|---:|---:|
| node-a | 92.0% | 15.02 | 0.204 |
| node-b | 85.9% | 9.98 | 0.137 |
| node-c | 73.2% | 10.12 | 0.170 |
| node-d | 27.8% | 2.26 | 0.058 |
| node-e | 1.4% | 0.21 | 0.097 |

## Calidad de las soluciones Tabu

El óptimo factible de cada QUBO guardado se obtuvo enumerando las asignaciones de hasta siete tareas a cinco nodos. La brecha se calcula tras retirar la penalización one-hot, constante para asignaciones válidas.

| Variante | QUBO exactamente óptimos | Brecha relativa media |
|---|---:|---:|
| ML, sin B | 803/806 | 0.0003% |
| Sin ML, sin B | 805/806 | 0.0003% |
| ML + B | 802/806 | 0.0005% |
| Sin ML + B | 804/806 | 0.0004% |

## Lectura de este escenario

Con α=1, incorporar B elevó el Jain efectivo en 5/5 semillas con ML y en 5/5 sin ML. En ambos casos la latencia completa media también disminuyó. Sin ML + B superó a ML + B en Jain en 5/5 semillas, lo que cuestiona la escala o utilidad del término L_j actual en esta configuración; no implica que ML sea inútil en otras formulaciones o escenarios. Las correlaciones L–B observadas fueron bajas, pero correlación baja por sí sola no demuestra que sus efectos predictivos sean independientes. Jain todavía está por debajo de 1 y D/E reciben menos trabajo que su cuota proporcional efectiva. Esta ablación usa un solo nodo degradado y una sola tasa; no permite afirmar superioridad general frente a WRR u otros métodos.

Las cuatro variantes usaron la misma secuencia de tareas, fases y microlotes dentro de cada semilla. Son ejecuciones separadas y la telemetría observada puede variar. El orden de las variantes rotó entre repeticiones. Cinco repeticiones permiten observar consistencia, pero no establecen por sí solas que una diferencia pequeña sea estadísticamente concluyente.

Datos: `results/dynamic_experiment_20261126_051619.csv`. Metadatos: `results/metadata_20261126_051619.json`. Resumen numérico: `QUBO_PENDING_NODE_C_RATE30.json`. Brechas QUBO: `results/qubo_gap_pending_20261126_051619.json`.
