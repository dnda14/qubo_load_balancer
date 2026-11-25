# Ablación 2 × 2 de la formulación QUBO con Tabu

5 repeticiones de 400 tareas a 30.0 peticiones/s. El nodo C se degrada de 0.65 a 0.26 CPU al 45% del tiempo programado. Las cuatro variantes comparten semillas, carga, ventana de 50 ms y solucionador Tabu. Cada una se ejecuta por separado con reinicio de contenedores.

La capacidad efectiva es una referencia oracular: procede de la cuota impuesta a Docker tras la degradación, no de una estimación disponible al balanceador. En las variantes con ML se conserva el vector de características original, incluida la capacidad nominal en `estimated_service_time`; solo cambia W_ij. Todos los microlotes, incluidos los de una tarea, usan la misma formulación en esta ablación. El ejecutor histórico resuelve las tareas solas con otro QUBO (argmin de predicción); por ello ML + nominal aquí es la formulación original del lote extendida a K=1, no una reproducción idéntica de aquella implementación.

| Variante | Jain efectivo post | Jain nominal post | Servidor post (ms) | Completa post (ms) | P95 completa (ms) | C: cuota de trabajo post |
|---|---:|---:|---:|---:|---:|---:|
| ML + nominal | 0.6296 ± 0.0145 | 0.5596 | 81.9 | 146.5 | 342.2 | 11.6% |
| Sin ML + nominal | 0.6687 ± 0.0153 | 0.6229 | 91.6 | 172.1 | 514.9 | 12.9% |
| ML + efectiva | 0.4781 ± 0.0197 | 0.4781 | 80.1 | 191.1 | 516.9 | 0.0% |
| Sin ML + efectiva | 0.5697 ± 0.0173 | 0.5626 | 76.7 | 151.3 | 394.7 | 0.3% |

| Cuota de trabajo posterior | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|
| Proporcional a capacidad efectiva | 33.8% | 27.0% | 8.8% | 16.9% | 13.5% |
| ML + nominal | 50.5% | 36.0% | 11.6% | 1.8% | 0.1% |
| Sin ML + nominal | 53.7% | 28.1% | 12.9% | 4.4% | 0.8% |
| ML + efectiva | 54.6% | 40.0% | 0.0% | 5.1% | 0.3% |
| Sin ML + efectiva | 57.3% | 30.5% | 0.3% | 10.0% | 1.8% |

Se registraron 3224 QUBO resueltos y 0 tareas con asignación one-hot inválida.

Jain se calcula por repetición con la suma de tamaños enviada a cada nodo, dividida por su capacidad, y después se promedia. La desviación indicada corresponde a las 5 repeticiones, no a un intervalo de confianza.

## Diferencias pareadas frente a ML + nominal

| Variante | Δ Jain efectivo | Δ servidor (ms) | Δ completa (ms) | Bloques con mayor Jain |
|---|---:|---:|---:|---:|
| Sin ML + nominal | +0.0392 | +9.6 | +25.6 | 5/5 |
| ML + efectiva | -0.1515 | -1.8 | +44.5 | 0/5 |
| Sin ML + efectiva | -0.0599 | -5.2 | +4.8 | 0/5 |

## Interpretación

En esta formulación, quitar el término ML elevó el Jain efectivo con capacidad nominal en las cinco semillas, a cambio de mayor latencia media. Introducir la cuota efectiva redujo el Jain: C recibió entre 0,0% y 0,3% del trabajo posterior, frente al 8,8% proporcional a su capacidad efectiva. A y B concentraron la mayor parte del trabajo. Este patrón indica que la función objetivo por microlote no representa bien la equidad acumulada; no demuestra que la información de capacidad ni ML sean inútiles en otra formulación.

Las cuatro variantes usaron la misma secuencia de tareas, fases y microlotes dentro de cada semilla. Son ejecuciones separadas y la telemetría observada puede variar. El orden de las cuatro variantes fue fijo en las cinco repeticiones. Las diferencias no deben interpretarse como efecto causal aislado sin revisar esa variación.

Datos: `results/dynamic_experiment_20261125_142914.csv`. Metadatos: `results/metadata_20261125_142914.json`. Resumen numérico: `QUBO_TABU_VARIANTS_NODE_C_RATE30.json`.
