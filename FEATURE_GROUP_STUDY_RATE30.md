# Selección de características para CatBoost

Comparación exploratoria de seis grupos y el vector original de ocho entradas.
Los grupos candidatos excluyen `node_utilization`, que es exactamente `active_requests / 8`. El modelo original se reentrenó con el mismo conjunto y los mismos hiperparámetros para una comparación controlada; no se usa aquí el modelo desplegado con parada en validación.

## Grupos conceptuales

| Grupo conceptual | Características disponibles | Función |
|---|---|---|
| Carga de trabajo | `task_size` | Tamaño de la tarea. |
| Capacidad del nodo | `estimated_service_time` | Trabajo dividido por capacidad nominal; no es tiempo medido. |
| Congestión | `active_requests`; originalmente `node_utilization` | Solicitudes activas. La segunda variable es redundante y se excluye de G1–G6. |
| Historial | `avg_recent_latency_ms` | Rendimiento reciente del nodo. |
| Tendencia temporal | `delta_active_requests`, `delta_avg_latency_ms` | Cambios entre consultas de estado. |
| Calidad de información | `staleness_ms` | Tiempo desde la última actualización del estado. |

## Grupos comparados

| Grupo | Concepto | Características |
|---|---|---|
| Original | Ocho entradas originales, incluida node_utilization redundante | `task_size`, `active_requests`, `avg_recent_latency_ms`, `delta_active_requests`, `delta_avg_latency_ms`, `estimated_service_time`, `staleness_ms`, `node_utilization` |
| G1 | Base estática: tamaño y trabajo/capacidad nominal | `task_size`, `estimated_service_time` |
| G2 | Base + congestión: solicitudes activas | `task_size`, `estimated_service_time`, `active_requests` |
| G3 | Base + historial: latencia reciente | `task_size`, `estimated_service_time`, `avg_recent_latency_ms` |
| G4 | Estado combinado: congestión e historial | `task_size`, `estimated_service_time`, `active_requests`, `avg_recent_latency_ms` |
| G5 | Estado + tendencias: ambos deltas | `task_size`, `estimated_service_time`, `active_requests`, `avg_recent_latency_ms`, `delta_active_requests`, `delta_avg_latency_ms` |
| G6 | Modelo completo depurado: G5 + antigüedad del estado | `task_size`, `estimated_service_time`, `active_requests`, `avg_recent_latency_ms`, `delta_active_requests`, `delta_avg_latency_ms`, `staleness_ms` |

## Datos y protocolo

Entrenamiento: 2250 observaciones de `data/rate30/training_data.json` a 30.0 peticiones/s (1500 normales y 750 con A degradado). El archivo no guarda el nodo ni la fase de cada fila. Objetivo: latencia real dentro del servidor, en ms.
Validación: 600 observaciones válidas, semilla 10042, 0 fallos. Prueba final: 600 observaciones válidas, semilla 20042, 0 fallos. Ambas corridas tienen 400 tareas normales y 200 degradadas solicitadas, a 30.0 peticiones/s, y reinician los cinco contenedores antes de comenzar. Nodos y fases se registran solo como metadatos de evaluación.
Las corridas son independientes, aunque comparten el mismo equipo físico; sus tiempos exactos pueden variar entre ejecuciones.
Se fijaron iteraciones=400, profundidad=6, aprendizaje=0.08, RMSE y semilla=42. No se ajustaron hiperparámetros ni se usó la prueba final para seleccionar características.
La selección minimiza la RMSE de validación con peso igual para las fases normal y degradada: sqrt((RMSE_normal² + RMSE_degradado²)/2). En caso de empate, se usa MAE global.

## Validación: selección

| Grupo | n | MAE (ms) | RMSE (ms) | RMSE normal | RMSE degradado | RMSE equilibrado | Inferencia por predicción (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 600 | 37.45 | 69.15 | 43.99 | 102.34 | 78.77 | 0.86 |
| G1 | 600 | 51.37 | 88.96 | 74.76 | 112.10 | 95.28 | 0.73 |
| G2 | 600 | 43.46 | 78.34 | 59.36 | 106.60 | 86.28 | 0.78 |
| G3 | 600 | 42.38 | 76.15 | 50.04 | 111.29 | 86.29 | 0.73 |
| G4 | 600 | 39.58 | 72.74 | 46.81 | 107.19 | 82.71 | 0.74 |
| G5 | 600 | 39.77 | 74.47 | 44.83 | 112.33 | 85.52 | 0.77 |
| G6 | 600 | 37.85 | 69.76 | 42.70 | 104.66 | 79.93 | 0.74 |

**Mejor grupo depurado: G6. Ganador general de validación: vector original.** Ambas decisiones se tomaron antes de la prueba final.

## Prueba final: mejor grupo depurado frente al original

| Grupo | n | MAE (ms) | RMSE (ms) | RMSE normal | RMSE degradado | RMSE equilibrado | Inferencia por predicción (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 600 | 42.67 | 73.22 | 59.26 | 95.19 | 79.28 | 0.88 |
| G6 | 600 | 43.41 | 75.04 | 58.54 | 100.20 | 82.06 | 0.91 |

### Error por fase

| Grupo | Fase | n | MAE (ms) | RMSE (ms) |
|---|---|---:|---:|---:|
| Original | normal | 400 | 37.24 | 59.26 |
| Original | degraded | 200 | 53.54 | 95.19 |
| G6 | normal | 400 | 36.54 | 58.54 |
| G6 | degraded | 200 | 57.15 | 100.20 |

### Error por nodo

| Grupo | Nodo | n | MAE (ms) | RMSE (ms) |
|---|---|---:|---:|---:|
| Original | node-a | 185 | 48.93 | 94.85 |
| Original | node-b | 119 | 35.78 | 58.14 |
| Original | node-c | 124 | 34.62 | 47.25 |
| Original | node-d | 92 | 37.19 | 53.87 |
| Original | node-e | 80 | 57.22 | 87.04 |
| G6 | node-a | 185 | 51.81 | 99.43 |
| G6 | node-b | 119 | 35.38 | 58.05 |
| G6 | node-c | 124 | 35.09 | 48.60 |
| G6 | node-d | 92 | 37.62 | 53.28 |
| G6 | node-e | 80 | 55.45 | 86.19 |

## Interpretación

En validación, el vector original obtuvo RMSE equilibrada de 78,77 ms. G6 fue el mejor de los grupos depurados con 79,93 ms; G4 le siguió con 82,71 ms. El vector original también obtuvo el menor error en la fase degradada de validación (102,34 ms, frente a 104,66 ms de G6).

En la prueba final, el original volvió a superar a G6: RMSE global de 73,22 frente a 75,04 ms y MAE de 42,67 frente a 43,41 ms. Durante la degradación, la diferencia de RMSE fue 95,19 frente a 100,20 ms. **A 30 peticiones/s, esta prueba favorece conservar el vector original de ocho entradas.** Una sola prueba final no establece superioridad estadística ni demuestra que la variable redundante sea causalmente útil; retirar esa variable puede alterar cómo los árboles reparten sus divisiones y requiere validación adicional.

El tiempo de inferencia es el promedio de predicciones individuales sobre hasta 200 filas de cada conjunto, medido en este equipo. No incluye lectura de telemetría ni construcción de QUBO. Una mejora predictiva no demuestra por sí sola una mejora en Jain o latencia del balanceador: eso requiere otra comparación de estrategias.

Datos y resultados detallados: `results/feature_groups_rate30_20261125_053930/`.
