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

Entrenamiento: 2250 observaciones del conjunto histórico (1500 normales y 750 con A degradado). El archivo histórico no guarda el nodo ni la fase de cada fila. Objetivo: latencia real dentro del servidor, en ms.
Validación: 600 observaciones válidas, semilla 1042, 0 fallos. Prueba final: 600 observaciones válidas, semilla 2042, 0 fallos. Ambas corridas tienen 400 tareas normales y 200 degradadas solicitadas, a 14.5 peticiones/s, y reinician los cinco contenedores antes de comenzar. Nodos y fases se registran solo como metadatos de evaluación.
Las corridas son independientes, aunque comparten el mismo equipo físico; sus tiempos exactos pueden variar entre ejecuciones.
Se fijaron iteraciones=400, profundidad=6, aprendizaje=0.08, RMSE y semilla=42. No se ajustaron hiperparámetros ni se usó la prueba final para seleccionar características.
La selección minimiza la RMSE de validación con peso igual para las fases normal y degradada: sqrt((RMSE_normal² + RMSE_degradado²)/2). En caso de empate, se usa MAE global.

## Validación: selección

| Grupo | n | MAE (ms) | RMSE (ms) | RMSE normal | RMSE degradado | RMSE equilibrado | Inferencia por predicción (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 600 | 37.83 | 54.63 | 56.17 | 51.40 | 53.84 | 0.72 |
| G1 | 600 | 40.86 | 55.49 | 55.86 | 54.74 | 55.30 | 0.69 |
| G2 | 600 | 36.95 | 52.83 | 50.88 | 56.53 | 53.78 | 0.73 |
| G3 | 600 | 38.56 | 52.98 | 52.86 | 53.23 | 53.04 | 0.69 |
| G4 | 600 | 37.39 | 53.51 | 53.38 | 53.75 | 53.57 | 0.68 |
| G5 | 600 | 37.35 | 52.97 | 52.89 | 53.13 | 53.01 | 0.74 |
| G6 | 600 | 38.06 | 54.63 | 56.38 | 50.95 | 53.73 | 0.72 |

**Grupo seleccionado: G5**. Esta decisión se tomó antes de recolectar y evaluar la prueba final.

## Prueba final: grupo seleccionado frente al original

| Grupo | n | MAE (ms) | RMSE (ms) | RMSE normal | RMSE degradado | RMSE equilibrado | Inferencia por predicción (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 600 | 35.22 | 50.96 | 48.49 | 55.57 | 52.15 | 0.95 |
| G5 | 600 | 35.70 | 50.22 | 46.82 | 56.40 | 51.84 | 0.95 |

### Error por fase

| Grupo | Fase | n | MAE (ms) | RMSE (ms) |
|---|---|---:|---:|---:|
| Original | normal | 400 | 33.89 | 48.49 |
| Original | degraded | 200 | 37.87 | 55.57 |
| G5 | normal | 400 | 33.85 | 46.82 |
| G5 | degraded | 200 | 39.39 | 56.40 |

### Error por nodo

| Grupo | Nodo | n | MAE (ms) | RMSE (ms) |
|---|---|---:|---:|---:|
| Original | node-a | 169 | 34.62 | 51.24 |
| Original | node-b | 146 | 24.79 | 34.83 |
| Original | node-c | 129 | 38.03 | 52.71 |
| Original | node-d | 96 | 39.50 | 54.38 |
| Original | node-e | 60 | 49.34 | 70.14 |
| G5 | node-a | 169 | 36.12 | 50.38 |
| G5 | node-b | 146 | 24.42 | 32.84 |
| G5 | node-c | 129 | 37.41 | 48.65 |
| G5 | node-d | 96 | 40.92 | 54.97 |
| G5 | node-e | 60 | 49.91 | 74.33 |

## Interpretación

En validación, G5 obtuvo una RMSE equilibrada de 53,01 ms y G3 de 53,04 ms. La ventaja de **0,03 ms** es demasiado pequeña para considerar concluyente la selección de G5.

Si se prioriza exclusivamente el drift, G6 tuvo la menor RMSE de validación en la fase degradada (50,95 ms), frente a 53,13 ms de G5. También tuvo mayor error en la fase normal. La prueba final se reservó para el ganador del criterio equilibrado; no permite concluir si G6 generalizaría mejor durante la degradación.

En la prueba final, G5 tuvo menor RMSE global que el vector original (50,22 frente a 50,96 ms), pero mayor MAE (35,70 frente a 35,22 ms). Durante la degradación también tuvo mayor RMSE (56,40 frente a 55,57 ms) y MAE (39,39 frente a 37,87 ms). Por tanto, este experimento no demuestra una mejora consistente durante el drift ni justifica sustituir el modelo principal todavía.

El tiempo de inferencia es el promedio de predicciones individuales sobre hasta 200 filas de cada conjunto, medido en este equipo. No incluye lectura de telemetría ni construcción de QUBO. Una mejora predictiva no demuestra por sí sola una mejora en Jain o latencia del balanceador: eso requiere otra comparación de estrategias.

Datos y resultados detallados: `results/feature_groups_20261124_223327/`.
