# Transferencia de predictores entre tasas de llegada

Se comparan dos modelos CatBoost de ocho entradas entrenados con el mismo procedimiento, 2250 observaciones y las mismas cuotas nominales de los cinco nodos. Se mantuvo la configuración experimental y se varió la tasa de llegada de entrenamiento: 14,5 o 30 peticiones/s. Las corridas se realizaron en momentos distintos y pueden haber tenido variaciones del estado del equipo anfitrión. El modelo anterior de `data/` se entrenó a 11 peticiones/s y no participa en esta comparación.

## Protocolo

Cada modelo predice, sin reentrenamiento, las observaciones de dos corridas independientes de prueba por tasa. Cada corrida tiene 400 peticiones normales y 200 con A degradado a 0,40 CPU. Las semillas 10042 y 20042 no se usaron para entrenar; las fases degradadas usan 11042 y 21042. Se reiniciaron los contenedores entre corridas. Para cada semilla, ambos conjuntos de prueba tienen los mismos tamaños de tarea y destinos asignados aleatoriamente; la tasa de llegada modifica los tiempos de llegada y el estado observado.
La variable objetivo es la latencia real dentro del servidor, no la latencia completa del cliente. Las métricas son descriptivas de estas dos corridas por tasa; sus observaciones sucesivas comparten historial y no se tratan como 1200 réplicas independientes.

## Matriz de transferencia

| Entrenamiento (req/s) | Prueba (req/s) | n | MAE (ms) | RMSE (ms) | RMSE normal | RMSE degradada |
|---:|---:|---:|---:|---:|---:|---:|
| 14.5 | 14.5 | 1200 | 24.01 | 47.86 | 32.32 | 69.16 |
| 14.5 | 30 | 1200 | 39.47 | 68.36 | 53.20 | 91.44 |
| 30 | 14.5 | 1200 | 28.14 | 52.69 | 35.09 | 76.60 |
| 30 | 30 | 1200 | 40.98 | 72.71 | 51.12 | 103.12 |

## Comparación por corrida

| Prueba (req/s) | Semilla | Modelo 14,5: RMSE (ms) | Modelo 30: RMSE (ms) |
|---:|---:|---:|---:|
| 14.5 | 10042 | 47.04 | 54.29 |
| 14.5 | 20042 | 48.67 | 51.05 |
| 30 | 10042 | 61.16 | 70.26 |
| 30 | 20042 | 74.88 | 75.08 |

## Error por fase y nodo

| Prueba (req/s) | Modelo (req/s) | Grupo | n | MAE (ms) | RMSE (ms) |
|---:|---:|---|---:|---:|---:|
| 14.5 | 14.5 | normal | 800 | 17.71 | 32.32 |
| 14.5 | 14.5 | degraded | 400 | 36.61 | 69.16 |
| 14.5 | 14.5 | node-a | 336 | 30.99 | 68.16 |
| 14.5 | 14.5 | node-b | 276 | 15.98 | 28.10 |
| 14.5 | 14.5 | node-c | 252 | 19.43 | 34.31 |
| 14.5 | 14.5 | node-d | 179 | 26.92 | 44.63 |
| 14.5 | 14.5 | node-e | 157 | 27.24 | 44.93 |
| 14.5 | 30 | normal | 800 | 20.74 | 35.09 |
| 14.5 | 30 | degraded | 400 | 42.95 | 76.60 |
| 14.5 | 30 | node-a | 336 | 34.71 | 76.02 |
| 14.5 | 30 | node-b | 276 | 16.89 | 28.56 |
| 14.5 | 30 | node-c | 252 | 22.07 | 34.97 |
| 14.5 | 30 | node-d | 179 | 31.38 | 45.85 |
| 14.5 | 30 | node-e | 157 | 39.91 | 55.32 |
| 30 | 14.5 | normal | 800 | 31.96 | 53.20 |
| 30 | 14.5 | degraded | 400 | 54.49 | 91.44 |
| 30 | 14.5 | node-a | 336 | 47.53 | 91.54 |
| 30 | 14.5 | node-b | 276 | 35.00 | 58.57 |
| 30 | 14.5 | node-c | 252 | 31.19 | 45.00 |
| 30 | 14.5 | node-d | 179 | 36.50 | 53.63 |
| 30 | 14.5 | node-e | 157 | 46.76 | 72.29 |
| 30 | 30 | normal | 800 | 31.69 | 51.12 |
| 30 | 30 | degraded | 400 | 59.57 | 103.12 |
| 30 | 30 | node-a | 336 | 53.08 | 105.96 |
| 30 | 30 | node-b | 276 | 31.10 | 51.56 |
| 30 | 30 | node-c | 252 | 30.51 | 43.47 |
| 30 | 30 | node-d | 179 | 39.45 | 54.07 |
| 30 | 30 | node-e | 157 | 51.02 | 73.08 |

## Lectura

En prueba a 14,5 req/s, la RMSE del modelo entrenado a 30 menos la del modelo entrenado a 14,5 es 4.83 ms. En prueba a 30 req/s, esa diferencia es 4.35 ms. Un valor positivo favorece al modelo de 14,5; uno negativo, al de 30.
A 30 req/s, el modelo de 30 tiene menor RMSE en fase normal (51.12 frente a 53.20 ms), mientras que el de 14,5 tiene menor RMSE con A degradado (91.44 frente a 103.12 ms). En la corrida 20042 a 30 req/s, los errores globales casi empatan (74.88 frente a 75.08 ms).
En estas pruebas, el modelo de 14,5 se transfirió a 30 sin una pérdida frente al modelo entrenado a 30 en el RMSE global, aunque ambos cometieron más error absoluto a 30 que a 14,5. La transferencia inversa sí aumentó el RMSE frente al modelo entrenado a 14,5. Dos corridas por tasa no bastan para afirmar significación estadística ni que el resultado se mantenga bajo otras cargas; 'adecuado' requiere un umbral de error definido para el uso previsto.
Esta es una comparación de predicción, no de asignación QUBO. Se requiere una corrida del balanceador para saber si una diferencia de error produce cambios en Jain o latencia completa.

Datos y resultados numéricos: `results/cross_rate_holdouts_14_5/` y `results/feature_groups_rate30_20261125_053930/`.
