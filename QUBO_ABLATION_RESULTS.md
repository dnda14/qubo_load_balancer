# Ablación de la interacción entre tareas del QUBO

Diseño: tres nodos degradados, cinco bloques emparejados por nodo,
400 peticiones por variante y bloque, 14.5 peticiones/s, cambio al 45 %
del tiempo nominal. Ambas variantes usan CatBoost, la misma ventana
de 50 ms, el mismo recocido y sus semillas. Solo cambia el término
cuadrático entre tareas distintas asignadas al mismo nodo.

Se usa la fase según la llegada programada. Jain se calcula por corrida
y después se promedia. Los percentiles se calculan por corrida.
Las diferencias son conjunta menos sin interacción y se describen
sin inferencia confirmatoria.

| Nodo | Jain efectivo conjunto | Jain efectivo sin interacción | Diferencia pareada | Bloques favorables | Servidor conjunto / control (ms) | Extremo a extremo conjunto / control (s) |
|---|---:|---:|---:|---:|---:|---:|
| node-a | 0.7903 | 0.8245 | -0.0342 ± 0.0549 | 1/5 | 72.00 / 75.73 | 60.03 / 44.86 |
| node-d | 0.9197 | 0.8467 | +0.0730 ± 0.0455 | 5/5 | 74.81 / 85.21 | 59.76 / 44.73 |
| node-e | 0.7595 | 0.7359 | +0.0236 ± 0.0226 | 4/5 | 97.61 / 105.37 | 59.00 / 43.47 |

## node-a

| Bloque | Jain conjunto | Jain sin interacción | Diferencia |
|---:|---:|---:|---:|
| 1 | 0.8526 | 0.8821 | -0.0294 |
| 2 | 0.8488 | 0.7977 | +0.0511 |
| 3 | 0.7460 | 0.7874 | -0.0413 |
| 4 | 0.7047 | 0.8057 | -0.1011 |
| 5 | 0.7993 | 0.8495 | -0.0502 |

Jain efectivo entre tareas de sub-lotes múltiples: 0.5780 frente a 0.6995.
Pares del mismo sub-lote enviados al mismo nodo: 8.6 % frente a 17.7 %.


## node-d

| Bloque | Jain conjunto | Jain sin interacción | Diferencia |
|---:|---:|---:|---:|
| 1 | 0.8951 | 0.8024 | +0.0927 |
| 2 | 0.9141 | 0.8303 | +0.0838 |
| 3 | 0.9543 | 0.9262 | +0.0281 |
| 4 | 0.9121 | 0.8852 | +0.0270 |
| 5 | 0.9230 | 0.7895 | +0.1335 |

Jain efectivo entre tareas de sub-lotes múltiples: 0.8257 frente a 0.9429.
Pares del mismo sub-lote enviados al mismo nodo: 13.1 % frente a 14.8 %.


## node-e

| Bloque | Jain conjunto | Jain sin interacción | Diferencia |
|---:|---:|---:|---:|
| 1 | 0.6972 | 0.6809 | +0.0162 |
| 2 | 0.6653 | 0.6733 | -0.0080 |
| 3 | 0.8570 | 0.8297 | +0.0273 |
| 4 | 0.8919 | 0.8374 | +0.0545 |
| 5 | 0.6863 | 0.6581 | +0.0282 |

Jain efectivo entre tareas de sub-lotes múltiples: 0.7370 frente a 0.8049.
Pares del mismo sub-lote enviados al mismo nodo: 11.6 % frente a 20.8 %.

## Límites

Cinco bloques por nodo y una sola tasa/instante de degradación.
El recocido simulado introduce variación; la semilla se fijó para
cada pareja, pero la dinámica del clúster puede diferir después
de la primera asignación. Esta ablación atribuye diferencias al
término de interacción dentro de esta implementación, no a toda
formulación QUBO ni al recocido cuántico.
