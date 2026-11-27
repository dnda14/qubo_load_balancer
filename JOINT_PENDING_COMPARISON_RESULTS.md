# Tabú conjunto frente a voraz secuencial con carga pendiente

Cinco bloques de 400 tareas a **30 peticiones/s**, microlotes de 50 ms y degradación de C de 0,65 a 0,26 vCPU al 45 % de la duración nominal. Ambos brazos usan capacidad nominal, `L_j=0`, `α=1` y la misma función QUBO con `B_j`. El voraz procesa las tareas en orden de llegada dentro del mismo microlote y después despacha el lote; Tabú empieza en esa misma solución voraz y busca mejoras.

## A. Calidad sobre QUBO congelados

Cada QUBO registrado durante cualquiera de las dos políticas se resolvió fuera de línea con ambos algoritmos y se comparó con el óptimo factible mediante búsqueda exacta con poda. Este cálculo queda fuera de la latencia en vivo. Las cifras de esta tabla corresponden a microlotes de **dos o más tareas**; los de una tarea no permiten optimización conjunta.

| Origen del QUBO | Microlotes | Tabú mejora al voraz | Óptimos Tabú/voraz | Brecha media Tabú/voraz | Solver fuera de línea Tabú/voraz (ms) |
|---|---:|---:|---:|---:|---:|
| tabu | 614 | 414/614 | 611/614 / 200/614 | 0.0016% / 10.5979% | 0.587 / 0.021 |
| greedy | 614 | 428/614 | 613/614 / 186/614 | 0.0005% / 10.6972% | 0.620 / 0.022 |

Los QUBO de cada origen reflejan el estado generado por esa política. Dentro de cada fila, Tabú y voraz reciben exactamente los mismos coeficientes; comparar las filas entre sí mezcla estados distintos del sistema. El tiempo fuera de línea es solo del solucionador y puede variar con el equipo.

## B. Rendimiento en el balanceador

Jain se calcula por corrida sobre las peticiones posteriores dividiendo trabajo asignado por capacidad efectiva, y después se resume entre los cinco bloques. Δ es Tabú menos voraz. La latencia completa incluye cola, decisión y HTTP. El costo de decisión de la tabla suma las fases medidas con `perf_counter`; `decision_wall_ms` usa un reloj de menor resolución y puede redondear decisiones breves a cero.

| Brazo | Jain efectivo post | Jain nominal post | Servidor post (ms) | Completa post (ms) | P95 completa post (ms) | Decisión por microlote post (ms) | Solver post (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| tabu | 0.8521 ± 0.0277 | 0.8272 ± 0.0283 | 66.27 ± 5.93 | 105.22 ± 7.76 | 219.50 ± 22.51 | 1.570 ± 0.175 | 1.290 ± 0.166 |
| greedy | 0.8161 ± 0.0258 | 0.7900 ± 0.0228 | 69.87 ± 3.33 | 108.55 ± 5.12 | 239.47 ± 14.36 | 0.444 ± 0.017 | 0.164 ± 0.008 |

Diferencia pareada Tabú−voraz: Jain efectivo **0.0360 ± 0.0217** (5/5 bloques a favor de Tabú); servidor **-3.60 ± 8.40 ms**; latencia completa **-3.33 ± 10.91 ms**.

| Bloque | Jain Tabú | Jain voraz | Δ Jain | Servidor Tabú/voraz (ms) | Completa Tabú/voraz (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.8502 | 0.8180 | +0.0322 | 66.16/71.34 | 104.50/109.87 |
| 2 | 0.8340 | 0.8204 | +0.0136 | 67.52/71.69 | 105.18/109.40 |
| 3 | 0.8747 | 0.8025 | +0.0722 | 64.31/72.56 | 105.97/115.16 |
| 4 | 0.8842 | 0.8546 | +0.0296 | 74.89/64.27 | 116.17/101.00 |
| 5 | 0.8173 | 0.7850 | +0.0323 | 58.46/69.49 | 94.26/107.31 |

## Lectura

La evaluación A aísla la calidad matemática sobre coeficientes fijos. La B mide el efecto operativo completo: `B_j` evoluciona de manera distinta porque cada política envía tareas diferentes. Una brecha menor del QUBO no implica por sí sola más Jain o menor latencia. Con cinco bloques y un único nodo degradado, el resultado es descriptivo y no demuestra ventaja general.

Se verificaron 1612 QUBO y 400 respuestas por brazo y bloque. Error máximo de reconstrucción E2E: 0.000000 ms.
