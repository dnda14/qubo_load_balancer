# Tabú conjunto frente a voraz secuencial con carga pendiente

Cinco bloques de 400 tareas a **30 peticiones/s**, microlotes de 50 ms y degradación de node-e de 0.40 a 0.16 vCPU al 45 % de la duración nominal. Ambos brazos usan capacidad nominal, `L_j=0`, `α=1` y la misma función QUBO con `B_j`. El voraz procesa las tareas en orden de llegada dentro del mismo microlote y después despacha el lote; Tabú empieza en esa misma solución voraz y busca mejoras.

## A. Calidad sobre QUBO congelados

Cada QUBO registrado durante cualquiera de las dos políticas se resolvió fuera de línea con ambos algoritmos y se comparó con el óptimo factible mediante búsqueda exacta con poda. Este cálculo queda fuera de la latencia en vivo. Las cifras de esta tabla corresponden a microlotes de **dos o más tareas**; los de una tarea no permiten optimización conjunta.

| Origen del QUBO | Microlotes | Tabú mejora al voraz | Óptimos Tabú/voraz | Brecha media Tabú/voraz | Solver fuera de línea Tabú/voraz (ms) |
|---|---:|---:|---:|---:|---:|
| tabu | 614 | 419/614 | 613/614 / 195/614 | 0.0005% / 11.2179% | 0.590 / 0.022 |
| greedy | 614 | 438/614 | 613/614 / 176/614 | 0.0005% / 11.6933% | 0.592 / 0.023 |

Los QUBO de cada origen reflejan el estado generado por esa política. Dentro de cada fila, Tabú y voraz reciben exactamente los mismos coeficientes; comparar las filas entre sí mezcla estados distintos del sistema. El tiempo fuera de línea es solo del solucionador y puede variar con el equipo.

## B. Rendimiento en el balanceador

Jain se calcula por corrida sobre las peticiones posteriores dividiendo trabajo asignado por capacidad efectiva, y después se resume entre los cinco bloques. Δ es Tabú menos voraz. La latencia completa incluye cola, decisión y HTTP. El costo de decisión de la tabla suma las fases medidas con `perf_counter`; `decision_wall_ms` usa un reloj de menor resolución y puede redondear decisiones breves a cero.

| Brazo | Jain efectivo post | Jain nominal post | Servidor post (ms) | Completa post (ms) | P95 completa post (ms) | Decisión por microlote post (ms) | Solver post (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| tabu | 0.9117 ± 0.0438 | 0.8325 ± 0.0394 | 57.96 ± 6.25 | 91.46 ± 7.89 | 191.55 ± 22.13 | 1.621 ± 0.337 | 1.388 ± 0.329 |
| greedy | 0.8440 ± 0.0294 | 0.7840 ± 0.0210 | 57.34 ± 1.45 | 88.65 ± 3.11 | 173.98 ± 9.82 | 0.372 ± 0.011 | 0.144 ± 0.007 |

Diferencia pareada Tabú−voraz: Jain efectivo **0.0677 ± 0.0313** (5/5 bloques a favor de Tabú); servidor **0.62 ± 7.17 ms**; latencia completa **2.81 ± 8.64 ms**.

| Bloque | Jain Tabú | Jain voraz | Δ Jain | Servidor Tabú/voraz (ms) | Completa Tabú/voraz (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.8917 | 0.8349 | +0.0567 | 54.89/58.40 | 88.59/90.07 |
| 2 | 0.8725 | 0.8432 | +0.0292 | 57.52/55.78 | 89.79/85.65 |
| 3 | 0.9339 | 0.8219 | +0.1119 | 54.30/59.23 | 88.16/93.24 |
| 4 | 0.9779 | 0.8946 | +0.0833 | 68.87/56.23 | 105.30/88.20 |
| 5 | 0.8826 | 0.8256 | +0.0571 | 54.23/57.08 | 85.48/86.09 |

## Lectura

El análisis fuera de línea aísla la calidad matemática sobre coeficientes fijos. La ejecución real mide el efecto operativo completo: `B_j` evoluciona de manera distinta porque cada política envía tareas diferentes. Una brecha menor del QUBO no implica por sí sola más Jain o menor latencia. Con cinco bloques y un único nodo degradado, el resultado es descriptivo y no demuestra ventaja general.

Se verificaron 1612 QUBO y 400 respuestas por brazo y bloque. Error máximo de reconstrucción E2E: 0.000000 ms.
