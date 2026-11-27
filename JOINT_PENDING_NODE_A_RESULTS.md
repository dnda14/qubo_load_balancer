# Tabú conjunto frente a voraz secuencial con carga pendiente

Cinco bloques de 400 tareas a **30 peticiones/s**, microlotes de 50 ms y degradación de node-a de 1.00 a 0.40 vCPU al 45 % de la duración nominal. Ambos brazos usan capacidad nominal, `L_j=0`, `α=1` y la misma función QUBO con `B_j`. El voraz procesa las tareas en orden de llegada dentro del mismo microlote y después despacha el lote; Tabú empieza en esa misma solución voraz y busca mejoras.

## A. Calidad sobre QUBO congelados

Cada QUBO registrado durante cualquiera de las dos políticas se resolvió fuera de línea con ambos algoritmos y se comparó con el óptimo factible mediante búsqueda exacta con poda. Este cálculo queda fuera de la latencia en vivo. Las cifras de esta tabla corresponden a microlotes de **dos o más tareas**; los de una tarea no permiten optimización conjunta.

| Origen del QUBO | Microlotes | Tabú mejora al voraz | Óptimos Tabú/voraz | Brecha media Tabú/voraz | Solver fuera de línea Tabú/voraz (ms) |
|---|---:|---:|---:|---:|---:|
| tabu | 614 | 419/614 | 613/614 / 195/614 | 0.0005% / 10.5667% | 0.585 / 0.020 |
| greedy | 614 | 430/614 | 613/614 / 184/614 | 0.0005% / 11.0249% | 0.605 / 0.022 |

Los QUBO de cada origen reflejan el estado generado por esa política. Dentro de cada fila, Tabú y voraz reciben exactamente los mismos coeficientes; comparar las filas entre sí mezcla estados distintos del sistema. El tiempo fuera de línea es solo del solucionador y puede variar con el equipo.

## B. Rendimiento en el balanceador

Jain se calcula por corrida sobre las peticiones posteriores dividiendo trabajo asignado por capacidad efectiva, y después se resume entre los cinco bloques. Δ es Tabú menos voraz. La latencia completa incluye cola, decisión y HTTP. El costo de decisión de la tabla suma las fases medidas con `perf_counter`; `decision_wall_ms` usa un reloj de menor resolución y puede redondear decisiones breves a cero.

| Brazo | Jain efectivo post | Jain nominal post | Servidor post (ms) | Completa post (ms) | P95 completa post (ms) | Decisión por microlote post (ms) | Solver post (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| tabu | 0.8266 ± 0.0646 | 0.8948 ± 0.0201 | 82.33 ± 21.92 | 126.97 ± 34.57 | 383.60 ± 117.33 | 1.549 ± 0.311 | 1.295 ± 0.282 |
| greedy | 0.8033 ± 0.0224 | 0.8642 ± 0.0317 | 80.92 ± 5.97 | 123.75 ± 9.03 | 363.02 ± 50.98 | 0.390 ± 0.015 | 0.146 ± 0.005 |

Diferencia pareada Tabú−voraz: Jain efectivo **0.0233 ± 0.0498** (3/5 bloques a favor de Tabú); servidor **1.41 ± 20.01 ms**; latencia completa **3.23 ± 28.18 ms**.

| Bloque | Jain Tabú | Jain voraz | Δ Jain | Servidor Tabú/voraz (ms) | Completa Tabú/voraz (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.7957 | 0.8161 | -0.0203 | 74.31/89.24 | 111.72/130.07 |
| 2 | 0.8005 | 0.7796 | +0.0209 | 74.25/76.02 | 114.51/117.47 |
| 3 | 0.9250 | 0.8240 | +0.1009 | 121.37/85.22 | 188.57/135.95 |
| 4 | 0.8536 | 0.8185 | +0.0350 | 72.45/77.59 | 113.59/120.99 |
| 5 | 0.7585 | 0.7783 | -0.0198 | 69.27/76.51 | 106.47/114.25 |

## Lectura

El análisis fuera de línea aísla la calidad matemática sobre coeficientes fijos. La ejecución real mide el efecto operativo completo: `B_j` evoluciona de manera distinta porque cada política envía tareas diferentes. Una brecha menor del QUBO no implica por sí sola más Jain o menor latencia. Con cinco bloques y un único nodo degradado, el resultado es descriptivo y no demuestra ventaja general.

Se verificaron 1612 QUBO y 400 respuestas por brazo y bloque. Error máximo de reconstrucción E2E: 0.000000 ms.
