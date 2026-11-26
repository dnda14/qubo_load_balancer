# Ablación del término predictivo en el QUBO histórico

En cada brazo se usan 400 tareas, 14,5 peticiones/s, microventana de 50 ms, el CatBoost original y el recocido simulado histórico. Los nodos A, D y E se degradan por separado al 45 % del tiempo nominal. Se usan cinco bloques emparejados (semillas de carga 42–46); el orden de brazos y escenarios rota.

La variante **con `L_j=0`** sigue ejecutando CatBoost y mantiene el mismo término de penalización. Solo fija `L_j=0` en el QUBO conjunto de microlotes con al menos dos tareas. Los microlotes de una tarea usan la ruta individual histórica con ML en ambos brazos. Por ello el experimento mide el aporte de `L_j` al QUBO conjunto y no la necesidad total de ML en el sistema. Matemáticamente, se compara `sum_j[(L_j + sum_i W_ij x_ij)^2 - L_j^2]` con `sum_j(sum_i W_ij x_ij)^2`, manteniendo las restricciones.

Las cifras son media ± desviación estándar **entre los cinco bloques**. El contraste es descriptivo; las semillas no fijan necesariamente el generador interno de `dimod`. Las peticiones anteriores y posteriores se clasifican por su llegada programada, como en la tesis.

## Resultado principal: peticiones posteriores por llegada

| Nodo degradado | Jain efectivo con `L_j` | Jain efectivo con `L_j=0` | Δ con−cero | Bloques a favor de `L_j` | Servidor con/cero (ms) | Extremo a extremo con/cero (ms) |
|---|---:|---:|---:|---:|---:|---:|
| node-a | 0.8095 ± 0.0448 | 0.7370 ± 0.0671 | 0.0724 ± 0.0409 | 5/5 | 77.94 ± 5.97 / 78.13 ± 7.67 | 63903.40 ± 6992.34 / 63046.06 ± 7328.23 |
| node-d | 0.9145 ± 0.0472 | 0.7435 ± 0.0569 | 0.1710 ± 0.0408 | 5/5 | 88.00 ± 11.02 / 106.36 ± 26.03 | 61764.04 ± 8445.10 / 61459.52 ± 5133.62 |
| node-e | 0.7666 ± 0.1097 | 0.6808 ± 0.1003 | 0.0859 ± 0.0182 | 5/5 | 121.84 ± 19.57 / 133.37 ± 40.87 | 67228.22 ± 7911.86 / 64465.14 ± 5065.74 |

Un Δ positivo indica que incluir `L_j` mejora Jain; para latencias, un valor menor es favorable. `L_j` obtuvo mayor Jain efectivo en 15/15 parejas. Esta consistencia corresponde a los escenarios ensayados y no a una garantía general.

## Fases y costo de decisión

| Nodo | Jain previo nominal con/cero | Jain posterior por decisión efectivo con/cero | Espera previa con/cero (ms) | Decisión con/cero (ms) | Inferencia con/cero (ms) | Llegadas previas decididas tras drift con/cero |
|---|---:|---:|---:|---:|---:|---:|
| node-a | 0.9085 ± 0.0526 / 0.9034 ± 0.0760 | 0.8161 ± 0.0256 / 0.7598 ± 0.0517 | 62982.88 ± 6970.36 / 62123.82 ± 7287.68 | 773.47 ± 142.43 / 771.95 ± 153.80 | 7.35 ± 0.41 / 7.36 ± 0.51 | 714 / 713 |
| node-d | 0.9172 ± 0.0654 / 0.9034 ± 0.0760 | 0.9084 ± 0.0441 / 0.7427 ± 0.0506 | 60841.97 ± 8445.68 / 60524.39 ± 5103.78 | 760.73 ± 126.72 / 752.20 ± 149.77 | 7.41 ± 0.55 / 7.53 ± 0.98 | 710 / 711 |
| node-e | 0.9152 ± 0.0547 / 0.9034 ± 0.0760 | 0.7488 ± 0.0848 / 0.6704 ± 0.0736 | 66164.08 ± 7856.56 / 63466.15 ± 5111.27 | 860.47 ± 200.06 / 783.84 ± 120.98 | 8.09 ± 1.21 / 7.22 ± 0.51 | 713 / 713 |

## Detalle pareado

| Nodo | Bloque | Jain efectivo con `L_j` | Jain efectivo con `L_j=0` | Δ Jain | Jain nominal con/cero | Jain solo microlotes múltiples con/cero | Peticiones posteriores en microlotes múltiples con/cero |
|---|---:|---:|---:|---:|---:|---:|---:|
| node-a | 1 | 0.8342 | 0.8193 | +0.0150 | 0.8842/0.8635 | 0.6057/0.6184 | 147/147 |
| node-a | 2 | 0.8630 | 0.7687 | +0.0944 | 0.9166/0.8974 | 0.6042/0.5392 | 163/163 |
| node-a | 3 | 0.7464 | 0.6723 | +0.0742 | 0.9363/0.9365 | 0.5334/0.4832 | 164/164 |
| node-a | 4 | 0.7869 | 0.6634 | +0.1235 | 0.8998/0.9334 | 0.6108/0.5124 | 166/166 |
| node-a | 5 | 0.8168 | 0.7617 | +0.0551 | 0.8754/0.8698 | 0.5925/0.5445 | 132/132 |
| node-d | 1 | 0.8372 | 0.7032 | +0.1340 | 0.9438/0.8635 | 0.7205/0.6149 | 147/147 |
| node-d | 2 | 0.9336 | 0.7455 | +0.1881 | 0.9044/0.8974 | 0.8038/0.6472 | 163/163 |
| node-d | 3 | 0.9556 | 0.8329 | +0.1227 | 0.8994/0.9365 | 0.6946/0.7302 | 164/164 |
| node-d | 4 | 0.9424 | 0.7499 | +0.1925 | 0.9205/0.9334 | 0.8439/0.6789 | 166/166 |
| node-d | 5 | 0.9038 | 0.6860 | +0.2178 | 0.8952/0.8698 | 0.8698/0.6056 | 132/132 |
| node-e | 1 | 0.7009 | 0.6094 | +0.0915 | 0.9178/0.8635 | 0.7551/0.8020 | 147/147 |
| node-e | 2 | 0.6851 | 0.6105 | +0.0746 | 0.9339/0.8974 | 0.7552/0.8445 | 163/163 |
| node-e | 3 | 0.8517 | 0.7799 | +0.0717 | 0.9287/0.9365 | 0.7008/0.8001 | 164/164 |
| node-e | 4 | 0.9159 | 0.8006 | +0.1153 | 0.9242/0.9334 | 0.6953/0.8526 | 166/166 |
| node-e | 5 | 0.6795 | 0.6034 | +0.0761 | 0.9170/0.8698 | 0.7569/0.8244 | 132/132 |

## Comprobaciones e interpretación

La equidad se calculó como Jain del trabajo asignado dividido entre la capacidad efectiva de cada nodo. El cálculo se hace por corrida y luego se resume; no es Jain de promedios agregados.

La diferencia entre brazos incluye efectos de realimentación: las asignaciones cambian la telemetría posterior y, por tanto, las predicciones futuras. Se conserva el costo de inferencia en ambos brazos para aislar el papel de `L_j` en la formulación.

Las 1716 tareas de microlotes individuales de las 15 parejas tuvieron la misma asignación en 1716/1716 casos. Esto confirma que la ruta individual no produjo la diferencia observada en las asignaciones.

En E, Jain calculado solo sobre las tareas de microlotes múltiples es menor con `L_j` en los cinco bloques, aunque Jain del conjunto de peticiones posteriores mejora. Jain no se descompone en una suma por subconjuntos: el trabajo redistribuido en microlotes múltiples se combina con la carga de los individuales, cuyas asignaciones son iguales. No se demuestra una mejora de equilibrio dentro de cada microlote múltiple por separado.

La latencia completa media con `L_j` fue mayor en los tres escenarios, mientras que la latencia de servidor fue menor en D y E. El recocido histórico genera una cola considerable, visible en la espera antes de decidir.

La calidad del recocido no se comparó aquí con el óptimo exacto de cada QUBO. Con cinco bloques, estos resultados no establecen superioridad estadística general.
