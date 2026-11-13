# Degradación de un nodo pequeño

Se comparó la degradación de `node-e` (0.4 → 0.16 vCPU) con el barrido previo de `node-a` (1.0 → 0.4 vCPU). En ambos casos la pérdida relativa fue del 60 %, ocurrió al 45 % del tiempo nominal (12.41 s), y se usaron 400 peticiones por estrategia, 14.5 peticiones/s, las mismas cinco semillas de tareas y llegadas (42–46) y las mismas cinco semillas de recocido (42000–42004). Se evaluaron RR, WRR, ML-Argmin y ML-QUBO. Los modelos y la formulación de QUBO permanecieron iguales. Las corridas de `node-a` proceden de una sesión anterior; las semillas están emparejadas, pero la carga del anfitrión puede diferir.

Cada celda es la media de cinco índices de Jain calculados por corrida para las tareas cuya llegada estaba programada después del cambio. Este cálculo difiere del Jain de la tabla histórica de la tesis, que se aplica después de promediar las cargas por nodo.

| Estrategia | Jain efectivo, A degradado | Jain efectivo, E degradado | Servidor ms, E degradado | Extremo a extremo ms, E degradado |
|---|---:|---:|---:|---:|
| RR | 0.964 | 0.648 | 180.15 | 363.20 |
| WRR | 0.827 | 0.802 | 83.16 | 109.88 |
| ML-Argmin | 0.682 | 0.662 | 109.45 | 183.80 |
| ML-QUBO | 0.780 | 0.767 | 91.88 | 58816.80 |

Con `node-e` degradado, ML-QUBO superó a RR y ML-Argmin en Jain efectivo en 4/5 bloques para cada comparación; WRR lo superó en la media y ML-QUBO solo lo superó en 2/5 bloques. La ventaja relativa frente a RR se debe sobre todo a que RR empeoró al enviar por turnos trabajo al nodo pequeño degradado. No hubo mejora absoluta de Jain efectivo de ML-QUBO respecto al escenario con A degradado. En latencia de servidor ML-QUBO fue más rápido que RR en 4/5 bloques, que WRR en 3/5 y que ML-Argmin en 2/5; la media frente a ML-Argmin favorece a QUBO, pero varía mucho entre bloques. La latencia de extremo a extremo de ML-QUBO siguió siendo órdenes de magnitud mayor por la decisión y la cola.

En el escenario E hubo 1 070 tareas posteriores por estrategia entre las cinco corridas (20 000 registros en total, 400 por estrategia y corrida). Los datos crudos, metadatos, manifiesto e informe con media ± desviación estándar están en `results/fault_node_e_45/`. El informe verificó el nodo degradado, los límites de CPU y las semillas; el error máximo de reconstrucción de latencia fue 0.000000 ms. No se calcularon pruebas de significancia. Este experimento no identifica por sí solo qué componente de ML-QUBO causa las diferencias.

Para repetirlo desde este worktree con el entorno Python del proyecto:

```bash
python run_drift_sweep.py --execute --reps 5 --fractions 0.45 --fault-node node-e --fault-after-cpus 0.16 --output-dir results/fault_node_e_45
```
