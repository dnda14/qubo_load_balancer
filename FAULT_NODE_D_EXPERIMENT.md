# Degradación del nodo mediano

Se evaluó `node-d`, la mediana de las cinco capacidades nominales (0.5 vCPU), reduciéndolo a 0.2 vCPU, una pérdida del 60 %. La falla se programó al 45 % del tiempo nominal (12.41 s). Se usaron 400 peticiones por estrategia y corrida, 14.5 peticiones/s, cinco semillas emparejadas de tareas y llegadas (42–46) y cinco semillas de recocido (42000–42004). El modelo CatBoost, el QUBO y los demás parámetros del experimento de `node-e` permanecieron iguales. Se ejecutaron RR, WRR, ML-Argmin y ML-QUBO.

Se resume el Jain efectivo de las tareas cuya llegada estaba programada después de la falla. Cada valor de Jain se calculó por corrida y luego se promedió; por ello no es directamente la cifra histórica de la tesis, calculada después de promediar las cargas por nodo.

| Estrategia | Jain efectivo, media ± DE | Servidor medio, ms | Extremo a extremo medio, ms |
|---|---:|---:|---:|
| RR | 0.742 ± 0.010 | 85.00 | 113.28 |
| WRR | 0.823 ± 0.025 | 72.44 | 96.75 |
| ML-Argmin | 0.557 ± 0.177 | 78.62 | 130.15 |
| ML-QUBO | 0.909 ± 0.020 | 78.49 | 58360.60 |

ML-QUBO superó a WRR en Jain efectivo en las cinco corridas, con una diferencia media de 0.086. También superó a RR y ML-Argmin en las cinco. `node-d` representaba el 7.3 % de la capacidad efectiva; WRR le envió el 16.5 % del trabajo posterior, ML-QUBO el 10.2 %, RR el 20.4 % y ML-Argmin el 1.3 %. La menor sobreasignación de trabajo a `node-d` es una explicación plausible de la ventaja sobre WRR, aunque el experimento no aísla qué componente de ML-QUBO la causó. ML-QUBO asignó solo el 9.6 % del trabajo a `node-c`, frente a un 16.4 % ideal, de modo que su reparto aún no fue perfecto.

La latencia de servidor de WRR fue menor (72.44 frente a 78.49 ms). La latencia total de ML-QUBO siguió siendo muy superior por la cola de decisión. Además, 692 de 930 tareas de ML-QUBO que llegaron antes de la falla se decidieron después de ella; la comparación por llegada usa las mismas tareas entre métodos, pero el instante de decisión no coincide. Esta es una exploración de escenarios y cinco bloques no establecen generalización ni significancia estadística. En los escenarios comparables de `node-a` y `node-e`, WRR mantuvo mayor Jain efectivo promedio que ML-QUBO. Las corridas se hicieron en distintas sesiones del anfitrión.

Los cinco CSV, los metadatos, el manifiesto y el informe completo están en `results/fault_node_d_45/`. Se verificaron 400 registros por estrategia y corrida (8000 en total), el nodo y cuota de CPU de cada bloque, las semillas y la reconstrucción exacta de la latencia.

Para repetir desde este worktree con el entorno Python del proyecto:

```bash
python run_drift_sweep.py --execute --reps 5 --fractions 0.45 --fault-node node-d --fault-after-cpus 0.2 --output-dir results/fault_node_d_45
```
