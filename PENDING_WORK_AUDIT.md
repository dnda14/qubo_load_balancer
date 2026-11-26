# Auditoría de la carga pendiente B_j

Se auditó la ejecución de 2026-11-26 (`results/dynamic_experiment_20261126_051619.csv`) antes de modificar o repetir el experimento. Las variantes con B fueron `qubo_tabu_ml_pending` y `qubo_tabu_no_ml_pending`, con cinco semillas cada una.

## Cómo se calcula

Antes de resolver un microlote, `MLQuboBatch._solve_batch` copia `_pending_work` bajo un bloqueo. Para el nodo j calcula

\[
B_j=\frac{10\sum_{t\in P_j}s_t}{\bar{s}_{\mathrm{lote}}\,C_j^{\mathrm{nominal}}},
\qquad
W_{ij}=\frac{10s_i}{\bar{s}_{\mathrm{lote}}\,C_j^{\mathrm{nominal}}}.
\]

Aquí P_j contiene tareas asignadas a j que aún no han informado su finalización; s_t es su tamaño. B y W usan el mismo denominador y la misma cuota nominal por nodo. El parámetro α fue 1.

La instantánea se toma **antes** de formular y resolver las variables x_ij. Las tareas del lote actual entran después de la solución, una vez por tarea, en `_pending_work`; esto ocurre **antes del envío HTTP**, al quedar decidida la asignación. Dentro del QUBO actual aparecen únicamente mediante W_ij. La finalización HTTP llama a `on_work_complete`, que resta el tamaño de la tarea tanto si la petición tuvo éxito como si falló. Ningún dato posterior a la decisión se consulta al formar B_j.

## Contraste con los datos crudos

`analysis/audit_pending_snapshots.py` reconstruye, a partir de las decisiones anteriores y de los tiempos de finalización, un límite inferior y otro superior para el trabajo que podía estar pendiente al instante de cada decisión. Cuando `t_complete` y `t_decision_start` son iguales, el CSV no permite establecer cuál ocurrió primero; la auditoría los trata como ambiguos sin añadir un margen temporal.

| Variante | Instantáneas | Comprobaciones nodo × microlote | Casos sin ambigüedad que coinciden exactamente | Violaciones de límites |
|---|---:|---:|---:|---:|
| ML + B | 806 | 4030 | 3882/3882 | 0 |
| Sin ML + B | 806 | 4030 | 3988/3988 | 0 |

En las 8.060 comprobaciones, B_j nunca fue negativo ni distinto de cero en el primer microlote de una corrida. Los 190 casos restantes tienen una finalización con timestamp igual al inicio o durante la decisión y quedan dentro de los límites posibles. La versión anterior de esta auditoría marcó 17 diferencias al exigir `t_complete > t_decision_start`. En los 17 casos ambos timestamps son **exactamente iguales**, y el exceso de B_j coincide con el tamaño de una única tarea asignada antes. El CSV no registra el instante del callback: no demuestra que la respuesta HTTP hubiese terminado antes de tomar la instantánea ni que el callback estuviese retrasado. La explicación de un retraso inferior a 1 ms era una hipótesis, no un hecho verificado.

La prueba controlada `analysis/check_pending_qubo.py` comprueba además un lote de tres tareas seguido de uno de dos: B_j vale cero en el primero y, en el segundo, equivale exactamente a las tareas del primero que siguen pendientes. Tras avisar su finalización, esas tareas dejan de contribuir a B_j. También se impide activar B_j con la ruta histórica de tarea sola, que no mantiene este registro. La prueba terminó correctamente.

En la corrida auditada el tamaño máximo fue **7 tareas**, por debajo del límite de 8. Si llega un microlote de más de 8, el código lo divide en sublotes secuenciales: las tareas del primer sublote ya asignadas aparecen en B_j al resolver el siguiente, pero no reaparecen en el término W del siguiente QUBO. Una prueba controlada con nueve tareas confirmó ese comportamiento. Por ello, la propiedad «ninguna tarea del microlote externo aparece en B_j» solo se cumple sin esa partición; la propiedad de no duplicar una tarea dentro de un mismo QUBO sí se mantiene.

**Conclusión:** no se encontró doble conteo de tareas del microlote actual ni uso de información futura en el experimento. B_j registra trabajo asignado cuya finalización aún no ha sido procesada por el balanceador. La auditoría no puede fechar los callbacks a partir del CSV ni demostrar que su fórmula sea la mejor para maximizar Jain.

Reproducción: `python3 analysis/audit_pending_snapshots.py results/dynamic_experiment_20261126_051619.csv`. Resultado numérico: `results/pending_snapshot_audit_20261126_051619.json`.
