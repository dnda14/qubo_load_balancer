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

La instantánea se toma **antes** de formular y resolver las variables x_ij. Las tareas del lote actual entran después de la solución, una vez por tarea, en `_pending_work`; dentro del QUBO actual aparecen únicamente mediante W_ij. La finalización HTTP llama a `on_work_complete`, que resta el tamaño de la tarea tanto si la petición tuvo éxito como si falló. Ningún dato posterior a la decisión se consulta al formar B_j.

## Contraste con los datos crudos

`analysis/audit_pending_snapshots.py` reconstruye, a partir de las decisiones anteriores y de los tiempos de finalización, un límite inferior y otro superior para el trabajo que podía estar pendiente al instante de cada decisión. El margen de 1 ms admite el intervalo entre registrar el fin de HTTP y ejecutar su callback.

| Variante | Instantáneas | Comprobaciones nodo × microlote | Casos sin ambigüedad que coinciden exactamente | Violaciones de límites |
|---|---:|---:|---:|---:|
| ML + B | 806 | 4030 | 3878/3878 | 0 |
| Sin ML + B | 806 | 4030 | 3982/3982 | 0 |

En las 8.060 comprobaciones, B_j nunca fue negativo ni distinto de cero en el primer microlote de una corrida. Los 200 casos restantes tienen una finalización suficientemente próxima a la decisión para que el CSV no revele a qué lado de la instantánea ocurrió el callback; todos quedan dentro de los límites posibles. Sin margen temporal aparecen 17 diferencias, que desaparecen con 1 ms. Por tanto, el registro representa trabajo **cuya finalización todavía no había sido procesada por el balanceador**, aunque una respuesta HTTP pueda haber acabado fracciones de milisegundo antes.

La prueba controlada `analysis/check_pending_qubo.py` comprueba además un lote de tres tareas seguido de uno de dos: B_j vale cero en el primero y, en el segundo, equivale exactamente a las tareas del primero que siguen pendientes. Tras avisar su finalización, esas tareas dejan de contribuir a B_j. También se impide activar B_j con la ruta histórica de tarea sola, que no mantiene este registro. La prueba terminó correctamente.

**Conclusión:** no se encontró doble conteo de tareas del microlote actual ni uso de información futura en el experimento. La única diferencia temporal observada corresponde al pequeño intervalo entre el fin de HTTP y el callback de finalización. Esta auditoría verifica la contabilidad de B_j; no demuestra que su fórmula sea la mejor para maximizar Jain.

Reproducción: `python3 analysis/audit_pending_snapshots.py results/dynamic_experiment_20261126_051619.csv --callback-grace-ms 1`. Resultado numérico: `results/pending_snapshot_audit_20261126_051619.json`.
