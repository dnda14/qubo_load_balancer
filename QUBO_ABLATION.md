# Ablación de la interacción QUBO entre tareas

Esta prueba usa la rama thesis-qubo-ablation del entorno instrumentado
lb_thesis_timing. Compara dos variantes de MLQuboBatch:

- joint: formulación histórica con coeficientes $2W_{i,j}W_{k,j}$
  para tareas distintas enviadas al mismo nodo.
- independent: esos coeficientes se omiten; se conservan los términos
  lineales, la restricción de asignación única, CatBoost, el recocido
  simulado y la ruta individual para lotes de una tarea.

analysis/check_pairwise_ablation.py comprueba la igualdad de los términos
lineales y de asignación única, y la presencia o ausencia de los términos
entre tareas.

## Protocolo

Tres nodos se degradan por separado: node-a de 1.0 a 0.4 vCPU,
node-d de 0.5 a 0.2 vCPU y node-e de 0.4 a 0.16 vCPU.
Cada caso tiene cinco bloques de 400 peticiones por variante, tasa de
14.5 peticiones/s y drift programado al 45 % del tiempo nominal.
Las parejas comparten semillas de tamaños/llegadas 42–46 y semillas
del solucionador 42000–42004. Se reinician los contenedores entre variantes.
El orden de casos y variantes rota entre bloques. El ejecutor guarda
un manifiesto y puede reanudarse después de una interrupción.

En el entorno Windows usado para la tesis:

~~~text
docker compose -f docker-compose.timing.yml -p lb_thesis_timing up -d --no-build --pull never
python analysis/check_pairwise_ablation.py
python run_qubo_ablation.py
python run_qubo_ablation.py --execute
python analysis/qubo_ablation_report.py results/qubo_pairwise_ablation
~~~

La medida principal es el índice de Jain efectivo de las peticiones
etiquetadas como posteriores al drift, calculado por corrida. Se informa
la diferencia pareada joint menos independent por bloque y escenario.
Como medidas secundarias se registran Jain nominal, Jain entre tareas
de sub-lotes múltiples, pares coasignados dentro del sub-lote,
latencia en servidor, latencia completa y tiempos de decisión.
El informe final se conserva en QUBO_ABLATION_RESULTS.md y el detalle
por corrida en results/qubo_pairwise_ablation.
La etiqueta de fase usa la llegada programada;
una petición anterior puede decidirse tras el drift si espera en cola.
Cinco bloques describen el comportamiento de este entorno, sin
prueba confirmatoria de superioridad general.
