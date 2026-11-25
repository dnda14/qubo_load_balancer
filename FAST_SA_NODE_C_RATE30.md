# Recocido rápido con degradación del nodo C a 30 peticiones/s

Se repitió la prueba con 400 peticiones por estrategia, semillas 42 para tareas y llegadas, CatBoost de `data/rate30/`, microlotes de 50 ms y cambio a los 6 s. C pasó de **0,65 a 0,26 CPU**, la misma reducción proporcional aplicada antes a A (40 % de la capacidad nominal). El modelo se entrenó con degradación de A y **no se reentrenó** para C. La variante QUBO conservó la formulación original y usó una lectura y 10 barridos por microlote de varias tareas.

Las cuatro estrategias completaron 400 peticiones. Cada una recibió los mismos tamaños y fases de llegada: 187 peticiones antes y 213 después. Jain nominal usa C=0,65; Jain efectivo usa C=0,26. La fase corresponde a la llegada programada.

| Estrategia | Jain nominal posterior | Jain efectivo posterior | Servidor medio (ms) | Extremo a extremo medio (ms) | P95 extremo a extremo (ms) | Envíos a C antes / después |
|---|---:|---:|---:|---:|---:|---:|
| RR | 0,8974 | 0,7935 | 166,83 | 484,72 | 3015,41 | 37/187 → 43/213 |
| WRR | 0,9976 | **0,8611** | 146,14 | **293,05** | **1468,75** | 36/187 → 42/213 |
| ML-Argmin | 0,5688 | 0,6454 | **123,63** | 571,24 | 1652,65 | 49/187 → 23/213 |
| QUBO + SA rápido | 0,7670 | 0,7628 | 287,55 | 1066,99 | 3297,85 | 23/187 → 43/213 |

El recocido rápido tardó **1,79 ms por microlote de varias tareas**, en promedio. Su rapidez no se tradujo en mejor reparto: tras degradar C, el balanceador le envió más peticiones que antes del cambio. En esta corrida WRR obtuvo la mayor equidad efectiva y la menor latencia completa; RR también superó a QUBO rápido en ambas.

## Brecha frente al óptimo del propio QUBO

Se guardaron el modelo cuadrático y la muestra devuelta por el solver en cada uno de los **125 microlotes de 2 a 6 tareas**. Para cada uno se enumeraron todas las asignaciones factibles de sus tareas a los cinco nodos; el mayor requirió (5^6=15,625) posibilidades. La brecha se calculó sobre la asignación efectivamente despachada:

\[
\Delta_b=F_b(x_{\text{despachado}})-F_b(x_b^*),\qquad
\Delta_b^{\%}=100\frac{\Delta_b}{F_b(x_b^*)}.
\]

En (F_b) se omite la penalización de asignación única, que es constante entre soluciones factibles. Por eso la brecha absoluta conserva el valor de la diferencia de energías QUBO. El porcentaje es la media de las brechas porcentuales por microlote; **no** es el cociente entre las medias.

| Medida, 125 microlotes múltiples | Resultado |
|---|---:|
| Muestras con asignación única válida | 125/125 |
| Brecha absoluta media | 1921,05 unidades del objetivo |
| Mediana de brecha absoluta | 1618,53 unidades |
| Brecha relativa media | 232,24 % |
| Tiempo medio del solver | 1,79 ms |

De las **192 tareas posteriores al cambio** incluidas en microlotes múltiples, la solución exacta de los QUBO registrados asignaría **5 a C**; el recocido rápido asignó **38 a C**. Estas son asignaciones según el objetivo QUBO, no una simulación de la latencia que habría producido la solución exacta. Las 39 decisiones de una sola tarea usaron otra ruta del código y no entran en esta brecha.

## Comparación con la corrida de A degradado

Las dos corridas usaron la misma secuencia de tareas y los mismos microlotes. Los **400 destinos** elegidos por QUBO rápido fueron idénticos al comparar A degradado con C degradado. Por tanto, corrijo una lectura de la corrida anterior: la reducción de la proporción enviada a A entre sus fases **no demuestra adaptación a la falla**. En esta comparación, el cambio de nodo degradado no cambió ninguna decisión de QUBO rápido. La brecha grande sugiere que el presupuesto de una lectura y 10 barridos es insuficiente para aprovechar el objetivo formulado; una sola repetición no permite establecer que esta conducta se mantenga con otras semillas.

El CatBoost empleado había visto ejemplos de A degradado, no de C; el resultado tampoco aísla por completo cuánto corresponde a la generalización del modelo y cuánto al solver. La solución exacta calculada sobre el QUBO sí muestra un reparto distinto para C, pero eso no equivale a demostrar una mejora de Jain o latencia en ejecución real.

Datos: `results/dynamic_experiment_20261125_080308.csv`; QUBO y muestras: `results/qubo_quality_20261125_080308.json`; brechas por microlote: `results/qubo_gap_node_c_rate30.json`; metadatos: `results/metadata_20261125_080308.json`.

La repetición posterior con el recocido histórico y C degradado se describe en [HISTORICAL_SA_NODE_C_RATE30.md](HISTORICAL_SA_NODE_C_RATE30.md). Su mayor Jain se acompañó de una espera de decisión mucho más larga; los QUBO construidos durante ambas corridas no fueron idénticos debido a las distintas colas observadas.
