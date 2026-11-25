# Exploración a 30 peticiones por segundo

Esta ronda usa el perfil de capacidades A=1,00, B=0,80, C=0,65, D=0,50 y E=0,40 CPU. Conserva la ventana temporal de microlotes de 50 ms y el límite de **8 tareas por sublote** de `MLQuboBatch`. La tasa de llegada es 30 peticiones/s. Los modelos previos de `data/` no se modificaron; los nuevos están en `data/rate30/`.

## Entrenamiento y selección de características

Se recolectaron 2250 observaciones válidas a 30 peticiones/s: 1500 normales y 750 con A degradado a 0,40 CPU. Se reentrenaron CatBoost, XGBoost y LightGBM con los hiperparámetros existentes. La validación interna aleatoria de 85/15 produjo para CatBoost R²=0,7056 y RMSE=57,38 ms. Es una métrica de este nuevo conjunto, no una comparación directa con la validación de 11 peticiones/s.

En el conjunto nuevo, `active_requests` vale cero en el 70,0 % de las observaciones, `delta_active_requests` en el 67,8 % y `delta_avg_latency_ms` en el 43,9 %. En el conjunto anterior de 11 peticiones/s esos porcentajes eran 87,0 %, 83,7 % y 81,5 %, respectivamente. La mayor tasa produjo más estados no nulos en estas corridas; por sí sola, esa diferencia no atribuye utilidad predictiva a ninguna variable.

La selección de características usa otras dos corridas independientes de 600 observaciones cada una, también a 30 peticiones/s: una para validación y otra para prueba final. En cada una hay 400 tareas normales y 200 degradadas. Se usaron semillas 10042 y 20042, separadas de las semillas de entrenamiento, y se reiniciaron los contenedores entre corridas. La [comparación completa de G1–G6](FEATURE_GROUP_STUDY_RATE30.md) incluye MAE, RMSE, fase, nodo y tiempo de inferencia.

| Vector | RMSE equilibrada de validación (ms) | RMSE final (ms) | MAE final (ms) | RMSE final degradada (ms) |
|---|---:|---:|---:|---:|
| Original, 8 entradas | **78,77** | **73,22** | **42,67** | **95,19** |
| G6, mejor grupo sin `node_utilization` | 79,93 | 75,04 | 43,41 | 100,20 |

El vector original ganó la validación entre los siete vectores y también la prueba final frente a G6. La variable `node_utilization` sigue siendo matemáticamente redundante (`active_requests / 8`); este resultado no prueba que aporte información independiente. No se sustituyó el predictor principal. Los modelos de CatBoost guardados para esta ronda y para el grupo G6 están en el directorio de resultados de la selección; los tres modelos de ocho entradas entrenados a 30 peticiones/s están en `data/rate30/`.

La corrida del balanceador que sigue usa `data/rate30/model_catboost.cbm`, entrenado por el procedimiento habitual con 1912 observaciones de ajuste y 338 de validación. La referencia del estudio de características se reentrenó sobre las 2250 observaciones para comparar los siete vectores bajo el mismo protocolo; son modelos distintos.

## Corrida exploratoria del balanceador

Se ejecutó una repetición de 400 peticiones **por estrategia**, con la misma secuencia de tamaños y llegadas, para Round Robin, Weighted Round Robin, ML-Argmin y ML-QUBO. A se degradó de 1,00 a 0,40 CPU alrededor de los 6 segundos. ML-Argmin y ML-QUBO usaron el CatBoost nuevo de ocho entradas. Las cuatro estrategias terminaron sus 400 solicitudes con éxito. Las métricas de la tabla corresponden a las **213 peticiones cuya llegada fue posterior al instante programado de degradación** en cada estrategia.

| Estrategia | Jain efectivo posterior | Latencia media en servidor (ms) | Latencia completa media (ms) | Espera antes de decidir (ms) |
|---|---:|---:|---:|---:|
| Round Robin | **0,936** | 82,26 | **111,78** | 0,36 |
| Weighted Round Robin | 0,838 | 151,18 | 456,42 | 0,42 |
| ML-Argmin | 0,669 | 172,38 | 1006,15 | 1,39 |
| ML-QUBO | 0,728 | **64,20** | 98270,78 | 96878,28 |

ML-QUBO repartió el trabajo de forma más equitativa que ML-Argmin en esta corrida, pero menos que RR y WRR. Su menor latencia medida **dentro** del servidor no compensa la espera previa: la latencia completa media posterior fue de aproximadamente 98,27 s. Como inferencia a partir de las fases medidas, el costo de decisión hizo que muchas tareas esperaran y llegaran al servidor en un intervalo más extendido. El promedio del solucionador fue de 864,90 ms por microlote, sumando 141,84 s en 164 microlotes; estos tiempos se acumulan en la ruta de decisión secuencial.

### Tamaños reales de microlote

| Tareas por microlote | Número de microlotes |
|---:|---:|
| 1 | 39 |
| 2 | 55 |
| 3 | 43 |
| 4 | 17 |
| 5 | 6 |
| 6 | 4 |

Hubo 164 microlotes para 400 tareas: promedio de 2,44 tareas, máximo observado de 6. **El límite de 8 no obliga a reunir ocho tareas**; solo divide un lote si excede ese máximo. A 30 peticiones/s, las ventanas de 50 ms no produjeron lotes de ocho en esta repetición.

El CSV crudo, los metadatos y la gráfica están en `results/dynamic_experiment_20261125_060158.*` y `results/metadata_20261125_060158.json`. Esta corrida única comprueba el funcionamiento y muestra una señal desfavorable para la latencia completa de ML-QUBO a esta tasa; no proporciona una estimación estadística estable entre estrategias. El parámetro de semilla del script controla `random` de Python, pero el recocido de `dimod` no recibe una semilla explícita en esta implementación.
