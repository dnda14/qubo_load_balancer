# Verificación previa de heterogeneidad del clúster

Se realizó 1 corrida con cinco contenedores. Docker informó 16 CPU disponibles; la suma de cuotas de los workers fue 3.35 CPU. No había otros contenedores activos al iniciar las pruebas.
Cada corrida envió 8 tareas aisladas por nodo y 20 tareas por nodo con 4 clientes concurrentes. Cada tarea tuvo 400000 unidades de trabajo CPU-bound.
Se llamó `/process` directamente: no participaron el balanceador, el modelo ML ni el QUBO.

| Nodo | Cuota nominal y cgroup (CPU) | Latencia aislada P50 (ms) | Velocidad relativa aislada | Velocidad relativa simultánea | CPU efectivamente usada simultánea |
|---|---:|---:|---:|---:|---:|
| node-a | 1.00 / 1.00 | 165.2 | 1.000 | 1.000 | 1.067 |
| node-b | 0.80 / 0.80 | 195.3 | 0.865 | 0.835 | 0.825 |
| node-c | 0.65 / 0.65 | 243.4 | 0.667 | 0.605 | 0.673 |
| node-d | 0.50 / 0.50 | 289.2 | 0.632 | 0.451 | 0.518 |
| node-e | 0.40 / 0.40 | 386.2 | 0.477 | 0.319 | 0.410 |

**Resultado:** Las cinco cuotas configuradas se observaron también en `cpu.max`, y bajo carga simultánea el uso efectivo de CPU se acercó a cada límite. Las velocidades relativas simultáneas siguieron el orden A > B > C > D > E.
La latencia de una tarea aislada no es proporcional de forma exacta a la cuota: el periodo de cuotas, el GIL y el host introducen variación. El uso de CPU estimado puede superar levemente la cuota por el desfase entre las muestras de `cpu.stat` y el inicio/fin de las peticiones.

Los contenedores comparten la máquina física: Docker limita el tiempo de CPU de cada uno, pero no reserva núcleos exclusivos. Este resultado avala la **heterogeneidad observada bajo la carga ensayada**; no garantiza ausencia de interferencia ante otras cargas del host ni después de un drift. Véase la [documentación de límites de CPU de Docker](https://docs.docker.com/engine/containers/resource_constraints/).

## Trazabilidad

| Corrida | Semilla | Tareas exitosas / enviadas | Datos |
|---|---:|---:|---|
| heterogeneity_20261124_073216 | 20261124 | 140/140 | [CSV](results/heterogeneity_20261124_073216/raw.csv), [metadatos](results/heterogeneity_20261124_073216/manifest.json), [informe](results/heterogeneity_20261124_073216/report.md) |

El resumen usa la media y desviación estándar entre corridas, no entre peticiones; cada corrida tiene el mismo peso. Las tareas de calentamiento no se incluyen en las mediciones.
