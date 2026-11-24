# Verificación previa de heterogeneidad del clúster

Se realizaron 3 corridas separadas con cinco contenedores. Docker informó 16 CPU disponibles; la suma de cuotas de los workers fue 3,05 CPU. No había otros contenedores activos al iniciar las pruebas.
Cada corrida envió 8 tareas aisladas por nodo y 20 tareas por nodo con 4 clientes concurrentes. Cada tarea tuvo 400000 unidades de trabajo CPU-bound.
Se llamó `/process` directamente: no participaron el balanceador, el modelo ML ni el QUBO.

| Nodo | Cuota nominal y cgroup (CPU) | Latencia aislada P50 (ms) | Velocidad relativa aislada | Velocidad relativa simultánea | CPU efectivamente usada simultánea |
|---|---:|---:|---:|---:|---:|
| node-a | 1.00 / 1.00 | 176.5 ± 3.7 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.030 ± 0.014 |
| node-b | 0.70 / 0.70 | 259.8 ± 29.3 | 0.699 ± 0.065 | 0.633 ± 0.042 | 0.719 ± 0.001 |
| node-c | 0.45 / 0.45 | 338.6 ± 17.0 | 0.560 ± 0.050 | 0.429 ± 0.003 | 0.460 ± 0.004 |
| node-d | 0.50 / 0.50 | 334.0 ± 59.9 | 0.555 ± 0.037 | 0.474 ± 0.007 | 0.510 ± 0.005 |
| node-e | 0.40 / 0.40 | 434.4 ± 42.9 | 0.425 ± 0.040 | 0.360 ± 0.012 | 0.403 ± 0.001 |

**Resultado:** Las cinco cuotas configuradas se observaron también en `cpu.max`, y bajo carga simultánea el uso efectivo de CPU se acercó a cada límite. Las velocidades relativas simultáneas fueron estables y respetaron el orden A > B > D > C > E.
En tareas aisladas, C y D quedaron muy próximos y el orden puede invertirse: una cuota de CPU no equivale a un tiempo fijo por petición. El periodo de cuotas, el GIL y el host introducen variación. El uso de CPU estimado puede superar levemente la cuota por el desfase entre las muestras de `cpu.stat` y el inicio/fin de las peticiones.

Los contenedores comparten la máquina física: Docker limita el tiempo de CPU de cada uno, pero no reserva núcleos exclusivos. Este resultado avala la **heterogeneidad observada bajo la carga ensayada**; no garantiza ausencia de interferencia ante otras cargas del host ni después de un drift. Véase la [documentación de límites de CPU de Docker](https://docs.docker.com/engine/containers/resource_constraints/).

## Trazabilidad

| Corrida | Semilla | Tareas exitosas / enviadas | Datos |
|---|---:|---:|---|
| heterogeneity_20261124_065408 | 20261124 | 140/140 | [CSV](results/heterogeneity_20261124_065408/raw.csv), [metadatos](results/heterogeneity_20261124_065408/manifest.json), [informe](results/heterogeneity_20261124_065408/report.md) |
| heterogeneity_20261124_065559 | 20261125 | 140/140 | [CSV](results/heterogeneity_20261124_065559/raw.csv), [metadatos](results/heterogeneity_20261124_065559/manifest.json), [informe](results/heterogeneity_20261124_065559/report.md) |
| heterogeneity_20261124_065658 | 20261126 | 140/140 | [CSV](results/heterogeneity_20261124_065658/raw.csv), [metadatos](results/heterogeneity_20261124_065658/manifest.json), [informe](results/heterogeneity_20261124_065658/report.md) |

El resumen usa la media y desviación estándar entre corridas, no entre peticiones; cada corrida tiene el mismo peso. Las tareas de calentamiento no se incluyen en las mediciones.
