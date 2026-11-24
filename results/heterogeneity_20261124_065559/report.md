# Verificación de heterogeneidad de los nodos

Tarea idéntica y CPU-bound: 400000 unidades, 8 solicitudes secuenciales por nodo y 20 solicitudes por nodo con 4 clientes concurrentes por nodo.
Se usó el endpoint `/process` directamente, sin balanceador ni QUBO.
Docker informó 16 CPUs disponibles. Los demás contenedores estaban detenidos al iniciar la prueba.
Cuotas Docker y cgroup coinciden con las declaradas: sí.

| Nodo | Límite declarado / cgroup (CPU) | Latencia aislada P50 (ms) | Rendimiento aislado (req/s) | Velocidad relativa aislada | Rendimiento simultáneo (req/s) | Velocidad relativa simultánea | CPU usada simultánea | Fallos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| node-a | 1.00 / 1.00 | 176.84 | 5.14 | 1.000 | 4.73 | 1.000 | 1.047 | 0 |
| node-b | 0.70 / 0.70 | 227.14 | 3.96 | 0.770 | 3.07 | 0.648 | 0.719 | 0 |
| node-c | 0.45 / 0.45 | 356.06 | 2.61 | 0.508 | 2.02 | 0.426 | 0.462 | 0 |
| node-d | 0.50 / 0.50 | 280.24 | 3.06 | 0.596 | 2.26 | 0.478 | 0.512 | 0 |
| node-e | 0.40 / 0.40 | 388.90 | 2.42 | 0.471 | 1.66 | 0.350 | 0.403 | 0 |

## Lectura de los resultados

El límite de cgroup demuestra que Docker aplicó cuotas distintas; no demuestra que cada nodo tenga un núcleo físico exclusivo.
La prueba aislada comprueba la velocidad observada con el resto de los trabajadores inactivos. La simultánea revela si el rendimiento cambia cuando todos compiten por el mismo host.
Los cocientes de rendimiento son aproximaciones empíricas de capacidad relativa, no equivalencias exactas de vCPU. El trabajo Python también depende del GIL, del periodo de cuota de cgroup, de red local y de la carga del host.

| Nodo | Rendimiento simultáneo / aislado | CPU throttling, eventos | Tiempo throttled (s) | Latencia simultánea P50/P95 (ms) |
|---|---:|---:|---:|---:|
| node-a | 0.921 | 41 | 0.14 | 705.26/1004.47 |
| node-b | 0.776 | 66 | 3.16 | 1029.33/1427.47 |
| node-c | 0.773 | 100 | 9.12 | 1766.66/2088.06 |
| node-d | 0.739 | 88 | 7.81 | 1496.45/1912.44 |
| node-e | 0.684 | 121 | 13.62 | 1898.21/2354.73 |

Los resultados crudos, cuotas y parámetros están en `raw.csv` y `manifest.json` del mismo directorio. La prueba no altera los límites de CPU ni los modelos de la tesis.
