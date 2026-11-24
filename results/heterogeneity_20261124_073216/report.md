# Verificación de heterogeneidad de los nodos

Tarea idéntica y CPU-bound: 400000 unidades, 8 solicitudes secuenciales por nodo y 20 solicitudes por nodo con 4 clientes concurrentes por nodo.
Se usó el endpoint `/process` directamente, sin balanceador ni QUBO.
Docker informó 16 CPUs disponibles. Los demás contenedores estaban detenidos al iniciar la prueba.
Cuotas Docker y cgroup coinciden con las declaradas: sí.

| Nodo | Límite declarado / cgroup (CPU) | Latencia aislada P50 (ms) | Rendimiento aislado (req/s) | Velocidad relativa aislada | Rendimiento simultáneo (req/s) | Velocidad relativa simultánea | CPU usada simultánea | Fallos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| node-a | 1.00 / 1.00 | 165.18 | 5.15 | 1.000 | 4.71 | 1.000 | 1.067 | 0 |
| node-b | 0.80 / 0.80 | 195.35 | 4.45 | 0.865 | 3.93 | 0.835 | 0.825 | 0 |
| node-c | 0.65 / 0.65 | 243.43 | 3.43 | 0.667 | 2.85 | 0.605 | 0.673 | 0 |
| node-d | 0.50 / 0.50 | 289.25 | 3.25 | 0.632 | 2.12 | 0.451 | 0.518 | 0 |
| node-e | 0.40 / 0.40 | 386.22 | 2.45 | 0.477 | 1.50 | 0.319 | 0.410 | 0 |

## Lectura de los resultados

El límite de cgroup demuestra que Docker aplicó cuotas distintas; no demuestra que cada nodo tenga un núcleo físico exclusivo.
La prueba aislada comprueba la velocidad observada con el resto de los trabajadores inactivos. La simultánea revela si el rendimiento cambia cuando todos compiten por el mismo host.
Los cocientes de rendimiento son aproximaciones empíricas de capacidad relativa, no equivalencias exactas de vCPU. El trabajo Python también depende del GIL, del periodo de cuota de cgroup, de red local y de la carga del host.

| Nodo | Rendimiento simultáneo / aislado | CPU throttling, eventos | Tiempo throttled (s) | Latencia simultánea P50/P95 (ms) |
|---|---:|---:|---:|---:|
| node-a | 0.916 | 39 | 0.29 | 678.65/1013.43 |
| node-b | 0.884 | 51 | 1.82 | 851.46/1042.80 |
| node-c | 0.831 | 69 | 4.15 | 1047.11/1536.11 |
| node-d | 0.654 | 95 | 7.85 | 1511.16/2275.90 |
| node-e | 0.612 | 135 | 15.30 | 2231.80/2887.27 |

Los resultados crudos, cuotas y parámetros están en `raw.csv` y `manifest.json` del mismo directorio. La prueba no altera los límites de CPU ni los modelos de la tesis.
