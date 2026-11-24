# Verificación de heterogeneidad de los nodos

Tarea idéntica y CPU-bound: 400000 unidades, 8 solicitudes secuenciales por nodo y 20 solicitudes por nodo con 4 clientes concurrentes por nodo.
Se usó el endpoint `/process` directamente, sin balanceador ni QUBO.
Docker informó 16 CPUs disponibles. Los demás contenedores estaban detenidos al iniciar la prueba.
Cuotas Docker y cgroup coinciden con las declaradas: sí.

| Nodo | Límite declarado / cgroup (CPU) | Latencia aislada P50 (ms) | Rendimiento aislado (req/s) | Velocidad relativa aislada | Rendimiento simultáneo (req/s) | Velocidad relativa simultánea | CPU usada simultánea | Fallos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| node-a | 1.00 / 1.00 | 172.62 | 5.16 | 1.000 | 4.85 | 1.000 | 1.024 | 0 |
| node-b | 0.70 / 0.70 | 268.65 | 3.31 | 0.642 | 3.22 | 0.665 | 0.720 | 0 |
| node-c | 0.45 / 0.45 | 322.02 | 2.92 | 0.565 | 2.09 | 0.431 | 0.463 | 0 |
| node-d | 0.50 / 0.50 | 323.33 | 2.81 | 0.544 | 2.32 | 0.479 | 0.514 | 0 |
| node-e | 0.40 / 0.40 | 440.18 | 2.11 | 0.409 | 1.73 | 0.356 | 0.404 | 0 |

## Lectura de los resultados

El límite de cgroup demuestra que Docker aplicó cuotas distintas; no demuestra que cada nodo tenga un núcleo físico exclusivo.
La prueba aislada comprueba la velocidad observada con el resto de los trabajadores inactivos. La simultánea revela si el rendimiento cambia cuando todos compiten por el mismo host.
Los cocientes de rendimiento son aproximaciones empíricas de capacidad relativa, no equivalencias exactas de vCPU. El trabajo Python también depende del GIL, del periodo de cuota de cgroup, de red local y de la carga del host.

| Nodo | Rendimiento simultáneo / aislado | CPU throttling, eventos | Tiempo throttled (s) | Latencia simultánea P50/P95 (ms) |
|---|---:|---:|---:|---:|
| node-a | 0.939 | 34 | 0.30 | 645.09/866.98 |
| node-b | 0.973 | 61 | 3.41 | 1064.65/1197.11 |
| node-c | 0.716 | 97 | 8.30 | 1578.58/2008.40 |
| node-d | 0.826 | 87 | 7.95 | 1312.95/1903.81 |
| node-e | 0.817 | 116 | 10.99 | 1912.86/2504.34 |

Los resultados crudos, cuotas y parámetros están en `raw.csv` y `manifest.json` del mismo directorio. La prueba no altera los límites de CPU ni los modelos de la tesis.
