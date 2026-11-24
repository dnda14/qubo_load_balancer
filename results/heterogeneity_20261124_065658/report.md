# Verificación de heterogeneidad de los nodos

Tarea idéntica y CPU-bound: 400000 unidades, 8 solicitudes secuenciales por nodo y 20 solicitudes por nodo con 4 clientes concurrentes por nodo.
Se usó el endpoint `/process` directamente, sin balanceador ni QUBO.
Docker informó 16 CPUs disponibles. Los demás contenedores estaban detenidos al iniciar la prueba.
Cuotas Docker y cgroup coinciden con las declaradas: sí.

| Nodo | Límite declarado / cgroup (CPU) | Latencia aislada P50 (ms) | Rendimiento aislado (req/s) | Velocidad relativa aislada | Rendimiento simultáneo (req/s) | Velocidad relativa simultánea | CPU usada simultánea | Fallos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| node-a | 1.00 / 1.00 | 179.97 | 4.78 | 1.000 | 4.63 | 1.000 | 1.020 | 0 |
| node-b | 0.70 / 0.70 | 283.67 | 3.27 | 0.685 | 2.71 | 0.585 | 0.718 | 0 |
| node-c | 0.45 / 0.45 | 337.63 | 2.90 | 0.606 | 1.99 | 0.429 | 0.455 | 0 |
| node-d | 0.50 / 0.50 | 398.52 | 2.51 | 0.525 | 2.15 | 0.465 | 0.505 | 0 |
| node-e | 0.40 / 0.40 | 474.16 | 1.89 | 0.396 | 1.73 | 0.373 | 0.403 | 0 |

## Lectura de los resultados

El límite de cgroup demuestra que Docker aplicó cuotas distintas; no demuestra que cada nodo tenga un núcleo físico exclusivo.
La prueba aislada comprueba la velocidad observada con el resto de los trabajadores inactivos. La simultánea revela si el rendimiento cambia cuando todos compiten por el mismo host.
Los cocientes de rendimiento son aproximaciones empíricas de capacidad relativa, no equivalencias exactas de vCPU. El trabajo Python también depende del GIL, del periodo de cuota de cgroup, de red local y de la carga del host.

| Nodo | Rendimiento simultáneo / aislado | CPU throttling, eventos | Tiempo throttled (s) | Latencia simultánea P50/P95 (ms) |
|---|---:|---:|---:|---:|
| node-a | 0.969 | 39 | 0.32 | 681.71/904.03 |
| node-b | 0.827 | 73 | 3.40 | 1307.41/1552.17 |
| node-c | 0.686 | 100 | 10.91 | 1509.81/2189.47 |
| node-d | 0.859 | 93 | 8.98 | 1585.11/1896.47 |
| node-e | 0.913 | 116 | 11.36 | 2037.98/2599.83 |

Los resultados crudos, cuotas y parámetros están en `raw.csv` y `manifest.json` del mismo directorio. La prueba no altera los límites de CPU ni los modelos de la tesis.
