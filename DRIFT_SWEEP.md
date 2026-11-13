# Experimento complementario: instante de degradación

Este experimento amplía el escenario de la tesis sin reemplazar sus resultados originales. Mantiene cinco nodos, 400 peticiones por estrategia, 14.5 peticiones/s, ventana QUBO de 50 ms, CatBoost histórico y `dimod.SimulatedAnnealingSampler` con las mismas lecturas y barridos. Cambia únicamente el instante programado de degradación de `node-a`: 25 %, 45 % y 65 % de `400 / 14.5` segundos (6.90, 12.41 y 17.93 s).

Se realizan cinco bloques emparejados. En el bloque `b`, las cuatro estrategias y los tres instantes usan los mismos tamaños de tarea y la misma secuencia de llegadas (semilla `42+b`). QUBO usa una semilla del generador aleatorio de Python (`42000+b`), porque esta versión del sampler de referencia de `dimod` usa ese generador y no acepta una opción `seed` directa. El valor histórico por defecto del programa permanece sin fijar. El orden de los tres instantes rota entre bloques para reducir la confusión con cambios de rendimiento del anfitrión.

Cada ejecución guarda CSV y metadatos propios. Si Docker falla, se conservan los bloques terminados y el mismo comando los omite al reanudarse.

## Comandos

Desde el worktree `lb_thesis_timing`, con el mismo entorno Python del proyecto:

```text
python run_drift_sweep.py
python run_drift_sweep.py --execute
```

El primer comando muestra el plan sin ejecutar ni modificar datos. El segundo inicia los trabajadores Docker aislados, corre los 15 escenarios (60 brazos de estrategia), genera `results/drift_sweep_25_45_65/manifest.json` y `report.md`, y apaga esos trabajadores al terminar. Para reanudar tras un fallo se usa exactamente el mismo comando. Los modelos históricos deben estar en `data/` y la imagen local `lb_thesis-node-a:latest` debe existir.

## Lectura de los resultados

El informe presenta tres etiquetas posteriores: llegada programada (comparable con la tesis), decisión comenzada tras aplicar el cambio de CPU y despacho real. Una petición puede llegar antes, decidirse después y despacharse aún más tarde si QUBO acumuló espera. Las decisiones que se solapan con `docker update` se etiquetan como transición y no como posteriores. La columna de Jain efectivo usa 0.4 vCPU para `node-a`. Se calcula Jain por corrida y luego se muestran media y desviación estándar entre corridas; este procedimiento difiere del Jain agregado de la tesis, que aplica la fórmula después de promediar las cargas por nodo. No se deben mezclar esas cifras como si fueran el mismo estimador.

Cinco bloques por instante permiten una prueba de sensibilidad descriptiva. Para afirmar significancia estadística de diferencias pequeñas se necesitaría definir previamente un efecto mínimo relevante y estimar el número de bloques a partir de la variación observada. Variar el instante tampoco aísla por sí solo la causa del cambio: un control sin degradación sería una extensión separada.
