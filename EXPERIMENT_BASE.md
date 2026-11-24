# Base experimental de lb_thesis2

Este repositorio Git independiente se creó a partir del commit `613fac1`
(`thesis-qubo-ablation`) del proyecto `lb_thesis`. Ese commit conserva como
configuración predeterminada la **formulación conjunta QUBO** utilizada en
las comparaciones de la tesis: `MLQuboBatch` con CatBoost, ventana de 50 ms,
cinco nodos heterogéneos y recocido `dimod.SimulatedAnnealingSampler`.
`--qubo-interaction joint` es el valor predeterminado; `independent` existe
solo para la ablación. El límite por sublote es de 8 tareas.

## Perfil vigente para los próximos experimentos

Desde el 24 de noviembre de 2026, las capacidades nominales y cuotas Docker
siguen el orden A=1,00, B=0,80, C=0,65, D=0,50 y E=0,40 CPU. WRR usa los
pesos 100:80:65:50:40. La suma de cuotas pasó de 3,05 a 3,35 CPU; se mantiene
la misma generación de tareas, ventana de 50 ms y tasa por defecto de 14,5
peticiones/s. Las comparaciones con resultados anteriores deben tratarse como
**escenarios distintos**, porque cambió la capacidad agregada del clúster.

Los modelos CatBoost, XGBoost y LightGBM de `data/` se reentrenaron con 1500
tareas en condiciones normales y 750 durante la degradación de A a 0,40 CPU.
Se obtuvieron 2250 observaciones válidas. La validación de CatBoost dio
R²=0,669 y RMSE=64,10 ms; estas cifras describen el nuevo conjunto de datos
y no son una comparación pareada con el modelo antiguo. El archivo
`data/model.cbm` se conserva como artefacto histórico y no se carga en los
experimentos dinámicos.

[HETEROGENEITY_REPORT.md](HETEROGENEITY_REPORT.md) conserva la verificación
anterior, mientras que [HETEROGENEITY_REPORT_CURRENT.md](HETEROGENEITY_REPORT_CURRENT.md)
describe una comprobación preliminar de
las cinco cuotas nuevas. Los resultados antiguos siguen en el historial Git.

## Qué se copió

- Código y archivos Docker del commit limpio `613fac1`, conservando su
  historial Git. La rama inicial aquí se llama `main` y no tiene remoto.
- Modelos entrenados y datos de `data/` de la copia experimental original.
  Esos archivos ahora pueden incluirse en Git; tienen unos 3,2 MB en total.
- Dependencias declaradas faltantes en el proyecto anterior (`dimod`,
  `xgboost` y `lightgbm`), fijadas a las versiones del entorno Python usado.

Los CSV históricos y el entorno virtual de 1,2 GB no se copiaron. Las
salidas de las nuevas pruebas irán a `results/`, que permanece ignorado por
Git hasta que se decida cuáles conservar.

## Aislamiento respecto del proyecto anterior

Solo cambian los identificadores y puertos de infraestructura:

| Recurso | lb_thesis2 |
|---|---|
| Proyecto Docker Compose | `lb_thesis2` |
| Nodo A/B/C | `localhost:25001/25002/25003` |
| Nodo D/E | `localhost:26004/26005` |
| Red de Compose de timing | `lb_thesis2_timing_net` |

El código de asignación, las capacidades nominales, el modelo, la generación
de tareas, la ventana y el instante relativo de drift no se alteraron al
crear esta base. Los contenedores se construyen desde `worker/` de este
repositorio mediante `docker-compose.timing.yml`.

## Preparar y verificar en Windows (PowerShell)

```powershell
cd C:\Users\Admin\Documents\coding\data_systems_2\lb_thesis2
py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
docker compose -f docker-compose.timing.yml -p lb_thesis2 up -d --build
.\venv\Scripts\python.exe run_dynamic_experiment.py --reps 1 --n 400 --rate 14.5 --seed-start 42 --arrival-seed-mode per-rep --solver-seed-start 42000 --fault-node node-a --fault-after-cpus 0.4 --strategies rr wrr argmin qubo_batch
docker compose -f docker-compose.timing.yml -p lb_thesis2 down
```

La corrida anterior es una comprobación de una repetición. Para el diseño
principal de cinco repeticiones, cambiar `--reps 1` por `--reps 5`. La
semilla del solver hace reproducible su secuencia aleatoria, aunque el
estado del clúster y los tiempos de ejecución no son deterministas bit a bit.

## Procedencia de los experimentos previos

- El repositorio original tenía cinco ramas locales: `main`,
  `extreme-scenarios`, `qubo-microbatching`, `thesis-timing-f5136bb` y
  `thesis-qubo-ablation`.
- Los experimentos de drift, medición por fases y ablación se hicieron en
  el worktree `lb_thesis_timing`; sus resultados históricos permanecen allí.
- La comparación más reciente de solucionadores también se hizo allí, pero
  dejó cambios **sin commit** en `balancers/strategies.py` y
  `run_dynamic_experiment.py`, además de scripts y CSV locales. Esos cambios
  no forman parte de esta base limpia.
- La rama principal de trabajo `qubo-microbatching` del repositorio antiguo
  tiene otros cambios locales sin commit. Tampoco se copiaron.

La copia se basó en el commit Git, no en los archivos modificados de un
worktree. Por eso los experimentos nuevos pueden comenzar desde un estado
identificable y separado.
