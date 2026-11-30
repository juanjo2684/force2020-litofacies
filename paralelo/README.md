# Trabajo del custodio, Etapas 5 a 8 (oficial desde el 30 de noviembre de 2026)

Etapas 5 a 8 desarrolladas por Juan José Morales, custodio de los datos, inicialmente en paralelo al trabajo del equipo.

## Adopción oficial
- El 30 de noviembre de 2026 el equipo (Andrés Velasco, Daniel Pareja, Juan Morales, Santiago Molano y David Gómez) decidió que este trabajo es el oficial y que solo se trabaja con los modelos del custodio.
- Se adoptan los productos tal como quedaron cerrados, sin copiarlos ni recalcularlos: `etapa5/tabla_comparativa.csv` (`a0c92481`), `etapa6/cierre_etapa6.json` (`ba5a13db`), `etapa7/comparacion/cierre_etapa7.json` (`e4f875f8`), `etapa8/cierre/cierre_etapa8.json` (`74a84861`) y el modelo de despliegue `cnn_s0` (`etapa7/cnn_s0.pt`, `4d133cc7`).
- Registro en MLflow: experimento `etapa9`, corrida `adopcion-oficial` (`038e794ceaf44c27a34ee4904e73addf`). Las corridas anteriores (`paralelo-etapa5` a `paralelo-etapa8`) conservan la etiqueta `oficial = false`, con la que se crearon; no se reescriben.
- Las rutas `paralelo/` y `docs/paralelo/` se conservan por trazabilidad.

## Reglas con las que se hizo
- Nada se escribió en `equipo/`; se usaron sin cambios `load_split`, `load_partition`, `evaluate`, `strata` y `paired_difference`.
- Hasta el cierre de la Etapa 8: sin `evaluate_test` (ni en ensayo) y sin predicciones sobre los pozos de prueba.
- Todo el ajuste con los pliegues 1–4; el pliegue 0 como validación fija; decisiones prerregistradas antes de ejecutar.
- MLflow propio; la base no está en el repositorio.

## Prueba (desde la adopción)
- La lista cerrada de modelos y los contrastes se declaran en `docs/paralelo/evaluacion-prueba.md` antes de correr código. La prueba se evalúa una sola vez con `evaluate_test`; `cnn_s0` ya estaba designado por validación y la prueba no elige nada.

## Contenido
- `notebook/Proyecto_Integrador_II.ipynb`: notebook del custodio (378 celdas, con salidas, incluidas las de la Etapa 9: adopción, evaluación única de la prueba y paquete de AWS). Necesita los datos de Drive, que no están aquí.
- `etapa5/` a `etapa8/`: productos de cada etapa (JSON, CSV, figuras y parquet pequeños). Cierres: `etapa6/cierre_etapa6.json`, `etapa7/comparacion/cierre_etapa7.json`, `etapa8/cierre/cierre_etapa8.json`.
- `huellas.json`: sha256 de cada archivo de `etapa5/` a `etapa8/`, calculado sobre los originales de Drive.
- `../docs/paralelo/`: documentos de detalle de cada objetivo (prerregistro, enmiendas y resultados) y el del cierre de la Etapa 8.

## Resultado vigente (Etapa 8)
- Modelo de despliegue: `etapa7/cnn_s0.pt` (CNN 1-D dilatada, campo receptivo 339 filas), decisión por argmax, sin recalibración (T = 1) y sin suavizado.
- Predicciones finales: `etapa7/pred_pliegue0_cnn_s0.parquet`, con confianza por capa en `etapa8/calibracion/intervalos_pliegue0_cnn_s0.parquet`. Son del **pliegue 0 (validación)**, no de la prueba.

## Lo que no está y por qué
- Los otros 32 modelos `.pt`, los checkpoints y las demás predicciones del pliegue 0 (≈ 940 MB): sus huellas están en los cierres y en las configuraciones de cada etapa.
- Cachés `.npz` de la saliencia, `oof_*.parquet` y el modelo `.joblib` de la Etapa 5: pesados o intermedios.
- `mlflow.db` y sus artefactos.
- Datos curados, consolidado, archivo de trabajo y archivo sellado de la prueba: quedan en la carpeta del custodio.

## Versiones
Ver `requirements-paralelo.txt` (las usadas en Colab con GPU T4).
