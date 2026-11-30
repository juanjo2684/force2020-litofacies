# Trabajo paralelo del custodio (no oficial)

Etapas 5 a 8 desarrolladas en paralelo por Juan José Morales, custodio de los datos. **Lo oficial es lo que el equipo publica en `main`.** Esta rama no se integra a `main` sin acuerdo del equipo.

## Reglas con las que se hizo
- Nada se escribió en `equipo/`; se usaron sin cambios `load_split`, `load_partition`, `evaluate`, `strata` y `paired_difference`.
- Sin `evaluate_test` (ni en ensayo) y sin predicciones sobre los pozos de prueba. Un modelo de esta rama solo llega a la prueba si el equipo lo incluye en su lista cerrada.
- Todo el ajuste con los pliegues 1–4; el pliegue 0 como validación fija; decisiones prerregistradas antes de ejecutar.
- MLflow propio (experimentos `paralelo-etapa5` a `paralelo-etapa8`, etiqueta `oficial = false`); la base no está en el repositorio.

## Contenido
- `notebook/Proyecto_Integrador_II.ipynb`: notebook del custodio (368 celdas, con salidas). Necesita los datos de Drive, que no están aquí.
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
