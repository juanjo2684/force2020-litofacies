# Etapa 9 — Reproducibilidad en AWS

Flujo de la Etapa 9 del proyecto (FORCE 2020, litofacies por pozo) en AWS Academy Learner Lab (`us-east-1`, rol `LabRole`), con el patrón del curso de Sistemas de Aprendizaje Automático (Labs N0–N2). Prerregistro: `docs/paralelo/etapa9-aws.md`. Diagrama: `arquitectura.png`.

## Qué hay aquí

| archivo | qué hace | dónde corre |
|---|---|---|
| `d0_check.py` | identidad, región, `LabRole` y servicios disponibles | CloudShell |
| `d1_bucket.py` | bucket versionado, privado y cifrado; presupuesto de USD 20 con avisos | CloudShell |
| `d1_raw.py` | capa raw: curvas públicas de FORCE 2020 **sin** las columnas de litofacies y confianza; huella git y conteos de la Etapa 1; K-raw | CloudShell |
| `d2_unpack.py` | desempaca el paquete del custodio (curvas curadas sin etiqueta, etiquetas de los 96 pozos del pool, partición, `representacion.json`, `cnn_s0.pt`, referencias); K-raw sobre todo el bucket | CloudShell |
| `glue/curated_job.py`, `glue/features_job.py` | jobs de Glue (Python shell): curated (validación y publicación) y features (`transform` de la Etapa 6) | Glue |
| `stepfunctions/force2020_data_pipeline.asl.json` | orquesta curated → features | Step Functions |
| `d3_data_pipeline.py` | crea o actualiza los jobs y la máquina de estados y ejecuta | CloudShell |
| `model/` | `inference.py` (contrato de SageMaker), `litho_core.py` (CNN, predicción, confianza por capa), `features_core.py` (Etapa 6) | SageMaker y Colab |
| `pipeline/` | pipeline de promoción: reevaluación en el pliegue 0 → compuerta → Batch Transform → validación → registro idempotente → publicación → aprobación | SageMaker Pipelines |

## Cómo reproducir

1. **Colab (cuenta del custodio, CPU)**: celda del paquete → `paralelo/etapa9/traslado/aws_paquete_c9.zip`. Se sube a `s3://force2020-litofacies-<cuenta>/raw/custodio/`. El archivo sellado de la prueba no sale de Drive.
2. **CloudShell**:
   ```bash
   git clone -b paralelo-custodio https://github.com/juanjo2684/force2020-litofacies.git f2020
   cd f2020/paralelo/etapa9/aws
   pip install -r requirements-cloudshell.txt "sagemaker>=2.254.1,<3"
   python3 d1_bucket.py <correo>
   python3 d1_raw.py
   python3 d2_unpack.py <sha256 del zip>
   python3 d3_data_pipeline.py <raw_run_id> <custodio_run_id>
   cd pipeline && python3 upsert_pipeline.py --custodio-run-id <custodio_run_id> --curated-run-id <curated_run_id>
   ```
3. Cada paso escribe `manifests/<capa>/run_id=…/manifest.json` y `_quality/<capa>/run_id=…/quality.json`. Un paso con un control bloqueante en `False` no publica.

## Reglas que se mantienen
- Ningún objeto de S3 contiene la etiqueta de los 22 pozos de prueba (K-raw). La evaluación única de la prueba se hizo una sola vez en Colab (`registro_prueba.json` `28a2c732`) y no se repite en AWS.
- El modelo no se reentrena ni se recalibra en AWS: `cnn_s0` (`4d133cc7`), argmax, T = 1, sin suavizado. La compuerta del pliegue 0 es un control de integridad del artefacto, no una estimación de desempeño.
- En CPU no se exige la huella de las predicciones: se exige concordancia de `y_pred` ≥ 0.999 y máx. |Δp| ≤ 1e-4 frente a las predicciones registradas en GPU.
- Sin endpoint encendido. Al cerrar: ver el inventario de recursos en `docs/paralelo/etapa9-aws.md`.

## Desviación declarada
La curación de la Etapa 2 no se reimplementó en Glue (está repartida en el notebook e incluye correcciones manuales de `SP`). El job curated valida y publica las curvas curadas del custodio: esquema, 118 pozos, claves iguales a raw y sin etiqueta. Además deja en el reporte de calidad qué hizo la curación con cada curva original (igual, enmascarado o cambiado).

## Resultado de la ejecución (2026-11-30)
- Step Functions `force2020-data-pipeline`, ejecución `force2020-20261130T145540Z`: SUCCEEDED (curated y features con todos los controles en `True`, 296 sub-tramos).
- SageMaker `force2020-promotion-pipeline`, ejecución `obqhd3u8sr3i`: los 10 pasos en `Succeeded`. Pliegue 0 = −0.6365736464803491 (igual a la Etapa 7); prueba en CPU con concordancia 1.0 frente a la GPU (máx. |Δp| 5.4e-7).
- Registro: `force2020-litofacies/1`, `Approved`. Predicciones publicadas en `predictions/force2020/environment=staging/conjunto=prueba/run_id=obqhd3u8sr3i/`.
- Inventario de cierre: nada que apagar. Detalle y enmiendas E1–E2 en `docs/paralelo/etapa9-aws.md`.
