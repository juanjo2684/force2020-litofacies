# Etapa 9 — Reproducibilidad en AWS (prerregistro breve, sesión 35, 2026-11-30)

Estado: **APROBADO** (Juan José, 2026-11-30 09:32: "ejecutar"; Learner Lab con 3 h 51 min de sesión y USD 0 de 50 usados). Patrón del curso de Sistemas de Aprendizaje Automático (Labs N0–N2: S3 por capas con `run_id`, manifiestos y reportes de calidad; Glue con núcleo puro y adaptador; Step Functions; pipeline de promoción de SageMaker con compuerta, Batch Transform, validación, registro idempotente y publicación; sin endpoint).

## Acceso verificado (paso 0, CloudShell, 09:28)
- AWS Academy **Learner Lab** (rol asumido `voclabs`), cuenta `637423617828`, `us-east-1`, `LabRole` disponible.
- Responden: Budgets (0 presupuestos), S3 (sin buckets), Glue, Step Functions, SageMaker Pipelines y Model Registry (vacíos).
- Cuotas de SageMaker: no leídas (`TooManyRequestsException`). **Supuesto**: sin GPU; todo en CPU (`ml.m5.large`).

## Decisiones (A1–A10)

| # | decisión |
|---|---|
| A1 | Bucket `force2020-litofacies-637423617828`, versionado, privado (bloqueo de acceso público), cifrado SSE-S3. Prefijos: `raw/`, `curated/`, `features/`, `models/`, `predictions/`, `ml-pipelines/`, `code/`, `_quality/`, `manifests/` |
| A2 | Presupuesto: AWS Budget mensual de USD 20 con aviso al correo de EAFIT al 50% y al 80%, si el Learner Lab lo permite (cambio de configuración: se crea solo con aprobación) |
| A3 | **Raw sin etiqueta de prueba**: curvas originales públicas de FORCE 2020 de los 118 pozos leídas **sin** las columnas de litofacies y confianza (se excluyen al leer y nunca se cargan); etiquetas solo de los 96 pozos del pool, desde `load_split` (archivo aparte); partición `c55dc4d0`. El sellado no sube. Manifiesto de huellas en `manifests/raw/` |
| A4 | **Desviación (09:40, por tiempo)**: la curación de la Etapa 2 no se reimplementa en Glue. El job curated **valida y publica** las curvas curadas del custodio (`load_split(labels=False)`, 118 pozos). Bloqueantes: sin etiqueta, 118 pozos, claves = raw, claves únicas. Observable: por cada curva original, fracción igual, enmascarada o cambiada frente a raw |
| A5 | Features (Glue): `transform` de la Etapa 6 con `representacion.json` (`3cf52a35`; estadísticos de los pliegues 1–4, **no se reajustan**). Control: igual bit a bit a `transform` local |
| A6 | Step Functions `force2020-data-pipeline`: raw → curated → features, con reporte de calidad y manifiesto por `run_id` (patrón Lab 2) |
| A7 | `model.tar.gz` = `cnn_s0.pt` (`4d133cc7`) + `representacion.json` + `inference.py` (transform, CNN y confianza por capa). Primero se prueba local en Colab (CPU), después en SageMaker (contenedor de PyTorch en CPU) |
| A8 | Pipeline de promoción (patrón del Lab 2): reevaluación en el pliegue 0 → compuerta (`cnn_s0` ≥ logística −0.8201 **y** ≥ constante −1.0718) → Batch Transform (pliegue 0 y prueba, sin etiqueta) → validación de predicciones → registro idempotente en el Model Registry (`SHA-256(model.tar.gz)` + versión del código) → publicación → aprobación. Sin endpoint |
| A9 | Control de reproducibilidad: en CPU no se exige huella; se reportan máx. \|Δp\| y concordancia de `y_pred` frente a `pred_prueba_cnn_s0.parquet` (`ff9f8477`) y `pred_pliegue0_cnn_s0.parquet` (`ea453cf0`). Criterio prerregistrado: concordancia ≥ 0.999 y máx. \|Δp\| ≤ 1e-4; si no se cumple, se detiene y se diagnostica |
| A10 | Sin entrenamiento en SageMaker hoy (opcional del prompt; sin GPU y sin tiempo). Al cierre: inventario y apagado o borrado de lo que genere costo |

## Controles
- K-raw: ningún objeto de S3 tiene columnas de litofacies o confianza para los 22 pozos de prueba (se verifica leyendo los esquemas y los pozos de cada archivo de etiquetas).
- K-curated (A4), K-features (A5) y K-repro (A9).
- K-costo: al cierre, ningún endpoint, notebook, Processing job ni Transform job en ejecución.

## Límites
- La compuerta de A8 usa el pliegue 0, que ya se usó en el diseño. Sirve como control de integridad del artefacto, no como estimación de desempeño (esa es la de la prueba, `evaluacion-prueba.md`).
- Las correcciones manuales de `SP` de la Etapa 2 se portan como tabla de configuración; un pozo nuevo real no las tendría.

## Ejecución
- **D0** (09:28): acceso verificado (arriba).
- **D1** (09:37, CloudShell, commit `573698c`): bucket `force2020-litofacies-637423617828` (versionado, privado, SSE-S3); presupuesto `force2020-etapa9` de USD 20 con avisos al 50% y 80%; raw `raw-20261130T143644Z` en estado `succeeded` (tamaño, huella git, filas y pozos iguales a la Etapa 1; 118 pozos); K-raw `True`.
