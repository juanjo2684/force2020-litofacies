# Etapa 9 — Reproducibilidad en AWS (prerregistro breve, sesión 35, 2026-11-30)

Estado: **EJECUTADO** (D0–D5 completos el 2026-11-30; aprobado por Juan José a las 09:32: "ejecutar"; Learner Lab con 3 h 51 min de sesión y USD 0 de 50 usados). Patrón del curso de Sistemas de Aprendizaje Automático (Labs N0–N2: S3 por capas con `run_id`, manifiestos y reportes de calidad; Glue con núcleo puro y adaptador; Step Functions; pipeline de promoción de SageMaker con compuerta, Batch Transform, validación, registro idempotente y publicación; sin endpoint).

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
- **Paquete del custodio** (Colab, 09:52): `aws_paquete_c9.zip` `5de7c6e7…`, 261.1 MB. Curvas: 1,429,694 filas × 45 columnas, 118 pozos, sin etiqueta. Etiquetas: 1,186,776 filas de los 96 pozos del pool. Sin etiqueta de prueba. Subido a mano a `raw/custodio/` por la consola de S3.
- **Prueba local en Colab** (A7 y A9, CPU, torch 2.14.1, código del commit `31f34ec`): pliegue 0 y prueba con concordancia de `y_pred` 1.0 y máx. |Δp| 5.1e-7 y 4.8e-7; capas 5,240 y 5,703, iguales a las registradas.
- **D2** (CloudShell): `custodio-20261130T145451Z` en estado `succeeded` (huellas, sin etiqueta, 118 pozos, etiquetas sin pozos de prueba, 96 pozos); K-raw en todo el bucket: ninguna etiqueta de prueba.
- **D3** (Step Functions `force2020-data-pipeline`, ejecución `force2020-20261130T145540Z`, código `55fb243`): **SUCCEEDED**. `curated-20261130T145540Z` con los 4 controles bloqueantes en `True`; `features-20261130T145540Z` con 4/4 en `True` y 296 sub-tramos.
- **D4** (SageMaker Pipelines `force2020-promotion-pipeline`; primera ejecución con `model.tar.gz` `3fda2176…`, segunda con `8733ec42…`, mismos pesos y mismo código de inferencia):
  - Reevaluación en el pliegue 0: **−0.6365736464803491**, idéntico al registrado en la Etapa 7. Reproducción frente a `ea453cf0`: concordancia 1.0 y máx. |Δp| 6.6e-7.
  - Compuerta superada: lift +0.1835 frente a la logística y +0.4352 frente al constante.
  - Batch Transform de los 22 pozos de prueba (CPU, `ml.m5.large`): validación `passed` (242,918 filas, 22 pozos, claves únicas, suma 1, argmax = `y_pred`, sin etiqueta). **Reproducibilidad frente a la GPU** (`ff9f8477`): concordancia de `y_pred` 1.0 y máx. |Δp| 5.4e-7. Confianza por capa: alta 55.4%, media 20.9%, baja 23.7% (= Colab).
  - Primera ejecución (`14v3gp32gxwt`): falló en `RegisterPendingModelIdempotently` con `ValidationException`, porque un valor de `CustomerMetadataProperties` tenía paréntesis y una coma (**error de Claude**, enmienda E1 de AWS). No se registró ni se publicó nada. Corregido en `e7c4b8d` y relanzado el pipeline completo con la nueva versión de código; no se parcheó el código de la ejecución anterior.
  - Segunda ejecución (`obqhd3u8sr3i`, código `e7c4b8d-5b9411e5e4f1`): **los 10 pasos en `Succeeded`**. Reevaluación −0.6365736464803491 y reproducción del pliegue 0 iguales a la primera; Batch Transform con concordancia 1.0 y máx. |Δp| 5.4e-7 frente a `ff9f8477`; validación `passed` con los 8 controles en `True`. Registro: `force2020-litofacies/1`, acción `created`, `artifact_sha256` `8733ec42…`. Publicación en `predictions/force2020/environment=staging/conjunto=prueba/run_id=obqhd3u8sr3i/` (`predictions.parquet` 19.7 MB, `prediction_validation.json`, `registration.json`). Aprobación: `force2020-litofacies/1` en `Approved` / `Completed` (paso `ApproveRegisteredModel`, después de publicar). Sin endpoint.
  - **Enmienda E2 de AWS (error de Claude, sin consecuencias):** `upsert_pipeline.py` reempaquetaba `model.tar.gz` con las fechas de descarga, así que su SHA-256 cambiaba en cada ejecución aunque el contenido fuera el mismo (`3fda2176` → `8733ec42`). Como la llave del registro idempotente (A8) es ese SHA-256 más la versión del código, una reejecución con el mismo código habría registrado una versión duplicada. No ocurrió: solo existe la versión 1. Corregido en `4d57f54` con un tar determinista (sin fechas, dueños ni nombre en la cabecera gzip; probado: mismo contenido → mismo hash, contenido distinto → hash distinto). La versión 1 queda registrada con el hash del empaquetado anterior; la próxima ejecución creará la versión 2, porque cambia la versión del código, y desde entonces las reejecuciones reutilizan el paquete. **No verificado en AWS**: comprobar la reutilización exige dos ejecuciones más; se omitió por decisión de Juan José (2026-11-30).
- **D5, inventario de cierre** (`d6_inventario.py`, 16:02 UTC): sin endpoints, notebooks, ni jobs de processing, transform, training o Glue en curso (`nada que apagar: True`). Quedan inactivos y sin costo por hora: el bucket (142 objetos; almacenamiento del orden de centavos al mes), los jobs de Glue `force2020-curated` y `force2020-features`, la máquina de estados `force2020-data-pipeline`, el pipeline `force2020-promotion-pipeline`, dos modelos de SageMaker (uno por ejecución) y el grupo `force2020-litofacies`. Se conservan porque son el producto reproducible; borrarlos no ahorra nada relevante. Job de entrenamiento en SageMaker (D6) omitido por A10.

## Plan de monitoreo y reentrenamiento (producto de la hoja de ruta; aprobado por Juan José el 2026-11-30 a las 11:53)
- **Qué se vigila en cada lote de pozos nuevos** (todo sin etiqueta, desde las salidas del Batch Transform y del job de features):
  1. Proporción del espesor en confianza baja por pozo. Referencias: pliegue 0 21.9%, prueba 23.7%. Alerta si un pozo pasa de 40%.
  2. Curvas ausentes con peso en la decisión (Etapa 8, saliencia: `NPHI` −0.25 y `PEF` −0.04 al ocluirlas). Alerta si falta `NPHI` o `PEF` en todo el pozo.
  3. Fracción de valores recortados a ±10 y de huecos interpolados por curva, frente a los pliegues 1–4 (perfil de `representacion.json`).
  4. Puntaje autoestimado: costo esperado con las propias probabilidades (Etapa 8), que solo sirve para comparar entre lotes.
- **Referencia del problema de generalización**: la brecha medida entre pozos vistos en el diseño y no vistos (pliegue 0 −0.637 frente a la prueba −0.807 en `cnn_s0`). Una caída mayor que esa en pozos nuevos etiquetados indica un cambio de dominio, no ruido.
- **Criterio de reentrenamiento**: cuando lleguen pozos etiquetados nuevos (al menos 10, del orden de un pliegue), se reentrena con la misma configuración. Antes de reemplazar al modelo actual, el candidato pasa por la misma compuerta del pipeline, aplicada a esos pozos nuevos como conjunto de validación, y queda registrado como una versión nueva en `force2020-litofacies`. El modelo reentrenado con los 118 pozos actuales queda documentado como **no evaluado** (protocolo §4): no hay prueba disponible para él.
