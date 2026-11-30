# Etapa 6 — Objetivo específico 3: normalización ajustada solo con entrenamiento (CERRADO, 2026-11-21)

Sesión 24, 2026-11-21, con Claude. Sección 6.3 del notebook del custodio. **Trabajo paralelo, no oficial**: la Etapa 6 oficial la desarrolla el equipo. Reglas de la sesión 18: nada en `equipo/`, todo en `paralelo/etapa6/`, sin `evaluate_test` ni en ensayo, sin predicciones sobre los pozos de prueba, MLflow propio (`paralelo-etapa6`) con `oficial = false`, rama propia en el repositorio.

**Resumen:**

| elemento | resultado |
|---|---|
| escala persistida (`representacion.json`, `3cf52a35`) | reproducida exactamente desde `load_split(pliegues 1–4, labels=False)` (952,180 filas, 76 pozos); con el pliegue 0 la mediana se mueve hasta 0.054 escalas (control negativo con poder) |
| aplicación por canal | 0–10 escala global + recorte; 11–13 solo recorte; 14–41 y canal 43 binarios sin escalar (exacto, bit a bit) |
| escalado por pozo (`SP`, `SGR`, `DTS`) | cada pozo solo con sus filas: mediana 0 y 1.4826·MAD = 1 (< 1e-15) y recálculo idéntico desde la curva base; presentes en 60 / 12 / 36 de 96 pozos |
| estimador y recorte | se mantienen: recorte ≤ 0.86% por canal; desviación de z 0.80–2.01; la sal no se recorta |
| contrato | `transform(df, rep)` lee solo el JSON y reproduce `F` bit a bit en el pool y en un pozo solo; prueba solo estructura |
| hallazgos | `DRHO`: cociente 1.124 con solo los pliegues 1–4 (0.996 con los 118) — decisión de la Etapa 2 frágil, no se cambia; `SGR` ausente en los pliegues 0 y 1; `RMIC_log10` escala inestable (−18% a +24%); pliegue 0 algo más arcilloso (GR, NPHI, DTC) |
| productos | `paralelo/etapa6/normalizacion.json` (`b8bbd53f`); MLflow `paralelo-etapa6` / `normalizacion` `a03ccb9ba15742ed8b4ca71992e9ca32` |
| controles | los 7 cumplidos |
| predicciones | 4 de 6 cumplidas (P2 y P6 fallan; P6 mal calibrada, registrado antes de correr) |

## Estado de partida (revisión de la sesión 24)

- Notebook: 255 celdas; 6.1 (238–245) y 6.2 (247–252) completas con salidas iguales a sus documentos; encabezado `## 6.3` (253) y una celda de código vacía (254).
- La escala ya está ajustada con todas las filas de los pliegues 1–4 y persistida en `paralelo/etapa6/representacion.json` (`3cf52a35`, sesión 22). Este objetivo la verifica formalmente y deja el contrato de transformación; no la reajusta.
- Repositorio del equipo: `main` = `58c34af`, sin Etapa 6 oficial, sin rama paralela, sin `mlflow` en `requirements.txt` (clonado el 2026-11-21). Curso de Aprendizaje Profundo sin cambios (`6ebcff2`).
- Curso de Aprendizaje Profundo: 2.1 y 2.3 (estandarizar con media y desviación solo de entrenamiento; la inicialización supone varianza 1; normalización por lote en `train()` frente a `eval()`), 2.4 y S06 (normalización por capa), **2.6** (`StandardScaler` solo con entrenamiento y solo sobre las numéricas; los indicadores 0/1 quedan como están; el checkpoint guarda `mean`/`scale`; `predict_raw` desde filas crudas con consistencia > 99.9% y contrato), 5.1 y 5.6 (estadísticos solo del pasado; `log1p`; `mu`/`sd` en el checkpoint). No trata escalas robustas ni recorte de entradas.
- Estadística: ec. 2.33–2.34 (log y Box–Cox estabilizan la varianza); diapositivas de QRM (colas pesadas, leptocurtosis). No se encontraron estimadores robustos de escala. Sistemas de Aprendizaje Automático: sin material de clase en el proyecto (las rúbricas piden versionado y monitoreo de deriva).

### Inconsistencias registradas

1. La celda 3 de la 6.2 (opcional) sobrescribe `X` (matriz cruda de curvas de la 6.1) con un tensor, además de `short` y `k`. Las celdas de este objetivo no dependen de `X` (usan `X_df` → `Xr`).
2. El recorte ±10 se aplica también a los 3 canales escalados por pozo (`build_features` recorta las 14 curvas); igual que en la logística (recorte de `SP_scaled` 0.18–1.03%), pero la bitácora no lo explicitaba.
3. La escala se ajustó incluyendo las 3,944 celdas interpoladas (`fit_scale` sobre `X` después de `interpolate_gaps`); igual que en la logística. Efecto medido en D1 (< 0.004 escalas).
4. La Etapa 2 define 13 curvas \"globales\"; el modelo usa 11 (`CALI` y `DCAL` quedaron fuera en la sesión 18 como estado del pozo). \"Aplicar la normalización de la Etapa 2\" cubre 11 de 13.
5. `representacion.json` no registra la procedencia de las 3 escaladas por pozo (Etapa 2: mediana y 1.4826·MAD por pozo, `SP_scaled` desde `SP_corrected`). Documentada en `normalizacion.json`.
6. Los cocientes entre/intra-pozo de la Etapa 2, que decidieron global o por pozo, usaron las curvas sin etiqueta de los 118 pozos antes de la partición (aceptado en la sesión 15). Declarado como límite y contrastado en D4: con solo los pliegues 1–4, `DRHO` cruza el umbral.

## Decisiones (aprobadas por Juan José el 2026-11-21)

| # | decisión | valor | criterio |
|---|---|---|---|
| 1 | qué se verifica | reproducción exacta de la escala persistida; solo entrenamiento (con control negativo); aplicación canal por canal; escalado por pozo; recorte; contrato de transformación | la escala ya existe; se demuestra, no se reajusta |
| 2 | estimador y recorte | se mantienen mediana y 1.4826·MAD de los pliegues 1–4 y recorte ±10 | misma entrada que la logística (el contraste aísla el modelo); media y desviación se deformarían con colas reales (barita en `PEF` hasta 383, sal en `RDEP`); se comprueba con criterios solo de entrenamiento |
| 3 | escalado por pozo | `SP_scaled`, `SGR_scaled`, `DTS_scaled` de la Etapa 2 sin cambios; se verifica que cada pozo usa solo sus filas | sin parámetros entre pozos; para un pozo nuevo requiere el pozo completo (inferencia por lote) |
| 4 | orden | log10 y escalado por pozo (Etapa 2) → `interpolate_gaps` en esa representación → escala global → recorte → relleno 0 + indicador | la interpolación va después del log (Etapa 3) y conmuta con las escalas afines |
| 5 | canales binarios | indicadores de faltante, de interpolado y canal 43 de fila real sin escalar | binarios; curso 2.6 |
| 6 | consistencia | una función `transform(df, rep)` que lee solo el JSON reproduce `F` en entrenamiento, pliegue 0, un pozo solo y prueba (solo estructura) | contrato entrenamiento–servicio; insumo para la Etapa 9 |
| 7 | desplazamiento | se mide sin etiqueta entre pliegues 0–4 (nunca en la prueba); no se adapta nada | la referencia de monitoreo sale solo de los pliegues 1–4 |
| 8 | productos | `paralelo/etapa6/normalizacion.json` (verificación, procedencia, perfil de referencia de entrenamiento) y corrida MLflow `normalizacion`; `representacion.json` no se modifica | versionado de la transformación |

**Queda para la Etapa 7**: normalización por lote o por capa dentro de la red (sin el relleno; `eval()` al predecir); normalización por instancia o por secuencia sobre las curvas globales equivaldría a escalar por sub-tramo y contradice la Etapa 2 (debe declararse si se usa); ocultar curvas al azar como aumento. **Objetivo 4**: pesos por pozo y clase. **Etapa 9**: monitoreo con el perfil de referencia; las correcciones manuales de `SP` de la Etapa 2 (4 pozos y el tramo de `16/10-3`) no se pueden reproducir en un pozo nuevo (diferencia entrenamiento–servicio declarada).

## Prerregistro (escrito antes de ejecutar código; no se modificó después)

### Datos y frontera
- Se parte de las celdas 1–4 de la 6.1 y 1–2 de la 6.2. Carga nueva solo con `load_split(..., labels=False)`. Ninguna celda lee el curado, el consolidado ni el sellado. Las celdas nuevas no usan `y_all`.
- Estadísticos solo con filas de los pliegues 1–4. El pliegue 0 entra solo con curvas, como diagnóstico, y no informa ninguna decisión. La prueba solo en el control 6 (estructura, `labels=False`), sin calcular estadísticos ni distribuciones, y se borra al terminar.
- Nada de lo observado mueve W, G_max, L, S, m, la lista de curvas, el estimador ni el recorte. Ningún diagnóstico reabre la decisión global/por pozo de la Etapa 2, aunque una curva cruce el umbral 1.0.

### Controles de aceptación
1. **Reproducción**: mediana y escala recalculadas desde `load_split(pliegues 1–4, labels=False)` con `interpolate_gaps` = valores de `representacion.json` = valores en memoria (igualdad exacta); huella `3cf52a35`; curvas, recorte y G_max del JSON = los de la 6.1.
2. **Solo entrenamiento**: control negativo con poder — ajustar con pliegues 1–4 más pliegue 0 da una escala distinta.
3. **Aplicación por canal** (pool completo): canales 0–10 = recorte de (x − mediana)/escala en las celdas observadas; canales 11–13 = recorte de x (sin escala global); faltantes = 0 en los canales 0–13; canales 14–27 = indicador de faltante; 28–41 = indicador de interpolado; canal 43 = 1 en filas reales y 0 en relleno, canales 0–41 de la entrada = `F` (muestra de 200 entradas, semilla 0). Control negativo: los canales 0–10 no son iguales a x sin escalar.
4. **Escalado por pozo**: en cada pozo del pool y en cada una de las 3 curvas, sobre las filas originales (no interpoladas) observadas, mediana = 0 y 1.4826·MAD = 1 (tolerancia 1e-6); y la columna = (base − mediana del pozo)/(1.4826·MAD del pozo), recalculada agrupando por pozo desde `SP_corrected`, `SGR` y `DTS` (tolerancia 1e-9 relativa).
5. **Recorte**: |z| ≤ 10 en todo `F`; fracción recortada por canal reportada en entrenamiento.
6. **Contrato**: `transform(df, rep)` lee solo el JSON y reproduce `F` bit a bit en el pool (pliegues 0–4) y en un pozo del pliegue 0 transformado solo; en la prueba (sin etiqueta) produce un arreglo finito en [−10, 10] de 42 columnas con las filas de `load_split`.
7. **Cierre**: `scan_notebook` limpio después de `# 5.`; `registro_ensayo.json` con 5 entradas, sin `registro_prueba.json`; `equipo/` con los mismos 7 archivos; huellas `61bd7ebf`, `bff2c775`, `3cf52a35`, `551de5e8` y `a0c92481` intactas.

### Diagnósticos (sin decisión)
- D1. Escala ajustada sin las celdas interpoladas frente a la persistida.
- D2. Desviación estándar y curtosis de z por canal (filas observadas de entrenamiento); cociente desviación / escala robusta.
- D3. Estabilidad: escala reajustada dejando fuera cada pliegue de entrenamiento (4 ajustes); cambio de la mediana en unidades de escala y cociente de escalas.
- D4. Cociente entre/intra-pozo (definición de la Etapa 2) recalculado solo con los pozos de los pliegues 1–4.
- D5. Desplazamiento sin etiqueta: por canal, mediana entre pozos de la mediana por pozo de z, por pliegue (0–4), con la escala de los pliegues 1–4; tasa de faltante por pliegue. El pliegue 0 se compara con el rango de los pliegues 1–4.
- D6. Número de filas observadas por pozo en las 3 curvas escaladas por pozo (pozos con menos de 339 filas, solo reporte).

### Predicciones (confianza moderada)
- P1. Ningún canal supera 2% de celdas recortadas entre sus celdas observadas de entrenamiento; las mayores, `DRHO` y `SP_scaled`.
- P2. D1: cambio de mediana ≤ 0.001 escalas y de escala ≤ 0.2% en las 11 globales.
- P3. D2: desviación de z entre 0.7 y 3.0 en los 14 canales.
- P4. D3: cambio de mediana ≤ 0.3 escalas en las 11 globales.
- P5. D4: ninguna curva cruza 1.0 respecto de la Etapa 2, salvo posiblemente `DRHO` (confianza baja).
- P6. D5: el pliegue 0 cae dentro del rango de los pliegues 1–4 en al menos 9 de las 11 globales.

**Anotación antes de correr el bloque 3 (no modifica la regla)**: al probar el código con datos sintéticos se vio que P6 está mal calibrada: con pliegues intercambiables, la probabilidad de que el pliegue 0 caiga dentro del rango mínimo–máximo de otros 4 es 3/5 (≈ 6.6 de 11 esperadas), no ≥ 9. Se dejó como estaba escrita; un fallo de P6 no indica por sí solo un desplazamiento anómalo.

### Reglas de lectura
- Un control fallido detiene el objetivo hasta encontrar la causa; un fallo en el control 1, 2 o 4 se trata como posible fuga o error de la Etapa 2, no como parámetro a ajustar.
- Un control negativo que no falla invalida su control positivo.
- Los diagnósticos no cambian la representación; lo que sugieran se registra para la Etapa 7 (arquitectura) o la Etapa 9 (monitoreo).

## Resultados por bloque

Todos los bloques con teoría previa (intuición, ejemplo de 5 datos, esquema); lógica de los bloques 1–5 probada antes con datos sintéticos (el control 1 y MLflow no, por depender de los datos reales y de Colab).

### Bloque 1 — controles 1–3 y D1

- **Control 1 cumplido**: `load_split(pliegues 1–4, labels=False)` (952,180 filas, 76 pozos) → `interpolate_gaps` → mediana y escala idénticas (igualdad exacta) al JSON y a la memoria; huella `3cf52a35`; curvas, recorte y G_max iguales.
- **Control 2 cumplido**: con el pliegue 0 la mediana se mueve hasta 0.054 escalas (el control negativo tiene poder).
- **Control 3 cumplido**: canales 0–10 = recorte de la escala global; 11–13 = recorte de x; faltantes = 0; 14–27 = faltante; 28–41 = interpolado; canal 43 correcto en 200 entradas de `MarginCrops`; negativo (globales sin escalar) distinto.
- **D1 / P2 falla**: sin las celdas interpoladas, la mediana se mueve ≤ 0.0039 escalas y la escala ≤ 0.46% (`PEF_log10` 0.0039 / −0.46%; `RSHA_log10` 0.0029 / −0.41%; resto ≤ 0.0005 / 0.08%). Las celdas interpoladas, entre dos vecinas, se concentran cerca del centro y estrechan la MAD algo más de lo estimado; `PEF` y `RSHA` son las de más huecos cortos (2,069 y 953 celdas). Efecto práctico nulo; la escala no cambia (regla prerregistrada).

### Bloque 2 — control 4 y D6

- **Control 4 cumplido**: en cada uno de los pozos del pool con la curva, mediana de z ≤ 8.1e-16 y |1.4826·MAD − 1| ≤ 8.9e-16; recálculo desde `SP_corrected`/`SGR`/`DTS` agrupando por pozo con diferencia relativa 0; ninguna celda escalada sin su curva base ni curva base sin escalar. Cada pozo usó solo sus filas; la Etapa 2 no enmascaró nada después de escalar.
- **D6**: `SP_scaled` en 60 de 96 pozos (mínimo 1,945 filas, mediana 13,246), `SGR_scaled` en 12 (1,100; 3,918), `DTS_scaled` en 36 (241; 4,641). Un solo pozo con menos de 339 filas: `32/2-1` (`DTS`, 241).

### Bloque 3 — control 5 y D2–D5

- **Control 5 cumplido**: |z| ≤ 10 en todo `F`.
- **Recorte y D2** (filas observadas de los pliegues 1–4; pliegue 0 entre paréntesis): `SP_scaled` 0.861% (0.428), `DRHO` 0.791% (0.402), `PEF_log10` 0.204% (0.062), `SGR_scaled` 0.048% (sin filas en el pliegue 0), `GR` 0.019% (0.022), resto 0. Desviación de z: `DTC` 0.80, `RHOB` 0.88, `NPHI` 0.96, `GR` 1.03, `RMIC_log10` 1.03, `RXO_log10` 1.11, `DTS_scaled` 1.18, `SGR_scaled` 1.21, `RMED_log10` 1.23, `RSHA_log10` 1.32, `RDEP_log10` 1.38, `PEF_log10` 1.62, `SP_scaled` 1.85, `DRHO` 2.01. Curtosis en exceso: `RDEP_log10` 11.1 (sal), `SP_scaled` 10.2, `PEF_log10` 7.9, `GR` 7.1, `DRHO` 6.4, `SGR_scaled` 5.8, `RSHA_log10` 4.9, `RMED_log10` 3.0, `RXO_log10` 2.0, `DTS_scaled` 1.9, `RMIC_log10` 0.6, `RHOB` 0.3, `NPHI` −0.2, `DTC` −1.0 (distribución plana o bimodal). P1 y P3 cumplidas.
- **D3** (dejar un pliegue de entrenamiento fuera): cambio máximo de mediana `RMIC_log10` 0.271 escalas (escala −17.7% a +23.8%), `GR` 0.133, `RHOB` 0.102, `RSHA_log10` 0.082, `RXO_log10` 0.076 (escala −9.2% a +16.1%), resto ≤ 0.065. P4 cumplida por poco.
- **D4** (cociente con solo los pliegues 1–4 frente a la Etapa 2 con 118 pozos): `DRHO` **0.996 → 1.124 (cruza)**; `GR` 0.843 → 0.734, `RHOB` 0.703 → 0.682, `NPHI` 0.618 → 0.597, `DTC` 0.619 → 0.510, `RSHA_log10` 0.687 → 0.702, `RMED_log10` 0.738 → 0.698, `RDEP_log10` 0.730 → 0.685, `RMIC_log10` 0.689 → 0.562, `RXO_log10` 0.572 → 0.599, `PEF_log10` 0.743 → 0.781, `SGR` 1.321 → 1.348, `DTS` 1.383 → 1.288. P5 cumplida tal como fue escrita.
- **D5** (mediana entre pozos de la mediana por pozo de z; pliegues 0 / 1 / 2 / 3 / 4): fuera del rango de los pliegues 1–4 `GR` 0.562 (−0.108, 0.397, −0.237, 0.504), `NPHI` 0.154 (0.086, −0.074, 0.007, −0.236) y `DTC` 0.222 (0.042, −0.063, 0.055, −0.247); las otras 8 globales dentro. **P6 falla** (8 de 11; esperado al azar ≈ 6.6, ver anotación). Faltante por pliegue: el pliegue 0 tiene menos faltantes en `RHOB` (8.0% frente a 7.5–17.0%), `NPHI` (25.8 frente a 28.7–41.1), `RMED_log10`, `DTC` y `RXO_log10` (62.2 frente a 58.0–96.4); **`SGR_scaled` 100% faltante en los pliegues 0 y 1** (94.0 / 90.1 / 90.3% en 2–4).

### Bloque 4 — control 6

- **Control 6 cumplido**: `transform(df, rep)` (todos sus parámetros desde `representacion.json`; solo `interpolate_gaps`, sin parámetros, se reutiliza) reproduce `F` bit a bit en los pliegues 0–4 cargados con `load_split(labels=False)`, con las mismas filas en el mismo orden; `15/9-13` (pliegue 0) transformado solo = sus filas de `F`; prueba sin etiqueta: 242,918 × 42, finita, |z| ≤ 10, 22 pozos; sin estadísticos; borrada de memoria.

### Bloque 5 — productos y MLflow

- `paralelo/etapa6/normalizacion.json` (**`b8bbd53f`**): huella de `representacion.json`; procedencia (globales, por pozo con su curva base, orden de los pasos, canales sin escalar, contrato); controles 1–6; diagnósticos D1–D6; **perfil de referencia de los pliegues 1–4** (cuantiles 1/5/50/95/99 de z por canal, cuantiles 5/50/95 entre pozos de la mediana por pozo, pozos con cada curva, % de faltante); versiones de numpy y pandas. `representacion.json` no se modificó.
- MLflow: experimento `paralelo-etapa6`, corrida `normalizacion` **`a03ccb9ba15742ed8b4ca71992e9ca32`** (`tipo = datos`, `oficial = false`, huellas de partición, trabajo, `representacion.json` y notebook, `version_modulos = 58c34af`; métricas `datos_` sin `cv_`/`val_`; artefacto `normalizacion.json`); base copiada a `paralelo/mlflow/mlflow.db`. **No re-ejecutar la celda 5b.**
- **Error de Claude registrado**: la primera versión de la celda 5a, entregada sin probar, definía una función auxiliar llamada `tab`, el mismo nombre de la tabla del control 4; se ejecutó y sobrescribió `tab` (pudo además escribir un `normalizacion.json` provisional). Juan José borró esa celda; se re-ejecutó la celda del bloque 2 (mismos resultados) y la 5a corregida (función `as_json`), que sobrescribió el JSON. Sin consecuencia en los productos (huella final `b8bbd53f`; MLflow corrido una sola vez después).

### Bloque 6 — cierre

- **Control 7 cumplido**: `scan_notebook` después de `# 5.` → `[]`; `registro_ensayo.json` con 5 entradas, sin `registro_prueba.json`; `equipo/` con los mismos 7 archivos; huellas `61bd7ebf`, `bff2c775`, `3cf52a35`, `551de5e8`, `b8bbd53f` y `a0c92481` (tabla comparativa) intactas.

### Revisión de las predicciones

| predicción | resultado | estado |
|---|---|---|
| P1 recorte ≤ 2%; mayores `DRHO` y `SP_scaled` | 0.86% `SP_scaled`, 0.79% `DRHO` | cumple |
| P2 D1 ≤ 0.001 escalas y ≤ 0.2% | 0.0039 escalas, 0.46% (`PEF_log10`) | falla (efecto nulo en la práctica) |
| P3 desviación de z en [0.7, 3.0] | 0.80–2.01 | cumple |
| P4 D3 ≤ 0.3 escalas | 0.271 (`RMIC_log10`) | cumple |
| P5 ninguna cruza salvo posiblemente `DRHO` | solo `DRHO` (1.124) | cumple |
| P6 pliegue 0 en rango en ≥ 9 de 11 | 8 de 11 | falla (mal calibrada; ≈ 6.6 esperadas) |

## Lectura

1. **La escala persistida es la que debía ser**: sale solo de los pliegues 1–4, se reproduce exactamente desde una carga independiente y se aplica solo a los 11 canales globales; los 3 por pozo solo se recortan y los binarios (incluido el canal 43) no se tocan. No hay fuga entre conjuntos en la normalización.
2. **Mediana + 1.4826·MAD y recorte ±10 son adecuados para una red**: entradas de orden unidad, recorte < 1% en cualquier canal y solo en colas físicas (barita fuerte en `PEF`; `DRHO` y `SP` con colas gruesas); la sal (`RDEP` z ≈ 9.7) llega sin recortar. Se mantienen; la entrada es la misma que la de la logística.
3. **`DRHO` está en el filo de la regla global/por pozo**: 0.996 con los 118 pozos y 1.124 con los 76 de entrenamiento. La decisión de la Etapa 2 dependía de los pozos de prueba (curvas sin etiqueta, antes de la partición). No se cambia (regla prerregistrada; el umbral 1.0 es propio y una curva que oscila alrededor de él admite ambas opciones); queda como límite declarado y como sensibilidad posible para la Etapa 7.
4. **`SGR` no existe en la validación**: solo 12 pozos de los pliegues 2–4 la tienen; la búsqueda de hiperparámetros en el pliegue 0 no puede juzgar su aporte y el canal se acerca a una marca de identidad de pocos pozos.
5. **El pliegue 0 es algo más arcilloso y tiene una suite más completa** que el entrenamiento (GR, NPHI y DTC por encima del rango; menos faltantes en `RHOB`, `NPHI`, `RXO`): composición, no desplazamiento de herramienta; no se corrige nada.
6. **`RMIC_log10` y `RXO_log10` tienen las escalas menos estables** (85% y 77% de faltante): primeros candidatos a alarma de deriva en la Etapa 9.

## Productos de la hoja de ruta que aporta este objetivo

| producto (Etapa 6) | aporte del objetivo 3 | estado |
|---|---|---|
| pipeline reproducible del dataset curado a los tensores | `transform(df, rep)` + `representacion.json` + `normalizacion.json` (procedencia y orden de los pasos) | normalización verificada y contrato listo desde el dato curado |
| verificación explícita de ausencia de fuga entre particiones | controles 1, 2, 4 y 7 | cumplido para la normalización |
| conjuntos listos para entrenar | misma `F` para entrenamiento, validación y prueba (estructura) | listo; desbalance en el objetivo 4 |

## Implicaciones

- **Objetivo 4 (desbalance)**: sin cambios por este objetivo; peso final por fila = (1/cobertura) × pozo × clase, solo con los pliegues 1–4.
- **Etapa 7**: (1) la normalización interna de la red (por lote o por capa) excluye el relleno y usa `eval()` al predecir; no se recalculan estadísticos con validación; (2) normalización por instancia o por secuencia sobre las curvas globales equivale a escalar por sub-tramo: si se usa, declararla como desviación de la Etapa 2; (3) `SGR` ausente en el pliegue 0: su aporte no se puede validar; considerar ocultar curvas al azar como aumento (también por la dependencia de `PEF`, Etapa 5 objetivo 3); (4) `DRHO` por pozo como sensibilidad posible, solo si se declara antes; (5) las desviaciones de z (0.8–2.0) no requieren ajuste de inicialización.
- **Etapa 8**: el pliegue 0 es algo más arcilloso y con suite más completa que el entrenamiento: leer sus métricas con esa composición en mente.
- **Etapa 9**: el contrato empieza en el dato curado; desde el LAS crudo hay que reproducir máscaras físicas, rachas congeladas, log10 y escalado por pozo; las correcciones manuales de `SP` (4 pozos y `16/10-3`) y las exclusiones de pozo (`DRHO` en `36/7-3` y `31/4-10`) no se aplican solas a un pozo nuevo (diferencia entrenamiento–servicio declarada); las 3 curvas por pozo exigen el pozo completo (inferencia por lote; la predicción cambia si el pozo se profundiza) y un pozo con un tramo corto de `DTS` (como `32/2-1`, 241 filas) tiene escala inestable; el perfil de referencia de `normalizacion.json` es la base del monitoreo de deriva (mediana por pozo fuera de P5–P95 de entrenamiento como primera alarma).

## Celdas del notebook (sección 6.3, todas nuevas)

1. Controles 1–3 y D1 (define `rep`, `Xr`, `miss`, `G`, `med_v`, `med_n`, `scale_n`).
2. Control 4 y D6 (define `tab`, `short_wells`, `wells`).
3. Control 5 y D2–D5 (define `d`, `d3`, `d4`, `shift`, `miss_rate`).
4. `transform` y control 6 (define `one`).
5a. `normalizacion.json` (puede re-ejecutarse; depende de 1–4).
5b. MLflow (**ejecutada una vez; no re-ejecutar**).
6. Cierre (control 7).

**Re-ejecución en una sesión nueva**: para el objetivo 4 bastan las celdas 1–4 de la 6.1 y 1–2 de la 6.2 (la 6.3 no es necesaria). Para repetir la 6.3: celdas 1–4 y 6 en orden; la 5a reescribe `normalizacion.json` (igualdad de huella no verificada); la 5b nunca.

## Bibliografía

- Rousseeuw, P. J. & Croux, C. (1993). Alternatives to the median absolute deviation. *Journal of the American Statistical Association* 88(424), 1273–1283. DOI 10.1080/01621459.1993.10476408 (JSTOR 10.2307/2291267) (DOI verificado; cuartil no verificado en esta sesión). MAD = 1.4826·med|x − med x| como estimador robusto de escala.
- Moreno-Torres, J. G., Raeder, T., Alaiz-Rodríguez, R., Chawla, N. V. & Herrera, F. (2012). A unifying view on dataset shift in classification. *Pattern Recognition* 45(1), 521–530. DOI 10.1016/j.patcog.2011.06.019 (DOI verificado; cuartil no verificado). Marco del desplazamiento de distribución (D5).
- Shumway & Stoffer, ec. 2.33–2.34 (log y Box–Cox); diapositivas QRM (colas pesadas).
- Curso SI7011 (`6ebcff2`): notebooks 2.1, 2.3, 2.4, 2.6, 5.1, 5.6; diapositivas S02 y S06.
- No se encontró literatura Q2+ verificable sobre normalización de registros de pozo para aprendizaje profundo con pozos ciegos (Koley et al. 2019, normalización multipozo con aprendizaje automático, es una ponencia de conferencia SPE; no se usó).
