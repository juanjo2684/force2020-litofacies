# Etapa 5 — Objetivo específico 1: regresión logística sin contexto vertical (CERRADO, 2026-11-19)

Sesiones 18, 2026-11-18/19, con Claude. Sección 5.1 del notebook del custodio. **Trabajo paralelo, no oficial**: desde la Etapa 5 las etapas las desarrolla el resto del equipo y su resultado es el oficial; Juan José las desarrolla en paralelo sin intervenir en lo del equipo (reglas abajo). Depende del protocolo cerrado (`protocolo-evaluacion.md`) y de `equipo/acceso_datos.py` y `equipo/metricas.py` tal como están en el commit `58c34af` del repositorio del equipo.

**Resumen:**

| elemento | valor |
|---|---|
| modelo | regresión logística multinomial L2, sin pesos de clase, 28 variables (14 curvas de formación + 14 indicadores de faltante) |
| validación | validación cruzada anidada de 5 pliegues (96 pozos); C elegido en el ciclo interno |
| principal, fuera de pliegue | **−0.9202** por pozo, IC 95% [−1.0223, −0.8294] (constante −1.2210) |
| contraste declarado | logística − constante = **+0.3008**, IC [0.2257, 0.3845], real; gana en 84 de 96 pozos |
| pliegue 0 (modelo de pliegues 1–4) | −0.8201, IC [−1.0184, −0.6522] (constante −1.0718); diferencia +0.2517, IC [0.1625, 0.3506], gana en 19 de 20 |
| complementarias (validación cruzada) | por filas −0.9271; F1 macro 0.2335; exactitud balanceada 0.2151; exactitud 0.6736 |
| productos | `paralelo/etapa5/oof_logreg.parquet` (`206eeefe…`), `paralelo/etapa5/logreg_pliegues1-4.joblib` (`e7d1e4ad…`), MLflow `paralelo/mlflow/` |
| controles | los 6 cumplidos |

## Estado de partida (revisión de la sesión 18)

- Notebook: 183 celdas; sección 4 completa con los 12 controles en `True`; huellas `c55dc4d0` (partición), `45a0ed6f` (trabajo), `1904defd` (sellado), `c312481a` (matriz) en las salidas; `registro_ensayo.json` con 5 entradas, todas de ensayo; `registro_prueba.json` no existe; sección 5 solo con encabezados (`# 5.`, `## 5.1`). Contadores de ejecución vacíos en el archivo adjunto (orden no verificable desde él).
- Variables de la sección 4 que quedan en memoria y no se usan en la 5: `demo`, `copy_pred`, `gap`, `hit`, `row_fold`, `const_rand`, `const_grp` (cortafuegos del objetivo 4 de la Etapa 4), `cv_rows` e `y` (etiqueta del pool). La sección 5 las borra al arrancar y se ejecuta sin volver a correr la sección 4 (cada corrida de la 4 agrega dos entradas de ensayo).
- Repositorio `github.com/juanjo2684/force2020-litofacies` (público), verificado clonándolo: `main` = `58c34af` (2026-11-05); protocolo de los objetivos 1–2 desde el commit del 2026-10-23. Los cuatro módulos son idénticos byte a byte a las celdas `%%writefile` del notebook; partición `c55dc4d0` y matriz `c312481a` coinciden; `registro_ensayo.json` con las mismas 5 entradas. **El protocolo precede al primer modelo.** Falta `mlflow` en `requirements.txt`.
- Curso de Aprendizaje Profundo sin cambios desde el 2026-10-27 (`6ebcff2`).

## Reglas del trabajo paralelo

1. Nada se escribe en `equipo/`: ni módulos, ni datos, ni manifiestos. Todo el producto paralelo vive en `MyDrive/Proyecto_Integrador_II/paralelo/` (carpeta del custodio, no compartida).
2. Las funciones de preparación (escalado global, relleno con indicador, `interpolate_gaps`) se definen en el notebook del custodio, no como módulo compartido; la implementación oficial es la del equipo.
3. Se usan sin cambios `load_split`, `load_partition`, `evaluate`, `strata` y `paired_difference` del equipo (la métrica es común).
4. No se usa `evaluate_test`, ni en ensayo (no se agregan entradas a `registro_ensayo.json`) ni en modo real. Un modelo paralelo solo llega a la prueba si el equipo lo incluye en su lista cerrada, dentro de la evaluación única; el custodio no evalúa por separado ningún modelo paralelo sobre la prueba.
5. No se generan predicciones sobre los pozos de prueba en este objetivo, ni siquiera sin etiqueta.
6. MLflow paralelo propio, separado del equipo, con la etiqueta `oficial = false`.
7. En el repositorio, el trabajo paralelo va en una rama propia; no entra a `main` sin acuerdo del equipo. Si el equipo adopta algo de aquí, se registra.

## Prerregistro (aprobado por Juan José el 2026-11-18, antes de ejecutar código)

No se modificó después de ejecutar; las precisiones de implementación están en "Resultados por bloque".

### Datos

- Carga solo con `load_split([fold0..fold4])` (96 pozos, 1,186,776 filas), ordenada por `WELL`, `DEPTH_MD`. Ninguna celda lee el curado, el consolidado ni el sellado.
- Estrato de diagnóstico con `strata` (W_ref = 339).

### Variables (decididas a priori; no con la demostración del objetivo 4 de la Etapa 4)

- **Entran las 14 curvas de formación** (las de la regla de rachas congeladas), en la representación de la Etapa 2:
  - "globales" (11): `GR`, `RHOB`, `NPHI`, `DTC`, `DRHO`, `RSHA_log10`, `RMED_log10`, `RDEP_log10`, `RMIC_log10`, `RXO_log10`, `PEF_log10`;
  - escaladas por pozo (3): `SP_scaled`, `SGR_scaled`, `DTS_scaled`.
- No se seleccionan curvas por disponibilidad: los conteos de la Etapa 1 incluyen los pozos de prueba (regla de la sesión 15).
- **No entran**: `CALI`, `DCAL`, `BS` (estado del pozo / operativa); `ROP`, `ROPA`, `MUDWEIGHT` (operativas); `X_LOC`, `Y_LOC`, `Z_LOC`, `DEPTH_MD` (identifican el pozo; mecanismo 3 del protocolo); `FORMATION`, `GROUP` (contexto estratigráfico de decenas a cientos de metros e interpretación que depende en parte de la propia litología); `FORCE_2020_LITHOFACIES_CONFIDENCE` (metadato de la etiqueta: sería fuga), `source`, `pef_posible_contaminacion`, `depth_segment`.

### "Sin contexto vertical"

- La decisión en la fila t usa solo el vector de la fila t: sin vecinos, ventanas, gradientes ni medias móviles.
- El escalado por pozo de `SP`, `SGR` y `DTS` usa estadísticos del pozo completo: es **contexto de pozo**, no vertical; fijado en la Etapa 2, sin parámetros entre pozos, igual para todos los modelos. Se declara como límite.
- `interpolate_gaps` (G_max = 8, lineal, dentro del sub-tramo, en la representación del modelo) se aplica igual que se aplicará a todos los modelos, para que la comparación con los modelos con contexto difiera solo en el modelo. Toca 4,818 celdas en los 118 pozos (0.017% de las celdas de curvas).

### Representación y faltantes (todo ajustado dentro de cada pliegue, solo con filas de pozos de entrenamiento)

1. `interpolate_gaps` sobre las 14 columnas (sin parámetros).
2. Curvas globales: escalado robusto (x − mediana) / (1.4826 · MAD) con mediana y MAD de las filas de entrenamiento del pliegue. Las 3 escaladas por pozo entran tal cual.
3. Recorte a [−10, 10] (constante fija, no ajustada).
4. Indicador de faltante por curva (14 columnas) y relleno con 0 en el espacio escalado. Con relleno 0 el término de la curva vale cero y solo queda un intercepto por clase para "curva ausente": no se inventa ningún valor, coherente con la regla de bordes de la Etapa 2.
- Total: 28 variables. Riesgo aceptado: los indicadores de curvas raras pueden identificar pozos.
- Se reporta, por pliegue, el porcentaje de celdas recortadas (diagnóstico, calculado con filas de entrenamiento).

### Modelo

- Regresión logística multinomial con penalización L2 (`sklearn.linear_model.LogisticRegression`, lbfgs, `max_iter` = 1000), dentro de un `Pipeline` para que la preparación se ajuste solo con entrenamiento.
- **Sin pesos de clase**: la principal premia apostar a Shale y el objetivo 2 puede necesitar p(y|x) sin distorsionar (emisiones del modelo de Markov oculto). El F1 macro bajo se reporta como hallazgo. Los pesos de clase quedan para la estrategia de la Etapa 6.
- Decisión: clase de máxima probabilidad. La regla de costo mínimo (§7.7) requiere probabilidades calibradas: Etapa 8.
- Equivalencia con el curso de Aprendizaje Profundo (S01): una capa lineal con softmax y entropía cruzada; C·ΣCE + ½‖W‖² equivale a la CE media + ‖W‖²/(2Cn) (weight decay). Diferencia: scikit-learn no penaliza el intercepto. `statsmodels.MNLogit` no se usa (sin regularización y con errores estándar que suponen filas iid, ec. 1.33 del libro).
- El libro de estadística no trata regresión logística (búsqueda en el libro y las diapositivas, sin aciertos); lo más cercano es §7.7, el discriminante lineal con costos.

### Regularización y validación (validación cruzada anidada)

- Rejilla C ∈ {0.01, 0.1, 1, 10}.
- Ciclo externo: los 5 pliegues del pool. Ciclo interno: dejar fuera uno de los 4 pliegues de entrenamiento. Criterio: media de la principal (puntaje por pozo) en el ciclo interno; empate → C menor (más regularización).
- Ajuste con una de cada 10 filas de los pozos de entrenamiento (submuestreo sistemático por pozo, sin parámetros; a 1.5 m las filas siguen muy correlacionadas). Predicción y evaluación sobre todas las filas.
- **Precisión al protocolo (aprobada)**: el modelo externo del pliegue 0 queda entrenado con los pliegues 1–4 y C elegido por validación cruzada dentro de los pliegues 1–4; es el modelo candidato a la prueba (el pliegue 0 no se usa para elegir C). Precisa la regla de la sesión 15 ("hiperparámetros por validación cruzada de 5 pliegues").

### Productos

1. Predicciones fuera de pliegue de los 96 pozos (cada fila predicha una sola vez, por un modelo que no vio su pozo).
2. Predicciones del pliegue 0 (= las fuera de pliegue de ese pliegue; comparables con los modelos profundos).
3. Modelo de los pliegues 1–4 guardado con su sha256 (candidato, si el equipo lo incluye en su lista cerrada).
4. Modelo constante (clase más frecuente del entrenamiento de cada pliegue) recalculado con el mismo código: debe dar −1.2210 (validación cruzada) y −1.0718 (pliegue 0).

### Evaluación y contraste

- `evaluate` sobre las predicciones fuera de pliegue (11 clases evaluables) y sobre el pliegue 0 (9): principal con IC 95% por pozo, complementarias, por clase, confusión y P̂(j|i), por estrato y por pozo; dispersión de las 5 medias por pliegue (IC declarado optimista).
- **Contraste declarado (único)**: logística − constante, diferencia pareada pozo a pozo sobre los 96 pozos; repetido en el pliegue 0.
- Análisis de error en este objetivo: tabla por clase, los 10 peores pozos y lectura por estrato. Queda para el objetivo 3: comparación con el modelo de Markov oculto, relación con `nearest`, tercil de suite y lectura geológica de las confusiones.

### Predicción numérica (antes de correr)

| magnitud | predicción |
|---|---|
| principal, validación cruzada (96 pozos) | **−0.80**, rango [−0.95, −0.65] |
| diferencia con el constante (−1.2210) | ≈ +0.42, IC excluye 0; la logística gana en ≥ 85 de 96 pozos |
| exactitud / F1 macro (validación cruzada) | 0.70–0.78 / 0.30–0.45 |
| principal, pliegue 0 | [−0.85, −0.55] |
| interior − borde (puntaje por pozo) | en valor absoluto < 0.1 |

Justificación: puntaje ≈ −(1 − exactitud)·c̄, con c̄ = costo medio de un error. El constante da c̄ ≈ 3.1 (exactitud 0.61, −1.22); la logística desplaza errores hacia el continuo Sandstone–Sandstone/Shale–Shale (costos 2–2.375), c̄ ≈ 2.9; con exactitud ≈ 0.72, −0.81. Confianza moderada: no se encontró una cifra publicada de regresión logística sobre FORCE con pozos ciegos.

### Reglas de lectura

- **Alarma de fuga**: principal > −0.45 en validación cruzada. Superaría a los mejores de la competencia FORCE en pozos ciegos (−0.47 a −0.53, por filas, otros pozos, con gradient boosting y todas las variables). Se detiene y se busca fuga antes de seguir.
- **Diferencia con el constante no real**: se sospecha error de pipeline (alineación de filas y etiquetas) antes de interpretar.
- **|interior − borde| ≥ 0.1**: la logística no tiene contexto; se lee como efecto de posición en el pozo, no del modelo.
- Discrepancia entre principal y F1 macro: se reporta como hallazgo.
- Nada de lo observado cambia variables, representación ni rejilla de C de este objetivo.

### Controles de aceptación

1. En cada pliegue externo e interno, los pozos de ajuste y de predicción son disjuntos; cada fila del pool se predice exactamente una vez.
2. El constante reproduce −1.2210 y −1.0718.
3. Los estadísticos de escalado se recalculan en cada pliegue y difieren entre pliegues (prueba de que no se ajustan una sola vez).
4. Predecir un pozo solo da lo mismo que predecirlo dentro del lote (ningún estadístico entre pozos en predicción).
5. `evaluate` es reproducible (misma semilla, mismo resultado) y serializable.
6. `scan_notebook` limpio después de `# 5.`.

### MLflow (paralelo)

- `sqlite:///mlflow.db` en `/content` durante la sesión, copiado al final de cada bloque a `paralelo/mlflow/`; artefactos en `paralelo/mlflow/artefactos/` (escribir SQLite directo en Drive puede bloquearse por FUSE; no verificado). Mismo esquema que el curso (notebooks 2.6 y 5.6). Sin AWS (un solo autor, volumen pequeño).
- Experimento `paralelo-etapa5`. Corrida principal por modelo con 5 corridas hijas (pliegues externos).
- Etiquetas: `etapa`, `objetivo`, `autor`, `oficial = false`, huellas de partición, trabajo y matriz, `version_modulos = 58c34af`, sha256 del notebook guardado.
- Parámetros: variables, representación, rejilla, C elegido por pliegue, submuestreo, solver, versiones de scikit-learn, numpy y pandas.
- Métricas: `mlflow_scalars` con prefijo `cv_` y `val_`, medias por pliegue. Diccionario completo con `log_dict`.
- Artefactos: predicciones (parquet) y modelo (joblib), cada uno con su sha256, también registrado en este documento.

## Resultados por bloque

Todos los bloques con teoría previa (intuición, ejemplo de 5 datos, esquema).

- **Bloque 1** (arranque autónomo y arnés fuera de pliegue): 96 pozos, 1,186,776 filas, ningún pozo sin pliegue; 20/19/19/19/19 pozos por pliegue; estratos interior 1,115,017, borde 66,924, sin ventana 4,835 (las otras 848 de las 5,683 están en prueba). Constante (Shale en los 5 pliegues): validación cruzada −1.2210, IC [−1.3316, −1.1124], F1 macro 0.0689, 11 clases evaluables; pliegue 0 −1.0718, IC [−1.2895, −0.8879], F1 macro 0.0882, 9 clases — idéntico a lo registrado en la Etapa 4. Medias por pliegue: −1.0718 / −1.3251 / −1.2711 / −1.2278 / −1.2170 (desviación entre pliegues 0.094; el pliegue 0 es el más fácil para el constante). **Controles 1 y 2 cumplidos.**
- **Bloque 2** (preparación dentro del pliegue): `interpolate_gaps` redefinida en la sección 5 (tramo = pozo + sub-tramo) rellena 3,944 celdas en el pool (`PEF_log10` 2,069, `RSHA_log10` 953, `RMED_log10` 474, `DRHO` 190, `DTS_scaled` 120, resto < 60) sin cambiar ningún dato original. Faltantes por curva en el pool tras interpolar: `SGR_scaled` 94.8%, `RMIC_log10` 85.2%, `DTS_scaled` 80.5%, `RXO_log10` 76.8%, `RSHA_log10` 51.9%, `PEF_log10` 37.5%, `NPHI` 33.2%, `SP_scaled` 30.4%, `DRHO` 15.8%, `RHOB` 13.0%, `DTC` 5.2%, `RMED_log10` 3.7%, `RDEP_log10` 1.0%, `GR` 0.1%. Submuestreo: 118,721 filas de los 96 pozos. Medianas de entrenamiento distintas entre pliegues (p. ej. `GR` 63.0–68.8 API, `RHOB` 2.300–2.339). Recorte: `DRHO` 0.61–0.82%, `SP_scaled` 0.18–1.03%, `PEF_log10` ≤ 0.21%, `SGR_scaled` ≤ 0.14%, resto ≤ 0.02%. Un pozo solo (`25/4-5`) da la misma transformación que en lote (23,005 × 28). **Controles 3 y 4 cumplidos.** Precisión de implementación: mediana y MAD se calculan con las filas submuestreadas del entrenamiento (las mismas con que se ajusta el modelo).
- **Bloque 3** (validación cruzada anidada): C elegido = 0.01 en los pliegues 0, 2, 3 y 4 y 1.0 en el 1. Tablas internas (media del puntaje por pozo): pliegue 0 {−0.9835, −0.9842, −0.9940, −1.0126}; 1 {−0.9444, −0.9475, −0.9423, −0.9569}; 2 {−0.9225, −0.9553, −0.9681, −0.9745}; 3 {−0.8993, −0.9087, −0.9109, −0.9185}; 4 {−0.9293, −0.9390, −0.9434, −0.9483} (C = 0.01, 0.1, 1, 10). Convergencia en 167–395 iteraciones (< 1000). 85 ajustes en 22.4 min. Predicciones `oof_logreg.parquet` (`206eeefe…`), modelo de pliegues 1–4 `logreg_pliegues1-4.joblib` (`e7d1e4ad…`). Principal fuera de pliegue −0.9202: **sin alarma de fuga**.
- **Bloque 4** (evaluación y contraste): ver resumen y "Lectura". Medias por pliegue: −0.8201 / −0.9701 / −0.9566 / −0.9498 / −0.9093.
- **Bloque 5** (MLflow): experimento `paralelo-etapa5` en `paralelo/mlflow/`; corrida `constante` `715946947eec439cadb5da3fb05dbcfe`, corrida `logreg-sin-contexto` `ca0b99786a404a059e52c69d6f57eb53` con 5 hijas; métricas registradas idénticas a las calculadas; `mlflow_scalars` y `log_dict` ejercitados por primera vez (pendiente desde la sesión 16).
- **Cierre**: `scan_notebook` después de `# 5.` → `[]`; `evaluate` reproducible; el modelo guardado reproduce las predicciones del pliegue 0; el parquet coincide con la memoria; `registro_prueba.json` no existe y `registro_ensayo.json` sigue con 5 entradas; `equipo/` sin cambios (7 archivos). **Controles 5 y 6 cumplidos.**

### Tabla comparativa inicial (lista para recibir los modelos profundos)

| modelo | conjunto | score por pozo | IC 95% | score por filas | F1 macro | exactitud balanceada | exactitud |
|---|---|---|---|---|---|---|---|
| constante (Shale) | validación cruzada (96) | −1.2210 | [−1.3316, −1.1124] | −1.1722 | 0.0689 | 0.0909 | 0.6100 |
| logística sin contexto | validación cruzada (96) | −0.9202 | [−1.0223, −0.8294] | −0.9271 | 0.2335 | 0.2151 | 0.6736 |
| constante (Shale) | pliegue 0 (20) | −1.0718 | [−1.2895, −0.8879] | −1.0327 | 0.0882 | 0.1111 | 0.6586 |
| logística sin contexto | pliegue 0 (20) | −0.8201 | [−1.0184, −0.6522] | −0.7397 | 0.2577 | 0.2362 | 0.7407 |

Por estrato (validación cruzada, puntaje por pozo):

| modelo | interior | borde | sin ventana |
|---|---|---|---|
| constante | −1.2060 | −1.5006 | −1.3827 |
| logística | −0.9026 | −1.1938 | −1.1096 |
| ganancia | 0.303 | 0.307 | 0.273 |

### Por clase (validación cruzada, 11 evaluables)

| clase | precisión | exhaustividad | F1 | filas | pozos |
|---|---|---|---|---|---|
| Sandstone | 0.508 | 0.543 | 0.525 | 174,073 | 96 |
| Sandstone/Shale | 0.251 | 0.071 | 0.111 | 156,018 | 96 |
| Shale | 0.748 | 0.928 | 0.828 | 723,943 | 96 |
| Marl | 0.067 | 0.007 | 0.012 | 32,494 | 72 |
| Dolomite | 0.000 | 0.000 | 0.000 | 2,061 | 36 |
| Limestone | 0.404 | 0.345 | 0.373 | 58,081 | 92 |
| Chalk | 0.166 | 0.048 | 0.075 | 11,724 | 12 |
| Halite | 0.000 | 0.000 | 0.000 | 8,213 | 3 |
| Anhydrite | 0.579 | 0.186 | 0.282 | 1,332 | 8 |
| Tuff | 0.000 | 0.000 | 0.000 | 14,859 | 56 |
| Coal | 0.772 | 0.237 | 0.363 | 3,875 | 49 |
| Basement (no evaluable) | 0.000 | 0.000 | 0.000 | 103 | 1 |

Confusiones dominantes (P̂(j|i), % de las filas de la clase real): Sandstone → Shale 34.2; Sandstone/Shale → Shale 74.8; Marl → Shale 60.3, → Sandstone 21.2; Dolomite → Shale 68.0; Limestone → Sandstone 35.8, → Shale 23.1; Chalk → Sandstone 69.2; **Halite → Sandstone 99.7**; Anhydrite → Limestone 54.7; Tuff → Shale 85.7; Coal → Shale 42.9, → Sandstone 23.9; Basement → Limestone 78.6.

Diez peores pozos (puntaje; ganancia sobre el constante): `16/5-3` −2.688 (+0.041); `35/9-10 S` −2.066 (+0.299); `34/2-4` −2.013 (+0.086); `34/12-1` −1.987 (−0.271); `16/11-1 ST3` −1.936 (+0.187); `17/11-1` −1.911 (−0.069); `34/10-35` −1.734 (+0.391); `25/11-15` −1.716 (+0.341); `25/7-2` −1.707 (−0.246); `16/2-7` −1.686 (+0.200). La logística pierde contra el constante en 12 de 96 pozos.

### Lectura

1. **Supera el piso con diferencia real** (+0.30, IC [0.23, 0.38]; +0.25 en el pliegue 0), sin alarma de fuga. Principal y F1 macro mejoran en la misma dirección: no hay discrepancia.
2. **Predicción prerregistrada: cumplida en parte.** La principal cae dentro del rango (en el extremo pesimista) y el pliegue 0 también; fallan el punto central (−0.80 frente a −0.92), la exactitud (0.674 < 0.70), el F1 macro (0.234 < 0.30), los pozos ganados (84 < 85) y el estrato. La predicción fue optimista: supuso una exactitud de ~0.72.
3. **Qué aprende el modelo**: un detector de arena en un fondo de lutita. Recupera Shale, Sandstone, algo de Limestone y Coal; Sandstone/Shale, Marl, Dolomite y Tuff van casi enteras a Shale. Fallos llamativos: Halite → Sandstone (99.7%, pese a densidad, neutrón y sónico muy distintos de una arena), Chalk → Sandstone (69%) y Anhydrite → Limestone (55%). Coherente con un modelo lineal muy regularizado, sin pesos de clase y con clases en pocos pozos (Halite en 3); **causa no verificada**, objetivo 3.
4. **Estratos**: el borde es 0.29 peor que el interior, pero **el constante muestra la misma diferencia** (−1.50 frente a −1.21) y la ganancia sobre el constante es igual en los tres estratos (0.27–0.31). Es un efecto de posición en las etiquetas (los bordes de sub-tramo tienen menos Shale o rocas más difíciles), no del modelo. Consecuencia para la Etapa 7: la ganancia del contexto por estrato se lee contra el constante y la logística del mismo estrato.
5. **C en el borde inferior de la rejilla** (0.01 en 4 de 5 pliegues; diferencias de 0.01–0.05 frente a C = 10). El óptimo puede estar por debajo de la rejilla; hipótesis no verificada: los pozos difieren y un modelo más rígido transfiere mejor. No se amplía la rejilla (prerregistrada); queda como hallazgo y límite. Puntajes internos (−0.90 a −0.98) coherentes con el externo: sin señal de optimismo de selección.
6. **Comparación con la competencia** (no directa: otros pozos, por filas, con contexto y todas las variables): −0.93 por filas frente a −0.47/−0.53 de los mejores; la distancia es el margen que deben explicar el contexto y los modelos no lineales.

## Implicaciones para objetivos y etapas posteriores

- **Objetivo 2**: si el modelo de Markov oculto usa emisiones de la logística, usar las probabilidades sin pesos de este modelo (mismo pipeline, mismos pliegues); contraste HMM − logística declarado antes de correr.
- **Objetivo 3**: análisis de error de Halite → Sandstone, Chalk → Sandstone y Anhydrite → Limestone; los 12 pozos donde la logística pierde (`34/12-1`, `25/7-2`, `17/11-1`, …); relación con `nearest`, tercil de suite y cuadrantes 15–17 (cinco de los diez peores pozos son de los cuadrantes 16–17).
- **Objetivo 4**: verificación de W con la etiqueta y figuras de los representativos con etiqueta, solo con los pliegues 1–4.
- **Etapa 7**: la tabla comparativa de arriba es la base; la ganancia del contexto se lee por estrato contra estas filas.
- **Etapa 8**: regla de costo mínimo (§7.7) con probabilidades calibradas.
- **Equipo**: estas cifras son paralelas; pueden servir de contraste para la referencia oficial, no la sustituyen. El modelo de pliegues 1–4 solo va a prueba si el equipo lo incluye en su lista cerrada.
- **Repositorio**: agregar `mlflow` a `requirements.txt`; el trabajo paralelo en rama propia.

## Celdas del notebook (sección 5.1, todas nuevas)

1. Arranque autónomo (Drive, módulos del equipo, borrado de restos de la sección 4, `pool`, `fold`, `stratum`).
2. Arnés fuera de pliegue (`oof_predict`, `score_table`, `fold_means`) y constante.
3. Curvas, `interpolate_gaps`, submuestreo.
4. `RobustPrep` y controles 3 y 4.
5. Modelo y elección de C.
6. Ciclo externo, predicciones fuera de pliegue y modelo de pliegues 1–4.
7. Resumen, contraste y estratos.
8. Por clase, confusión y peores pozos.
9. Estratos del constante y de la logística.
10. `%pip install mlflow`.
11. Registro en MLflow.
12. Controles de cierre.

## Bibliografía

- Hall, B. (2016). Facies classification using machine learning. *The Leading Edge* 35(10), 906–909. DOI 10.1190/tle35100906.1 (DOI verificado; cuartil no verificado). Tutorial canónico con pozo ciego (SVM).
- Hall, M. & Hall, B. (2017). Distributed collaborative prediction: Results of the machine learning contest. *The Leading Edge* 36(3), 267–269. DOI 10.1190/tle36030267.1 (DOI verificado; cuartil no verificado).
- Bormann, P. et al. (2020). FORCE 2020 well log and lithofacies dataset. Zenodo, DOI 10.5281/zenodo.4351156; resultados y puntajes de la competencia en el repositorio `bolgebrygg/Force-2020-Machine-Learning-competition` (fuente primaria de los puntajes de referencia).
- No verificado: artículo en PMC (PMC10703903) con regresión logística como referencia y pozo ciego sobre otro conjunto (cinco pozos); metadatos no accesibles (captcha y límite de consultas).
- Literatura gris: Guarido et al., CREWES (2020, 2022), regresión logística en FORCE; señalan que maneja mal los faltantes.
- Chen et al. (2026). *Big Data and Cognitive Computing* 10(2), 47. DOI 10.3390/bdcc10020047. Usa FORCE y el puntaje de penalización; solo se leyó el resumen; cuartil no verificado.
- **No se encontró literatura Q2+ verificable con regresión logística sin contexto sobre FORCE 2020 evaluada por pozos ciegos.**
