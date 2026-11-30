# Etapa 7, objetivo 4 — Comparar contra los modelos de referencia y cuantificar la ganancia atribuible al contexto vertical (trabajo paralelo)

Estado: **CERRADO** (sesión 29, 2026-11-22/25). **Cierra la Etapa 7 paralela.** Trabajo paralelo, no oficial (reglas de la sesión 18). Productos en `paralelo/etapa7/comparacion/`; MLflow `paralelo-etapa7`, `oficial = false`. Nada en `equipo/`; sin `evaluate_test`; sin predicciones sobre la prueba.

**Resumen:**

| elemento | resultado |
|---|---|
| D6 (candidatas s0, pliegue 0) | CNN − logística **+0.184** [0.053, 0.334], real, 14/20, robusto (Bonferroni [0.023, 0.386]); BiLSTM − logística **+0.128** [0.032, 0.226], real, 13/20, robusto por poco ([0.003, 0.251]); − constante +0.435 y +0.380, reales (20/20, 19/20) |
| cifra del informe (media de semillas) | CNN − logística +0.174 [0.053, 0.309]; BiLSTM − logística +0.139 [0.019, 0.261] (no sobrevive a Bonferroni) |
| CNN − BiLSTM (medias) | +0.035 [−0.008, +0.087], no real; no se designa modelo de despliegue |
| **control de campo receptivo 1** (CNN1, media de semillas) | −0.680 (s0 −0.682, s1 −0.666, s2 −0.690) |
| **ganancia atribuible al contexto** (CNN339 − CNN1) | **+0.033** [0.008, 0.064], real, **no robusta** (Bonferroni [−0.001, 0.075]); **19%** de la ganancia CNN − logística |
| capacidad, representación y entrenamiento (CNN1 − logística) | +0.141 [0.018, 0.277], real, no robusta |
| BiLSTM − CNN1 (descriptivo) | −0.001 [−0.052, 0.041]: la BiLSTM no supera a una red por fila |
| dónde actúa el contexto | 55% en capas de 3–10 m y 26% en 1.2–3 m; 54% a ≤ 8 filas de un contacto (29% de las filas); casi nada en capas > 10 m; en el borde la red por fila es peor que la logística y el contexto lo recupera |
| mecanismo de la ganancia total | errores más baratos más que menos errores (interior: tasa 0.253 → 0.240, costo por error 2.85 → 2.57); intercambio dentro del continuo (Ss→Sh +0.133, SsSh→Sh +0.108, Sh→SsSh −0.110 en la CNN) |
| optimismo de la parada (asimetría de selección) | 0.018 de media (CNN 0.022, BiLSTM 0.014; candidatas s0 ≈ 0.04) |
| tabla comparativa completa | `comparacion/tabla_comparativa.csv` (`e94692d4`), 42 filas: 8 referencias + 34 profundas |
| cierre de la Etapa 7 | K1–K4 en `True`; reproducción de `cnn_s0` y `bilstm_s0` exacta (dif. 0.0); `cierre_etapa7.json` (`e4f875f8`); MLflow `cierre-etapa7` `1e2cd534…` |

## Revisión inicial (sesión 29)

- Hoja de ruta: objetivo 4 = comparar contra las referencias y cuantificar la ganancia atribuible al contexto. Productos de la etapa: modelos versionados con configuraciones, tabla comparativa completa (referencias y profundos bajo la misma métrica), registro de experimentos reproducible.
- Repositorios clonados el 2026-11-22: equipo `juanjo2684/force2020-litofacies` sin cambios (`58c34af`; ramas `main` y `etapa4-completa`): sin Etapa 7 oficial, sin rama paralela, sin `mlflow` en `requirements.txt` (la lista de PR por API no se pudo consultar: acceso denegado). Curso `EAFIT-IA/si7011-DeepLearning` sin cambios (`6ebcff2`).
- Notebook: 301 celdas; encabezado `## 7.4` sin celdas. Las predicciones del pliegue 0 de las 30 corridas estaban en Drive con huella y 12 probabilidades; las historias traen la principal por época.

### Inconsistencias registradas
1. D6 (objetivo 1) dice "sobre los modelos finales"; la sesión 28, "sobre las candidatas"; los objetivos 2–3 decidieron con la media de semillas. Resuelto con C1.
2. La diferencia red − logística confunde, además de contexto y capacidad: 14 canales de interpolado que la logística no recibió (sesión 22), peso por pozo en la pérdida (la logística no lo tuvo), ajuste de la logística con 1 de cada 10 filas y la asimetría de selección. Resuelto con C3 (control) y C5.
3. Las estimaciones puntuales de D6 y de los estratos de posición ya se conocían; las predicciones se limitaron a lo no visto.
4. `tabla_comparativa.csv`: las redes solo tienen `conjunto = pliegue0_20`; la columna `tipo` (tag `modelo` en la Etapa 5) se llena con `arquitectura:papel`.
5. La lista de reinicio de la sesión 28 sobraba para el análisis sin entrenar; ver "Re-ejecución" abajo.

## Decisiones (aprobadas por Juan José el 2026-11-22)

| # | decisión | valor |
|---|---|---|
| C1 | qué decide D6 | veredicto sobre las candidatas `cnn_s0` y `bilstm_s0`; cifra de ganancia del informe = media de semillas 0–2 por pozo; ambas se reportan |
| C2 | contrastes | D6: CNN − logística, BiLSTM − logística, CNN − constante, BiLSTM − constante (s0); medias de semillas − logística y − constante; CNN − BiLSTM (medias). No se designa modelo de despliegue (final de la Etapa 8) |
| C3 | control de contexto | CNN con campo receptivo 1 (`PointCNN`: `DilatedCNN` con kernel 1 en los 8 bloques; 37,900 parámetros frente a 103,436); mismas entradas `X_tr`/`W_tr` (α = 0, L = 339), `weighted_ce`, AdamW 1e-3/1e-2, lote 32, recorte 1.0, 60 épocas, parada por `val_loss` con paciencia 8, D7, semillas 0–2. Nunca candidato. Configuración número 31 evaluada en el pliegue 0 |
| C4 | multiplicidad | regla del protocolo por contraste (IC 95%); lectura conjunta con IC de Bonferroni al 99% (k = 5) sobre {CNN s0 − log, BiLSTM s0 − log, CNN − BiLSTM, CNN339 − CNN1, CNN1 − log}; "robusto" solo si sobrevive |
| C5 | asimetría de selección | declarada (la logística eligió C sin el pliegue 0; las redes lo usaron para la parada, la penalización y α); cuantificación descriptiva por parada cruzada entre semillas |
| C6 | lectura por corte | posición, espesor de la capa real (< 8, 8–19, 20–65, ≥ 66 filas), distancia al contacto (≤ 8 / > 8 filas; fila vecina = 1; extremos del sub-tramo no son contacto) y clase real; S_const, S_log, S_red por pozo dentro del corte; participación aditiva en la ganancia; descomposición de la principal por celda; interacción interior − borde con IC (descriptiva) |
| C7 | tabla comparativa | archivo nuevo en `comparacion/` con las 8 filas de la Etapa 5 sin cambios + filas `familia = profundo` desde MLflow |
| C8 | cierre de la Etapa 7 | `cierre_etapa7.json` con K1–K4; MLflow `cierre-etapa7` |

## Prerregistro (escrito antes de ejecutar código; no se modificó después)

### Datos y frontera
- Celdas 1–4 y 6 de la 6.1, 1–2 de la 6.2, 1–3 de la 6.4 y 1, 2, 2b y 3 de la 7.1. Ninguna carga nueva con etiqueta; ninguna celda lee el curado, el consolidado ni el sellado.
- La etiqueta del pliegue 0 solo entra en `evaluate`, en los cortes de C6, en los contrastes declarados y en la parada del control. Sin pasos hacia adelante sobre la prueba.
- Nada de lo observado mueve W_ref, G_max, la representación, las arquitecturas, la parada, α ni la penalización; no se cambia la candidata; el control nunca es candidato.

### Controles de aceptación
1. Reproducción de las 6 corridas del objetivo 1, la logística y el constante contra sus JSON guardados.
2. Aditividad de los cortes y de la descomposición por clase (< 1e-12).
3. Control r = 1: campo receptivo 1, 37,900 parámetros, pérdida inicial en ln 12 ± 0.15, frontera, equivalencia < 1e-10, recarga idéntica.
4. Alarma de fuga: principal > −0.35 en el control.
5. Tabla: referencias idénticas a la Etapa 5, profundas = MLflow, mismas columnas.
6. Cierre K1–K4.

### Predicciones (antes de correr)

| # | predicción |
|---|---|
| F1 | CNN s0 − logística real; ≥ 15/20 pozos |
| F2 | BiLSTM s0 − logística real; ≥ 14/20 |
| F3 | s0 − constante real; ≥ 18/20 |
| F4 | CNN − BiLSTM ≈ +0.035, no real |
| F5 | interacción interior − borde (CNN s0) con IC que excluye 0 |
| F6 | mayor ganancia en capas de 1.2–10 m; en < 1.2 m, Δ ≤ 0.05 o negativa |
| F7 | participación de las filas a ≤ 8 de un contacto en la ganancia ≥ su fracción de filas |
| F8 | ≥ 60% de la ganancia en el continuo Ss–SsSh–Sh; Coal negativa y ≥ −0.01 |
| F9 | control r = 1 (media) −0.76 en [−0.82, −0.70] |
| F10 | CNN339 − CNN1 ≈ +0.11, real; contexto ≥ 50% de la ganancia |
| F11 | optimismo de la parada ≤ 0.02 |

### Reglas de lectura
- "Ganancia atribuible al contexto" solo = CNN339 − CNN1; CNN − logística se rotula "ganancia del modelo profundo con contexto".
- Si el control supera a la CNN339 o CNN1 − logística > 0.15, primero se verifica el campo receptivo.
- Halite, Anhydrite y `SGR` no juzgables en el pliegue 0; `sin_ventana` solo descriptivo; cifras de las redes optimistas por la parada.
- Ningún resultado cambia las candidatas ni designa modelo de despliegue.

## Resultados

Todos los bloques con teoría previa (intuición, ejemplo de 5 datos, esquema). Código de los bloques 1–5, 6a, 6b (con entrenamiento simulado) y 8 probado antes en un entorno sintético (pool falso, `metricas.py` y matriz del repositorio, PyTorch y MLflow en CPU); los bloques 7 y 9a solo compilados (composición de funciones probadas).

### Bloque 1 — carga y reproducción
- Candidatas registradas en `config_hiperparametros.json`: `cnn_s0` (pesos `4d133cc7`, pred `ea453cf0`) y `bilstm_s0` (`7f16185a`, `97f82d58`). Logística `206eeefe`.
- **Control 1**: huellas, claves y `evaluate` idénticos a los JSON guardados en las 8 predicciones. Principales: cnn s0/s1/s2 −0.6366/−0.6762/−0.6264; bilstm −0.6921/−0.6508/−0.6998; logística −0.8201; constante −1.0718. Medias de semillas: CNN −0.6464, BiLSTM −0.6809.

### Bloque 2 — contrastes D6 y Bonferroni

| contraste | diferencia | IC 95% | real | gana | Bonferroni 99% | robusto |
|---|---|---|---|---|---|---|
| cnn_s0 − logística | +0.1835 | [0.053, 0.334] | sí | 14/6 | [0.023, 0.386] | sí |
| bilstm_s0 − logística | +0.1280 | [0.032, 0.226] | sí | 13/7 | [0.003, 0.251] | sí |
| cnn_s0 − constante | +0.4352 | [0.307, 0.585] | sí | 20/0 | — | (fuera de familia) |
| bilstm_s0 − constante | +0.3797 | [0.270, 0.488] | sí | 19/1 | — | (fuera) |
| cnn_media − logística | +0.1737 | [0.053, 0.309] | sí | 14/6 | [0.024, 0.350] | (fuera) |
| bilstm_media − logística | +0.1392 | [0.019, 0.261] | sí | 14/6 | [−0.020, 0.294] | (fuera) |
| cnn_media − constante | +0.4254 | [0.297, 0.565] | sí | 18/2 | — | (fuera) |
| bilstm_media − constante | +0.3909 | [0.266, 0.523] | sí | 17/3 | — | (fuera) |
| cnn_media − bilstm_media | +0.0345 | [−0.008, 0.087] | no | 11/9 | [−0.017, 0.102] | no |

### Bloque 3 — cortes por posición, espesor y contacto
- **Control 2** cumplido. Pliegue 0 (CNN s0 frente a la logística, puntaje por pozo dentro del corte):

| corte | filas % | S_const | S_log | S_cnn_s0 | Δlog cnn_s0 | Δlog bilstm_s0 | part. CNN s0 % | part. BiLSTM s0 % |
|---|---|---|---|---|---|---|---|---|
| interior | 93.7 | −1.056 | −0.794 | −0.607 | +0.187 | +0.131 | 90.1 | 89.3 |
| borde | 5.9 | −1.267 | −1.091 | −0.998 | +0.093 | +0.061 | 9.7 | 10.4 |
| sin ventana (4 pozos) | 0.4 | −1.550 | −0.949 | −0.842 | +0.107 | +0.077 | 0.2 | 0.2 |
| < 1.2 m | 6.1 | −2.427 | −2.283 | −2.122 | +0.161 | +0.134 | 5.9 | 6.1 |
| 1.2–3 m | 9.6 | −1.820 | −1.553 | −1.282 | +0.271 | +0.221 | 15.3 | 17.6 |
| 3–10 m | 19.3 | −1.309 | −0.930 | −0.717 | +0.213 | +0.204 | 25.3 | 30.2 |
| > 10 m | 64.9 | −0.761 | −0.579 | −0.395 | +0.184 | +0.103 | 53.6 | 46.2 |
| ≤ 8 filas del contacto | 29.1 | −1.633 | −1.351 | −1.150 | +0.201 | +0.181 | 33.1 | 40.5 |
| > 8 filas | 70.9 | −0.849 | −0.621 | −0.431 | +0.190 | +0.113 | 66.9 | 59.5 |

- Interacción interior − borde (Δ frente a la logística): CNN s0 +0.094 [−0.105, 0.302]; BiLSTM s0 +0.070 [−0.098, 0.258]; medias +0.129 [−0.025, 0.289] y +0.148 [−0.005, 0.311] (20 pozos). Signo esperado, IC con 0.
- Tasa de error y costo por error (logística → CNN s0): interior 0.253 → 0.240 y 2.85 → 2.57; > 10 m 0.164 → 0.156 y 2.90 → 2.50; < 1.2 m 0.717 → 0.697 y 2.90 → 2.82.

### Bloque 4 — descomposición por clase
- **Control 2** cumplido. Ganancia por clase real (CNN s0 / BiLSTM s0, % de la ganancia): Ss +62 / +59; SsSh +53 / +36; **Sh −49 / −65**; Marl +8 / +16; Ls +24 / +53; Chk +3 / +4; Tuf +1 / 0; Coal −1 / −2 (−0.002 en la principal); Dol, Hal, Anh ≈ 0 (Hal 20 filas, Anh 17: no juzgables).
- Continuo Ss–SsSh–Sh: CNN s0 69% (media 65%), BiLSTM s0 52% (media 58%).
- Celdas (CNN s0): ganancia Ss→Sh +0.133, SsSh→Sh +0.108, Ls→Ss +0.053, Sh→Ss +0.021, Marl→Ss +0.020; pérdida Sh→SsSh −0.110, Ss→SsSh −0.019, Ls→Marl −0.012. BiLSTM s0: Ss→Sh +0.090, SsSh→Sh +0.063, Ls→Ss +0.062; Sh→SsSh −0.063, Sh→Marl −0.018.

### Bloque 5 — optimismo de la parada (C5)

| corrida | mejor época | época cruzada | principal mejor | principal cruzada | optimismo | máx. por épocas |
|---|---|---|---|---|---|---|
| cnn_s0 | 3 | 2 | −0.6366 | −0.6751 | +0.039 | −0.6140 |
| cnn_s1 | 2 | 3 | −0.6762 | −0.6617 | −0.015 | −0.6320 |
| cnn_s2 | 3 | 2 | −0.6264 | −0.6672 | +0.041 | −0.6264 |
| bilstm_s0 | 6 | 4 | −0.6921 | −0.7338 | +0.042 | −0.6752 |
| bilstm_s1 | 5 | 4 | −0.6508 | −0.6488 | −0.002 | −0.6488 |
| bilstm_s2 | 3 | 5 | −0.6998 | −0.7021 | +0.002 | −0.6984 |

- Media: CNN 0.022, BiLSTM 0.014, todas 0.018. Las historias coinciden con `evaluate` en las 6.

### Bloque 6 — control de campo receptivo 1
- 6a (**control 3**): campo receptivo medido 1, 37,900 parámetros, frontera = pliegues 1–4 y pérdida inicial 2.4563 (D7; ln 12 ± 0.15), todo `True`. La salida se copió en el chat después del cierre (2026-11-25); antes se había verificado solo con una copia exacta de la arquitectura en el entorno sintético.
- 6b (GPU T4, ~3.2 s por época): cnn_r1_s0 mejor época 3 de 11, −0.6822, pesos `2cab079c`; cnn_r1_s1 4 de 12, −0.6662, `22ca4404`; cnn_r1_s2 3 de 11, −0.6901, `a9cd8b4d`. Recarga idéntica en las tres; equivalencia recortes = sub-tramo completo 0.0 (semilla 0 entrenada). Sin alarma.

### Bloque 7 — contrastes del control y dónde actúa el contexto

| contraste | diferencia | IC 95% | real | gana | Bonferroni 99% | robusto |
|---|---|---|---|---|---|---|
| cnn_media − cnn_r1_media (**contexto**) | +0.0331 | [0.008, 0.064] | sí | 13/7 | [−0.001, 0.075] | **no** |
| cnn_r1_media − logística | +0.1406 | [0.018, 0.277] | sí | 15/5 | [−0.013, 0.318] | no |
| cnn_s0 − cnn_r1_s0 (no prerregistrado) | +0.0456 | [−0.016, 0.112] | no | 12/8 | — | — |
| cnn_r1_media − constante (no prerregistrado) | +0.3923 | [0.267, 0.533] | sí | 17/3 | — | — |
| bilstm_media − cnn_r1_media (no prerregistrado) | −0.0014 | [−0.052, 0.041] | no | 11/9 | — | — |

- Fracción de la ganancia CNN − logística atribuible al contexto: **0.191**.
- Aporte del contexto por corte (media de semillas; % de +0.033): interior 80% (borde 20%: en el borde la red por fila es 0.041 peor que la logística y el contexto suma +0.089); < 1.2 m 7%, 1.2–3 m 26%, **3–10 m 55%**, > 10 m 13%; **≤ 8 filas del contacto 54%** (29% de las filas). Control 2 cumplido.
- Por clase: Ss +0.022, Ls +0.012, SsSh +0.005, Marl +0.004, Sh −0.010; continuo 26% del contexto. Celdas: Ss→Sh +0.018, Ls→Ss +0.012, SsSh→Sh +0.011; Sh→Ss −0.008, Sh→SsSh −0.007.
- Regla de lectura "CNN1 − logística > 0.15 → verificar el campo receptivo": no se activó (+0.141); de todos modos el campo receptivo 1 quedó confirmado en la 6a.

### Bloque 8 — productos, MLflow y tabla
- `comparacion/`: `contrastes.json` `d9cd5a9c`, `cortes.csv` `fbd1c570`, `cortes_contexto.csv` `b6bf6567`, `descomposicion_clase.csv` `6b2c72bc`, `descomposicion_clase_contexto.csv` `a4f9ce57`, `optimismo_parada.json` `91a61fdc`, `control/config_control.json` `7e890587`, `control/` (3 `.pt`, predicciones, historias, `evaluate_pliegue0_*`, `mlflow_run_ids.json`, `ckpt/`).
- MLflow `paralelo-etapa7`: madre `cnn-r1-control` `d2c20801c5d94e0087245c09136c51de` (`tipo = control`), hijas `cnn_r1_s0` `25246ae71551479daf2050f025aa0fcf`, `cnn_r1_s1` `b203419f66d049fb992fac3ee1341604`, `cnn_r1_s2` `f1e8a96c31874a5080072253a2139683`; corrida `comparacion` `c518c6dfb8be4bdc8750645ae2e87c97` (`tipo = analisis`).
- **Tabla comparativa completa** `comparacion/tabla_comparativa.csv` (**`e94692d4`**): 42 filas = 8 de referencia (idénticas a `paralelo/etapa5/tabla_comparativa.csv`, `a0c92481`, intacta) + 34 profundas desde MLflow (`tipo` = `arquitectura:papel`: candidata 2, semilla 4, penalizacion 6, alfa_0.5 6, sensibilidad_W231/W471 12, control 3, mosaico 1 desde su JSON guardado, `prerregistro = posterior`). **Control 5** cumplido.

### Bloque 9 — cierre de la Etapa 7
- **K1** (33 `.pt` y predicciones con su huella), **K2** (tabla), **K3** (inventario de MLflow: 33 hijas y 13 madres/decisiones una sola vez, `pesos_sha256` = archivo; reproducción de `cnn_s0` y `bilstm_s0`: mismas clases, dif. de probabilidad 0.0), **K4** (`scan_notebook` limpio, 5 ensayos sin `registro_prueba.json`, `equipo/` con 7 archivos, Etapas 5–6 intactas, sin prueba en memoria): **todos `True`**.
- `comparacion/cierre_etapa7.json` (**`e4f875f8`**: controles, reproducción, candidatas, huellas de los 33 modelos y de los productos de los objetivos 1–4, `run_id` de las madres); MLflow `cierre-etapa7` `1e2cd53476e543899ed1e569f6e8cc92`.

### Revisión de las predicciones

| # | resultado | estado |
|---|---|---|
| F1 | real, 14/20 | falla en el conteo |
| F2 | real, 13/20 | falla en el conteo |
| F3 | reales, 20/20 y 19/20 | cumple |
| F4 | +0.035, no real | cumple |
| F5 | +0.094, IC con 0 | falla |
| F6 | mayor en 1.2–10 m; < 1.2 m +0.161 | cumple a; falla b |
| F7 | 33% (BiLSTM 40%) frente a 29% | cumple |
| F8 | continuo 69% (CNN) / 52% (BiLSTM); Coal −0.002 | cumple en la CNN y Coal; falla en la BiLSTM |
| F9 | −0.680 | **falla** (control mejor de lo previsto) |
| F10 | +0.033 (19%), real, no robusto | **falla** |
| F11 | 0.018 | cumple |

### Lectura
1. **Las dos redes superan a la logística** en el pliegue 0 con diferencia real y robusta a la multiplicidad (CNN +0.18, BiLSTM +0.13 en las candidatas; ~14 de 20 pozos): ganancia promedio real y heterogénea entre pozos. No hay diferencia real entre arquitecturas.
2. **La ganancia atribuible al contexto vertical es pequeña**: +0.033, el 19% de la ventaja de la CNN sobre la logística; real al 95% y no robusta con Bonferroni. El 81% restante lo logra una red con la misma información por fila (no linealidad, canales de interpolado, peso por pozo). La BiLSTM, que ve el sub-tramo completo, no supera a la red por fila. **Esto corrige la lectura de los objetivos 1–3** ("la mejora viene del contexto").
3. **El contexto actúa donde la geología lo predice**: contactos (54% de su aporte con 29% de las filas) e intercalaciones de 1.2–10 m (81%); casi nada en capas gruesas. Es una señal coherente pero de magnitud pequeña.
4. **Mecanismo de la ganancia total**: errores más baratos más que menos errores; las redes recuperan arena y arena arcillosa que la logística llamaba lutita (Ss→Sh cuesta 3.5) a cambio de falsas alarmas de arena arcillosa en lutita (más baratas).
5. **La asimetría de selección no explica la ventaja**: optimismo de la parada ≈ 0.02 frente a ≈ 0.17 de ganancia.
6. **Límites**: 20 pozos del pliegue 0, reutilizado por 31 configuraciones; una familia de arquitecturas y un entrenamiento; no descarta que otra arquitectura o más pozos extraigan más contexto; sin prueba. Hipótesis para el equipo (no probada): un modelo no lineal por fila y barato (p. ej. *boosting*) podría ser una referencia más exigente que la logística.

## Cierre de la Etapa 7 (paralela)

| producto de la hoja de ruta | evidencia | estado |
|---|---|---|
| modelos entrenados y versionados, con sus configuraciones registradas | 33 `.pt` con contrato y huella (objetivos 1–3 y control); `config.json`, `config_penalizacion.json`, `config_hiperparametros.json`, `config_control.json`; K1 | generado y verificado |
| tabla comparativa completa (referencias y profundos bajo la misma métrica) | `comparacion/tabla_comparativa.csv` (`e94692d4`, 42 filas); K2 | generado y verificado |
| registro de experimentos que permita reproducir cualquier resultado | MLflow `paralelo-etapa7` (13 madres/decisiones, 33 hijas, `comparacion`, `cierre-etapa7`); reproducción exacta de las candidatas desde los `.pt`; K3 | generado y verificado |

Prueba sin usar; `equipo/` sin cambios; todo en `paralelo/`. Trabajo paralelo: lo oficial es lo del equipo (al 2026-11-22 no hay Etapa 7 oficial en el repositorio).

## Implicaciones
- **Etapa 8**: candidatas `cnn_s0` y `bilstm_s0` (α = 0, sin restar log v); calibración y regla de costo mínimo sobre sus probabilidades (12 columnas guardadas); el suavizado estructurado debe contrastarse también contra la red por fila (si el contexto aporta poco dentro de la red, un suavizado podría aportar lo mismo o más); el pliegue 0 ya lleva 31 configuraciones evaluadas (reúso a declarar). Designar el modelo de despliegue al final de la Etapa 8.
- **Informe**: presentar la ganancia en dos partes (contexto +0.033; capacidad, representación y entrenamiento +0.141) y el resultado negativo parcial para la hipótesis central; mecanismo con la descomposición en celdas y tasa × costo por error.
- **Equipo**: el control de campo receptivo 1 es barato (~2 min) y debería repetirse en la Etapa 7 oficial antes de atribuir la ganancia al contexto.
- **Repositorio**: incluir `comparacion/` (sin `.pt` si el equipo no lo acuerda), este documento y `cierre_etapa7.json` en la rama paralela; agregar `mlflow` a `requirements.txt`.

## Celdas del notebook (sección 7.4, todas nuevas)

1. Bloque 1: `CMP_DIR`, `RUNS4`, `CAND4`, `preds4`, `evals4`, `well4`, `summary4`; control 1. Se puede repetir.
2. Bloque 2: `contrast4`, `FAMILY4`, `contrasts4`, `tab4`. Se puede repetir (después del 1).
3. Bloque 3: espesor, contacto, `CUTS4`, `cost4`, `cut_scores`, `gain_rows`, `cuts4`, `inter4`; escribe `cortes.csv`. Se puede repetir.
4. Bloque 4: `cell_loss`, `cells4`, `cls4`, `cont4`; escribe `descomposicion_clase.csv`. Se puede repetir.
5. Bloque 5: `cross_epoch`, `opt4`, `optimism4`. Se puede repetir.
6. 6a: `PointCNN`, `make_cnn_r1`, `R1_CFG`, `CTRL_TRAIN_CFG`; controles del control. Se puede repetir (necesita las celdas 2 y 2b de la 7.1).
7. 6b: entrenamiento del control (3 semillas), `runs_r1`, `trained_r1`. **Reentrena y reescribe** `comparacion/control/`.
8. Bloque 7: contrastes del control, `ctx_cuts4`, `cls_ctx4`; escribe `cortes_contexto.csv` y `descomposicion_clase_contexto.csv`. Necesita `runs_r1` (sus huellas están en `config_control.json`).
9. 8a: JSON de productos (`dump4`, `CMP_FILES4`). Se puede repetir.
10. 8b: MLflow del control (**ejecutada una vez; no re-ejecutar**).
11. 8c: tabla desde MLflow y corrida `comparacion` (**ejecutada una vez; no re-ejecutar**).
12. 9a: cierre K1–K4 y `cierre_etapa7.json`. Se puede repetir (necesita la celda 3 de la 7.1 y el notebook guardado).
13. 9b: MLflow `cierre-etapa7` (**ejecutada una vez; no re-ejecutar**).

**Re-ejecución en una sesión nueva**: entorno con GPU; celdas 1–4 y 6 de la 6.1, 1 de la 6.2 y 1 de la 7.1 bastan para los bloques 1–5; para el control y el cierre, además 2 de la 6.2, 1–3 de la 6.4 y 2, 2b y 3 de la 7.1. Para reutilizar el control, cargar los `.pt` de `comparacion/control/` con `make_cnn_r1` y `load_state_dict` y reconstruir `runs_r1` desde `config_control.json` en lugar de correr la 6b.

## Errores de Claude registrados
- Se esperaban 43 filas en la tabla; son 42 (8 + 34): error de suma en la instrucción, sin consecuencia.
- La lista de celdas previas a la 6a quedó en un mensaje anterior y no se repitió junto al bloque: la 6a se ejecutó primero sin `DilatedCNN` (NameError); sin consecuencia.
- La celda del bloque 3 se cortó al copiarla (sin consecuencia).

## Bibliografía
- Shumway & Stoffer, §7.7 (costo esperado de mala clasificación).
- Bonferroni como corrección conservadora de comparaciones múltiples: Dunn, O. J. (1961). Multiple comparisons among means. *JASA* 56(293), 52–64. DOI 10.1080/01621459.1961.10482090 (de memoria, no verificado en esta sesión; fuente canónica).
- Dwork et al. (2015) y Prechelt (1998): ver `etapa7-objetivo3-hiperparametros.md` (reúso del conjunto de validación y parada temprana).
- No se buscó literatura nueva para el control de campo receptivo (ablación estándar); no se encontró en sesiones previas literatura Q2+ que separe contexto y capacidad en modelos profundos sobre FORCE con pozos ciegos.
