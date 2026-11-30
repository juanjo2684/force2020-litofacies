# Etapa 5 — Objetivo específico 3: evaluación con el protocolo y análisis de error (CERRADO, 2026-11-19)

Sesión 20, 2026-11-19, con Claude. Sección 5.3 del notebook del custodio. **Trabajo paralelo, no oficial** (reglas de la sesión 18 en `etapa5-objetivo1-regresion-logistica.md`): nada en `equipo/`, todo en `paralelo/`, sin `evaluate_test` ni en ensayo, sin predicciones sobre los pozos de prueba, MLflow propio con `oficial = false`, rama propia en el repositorio. **Sin modelos nuevos**: todo sale de predicciones guardadas con huella.

**Resumen:**

| elemento | resultado |
|---|---|
| modelos | constante, logística (inferencia), HMM A y HMM B (descriptivos; B exploratorio) |
| reproducción | `evaluate` sobre las predicciones guardadas reproduce exactamente las cifras documentadas de los 4 modelos y los 2 contrastes |
| de dónde sale el error (logística, por pozo) | continuo Ss–SsSh–Sh **60.5%** (SsSh→Sh 25%, Ss→Sh 19%); Ls→Ss 9%; Hal→Ss + Chk→Ss + Anh→Ls **4.8%** |
| qué aprende la logística | gana sobre el constante casi solo en Ss y Ls; SsSh, Marl, Hal, Dol, Tuf y Coal sin mejora; paga con falsas alarmas de arena en lutita |
| A frente a la logística | pierde en rocas abundantes predichas como raras (Ss→Chk, Sh→Tuf) y gana en rocas raras: explica la discrepancia con la exactitud balanceada |
| B frente a la logística | pierde en capas < 3 m (Ss→Sh) y gana en capas > 10 m; neto −0.010 |
| concentración | 19 peores pozos = 35.8% de la pérdida |
| estratos | capas < 1.2 m 3× el error de capas > 10 m; filas a ≤ 8 filas de un contacto: 28% de filas, 44% de la pérdida; **sin `PEF` la ganancia sobre el constante cae de 0.41 a 0.08**; **huecos interiores largos: la logística peor que el constante (−0.30)**; confianza 3: ganancia 0.05 |
| por pozo | H1 distancia al entrenamiento ρ = −0.20 [−0.39, −0.002], real al borde; H2 suite y H3 cuadrantes 15–17 no reales y explicados por composición |
| geología | Halite y Anhydrite = Zechstein; Chalk = Grupo Shetland; pocos pozos (`16/11-1 ST3`, `17/11-1`); Anh→Ls con RHOB 2.93 presente (información no usada); Hal→Ss total con o sin curvas (un pozo de entrenamiento por pliegue) |
| predicciones | cumplidas P1, P2, P4 (parcial), P5, P6, P7, P8; falla P3 |
| productos | `paralelo/etapa5/analisis_error_pozos.parquet` (`99f7ad2a…`), `paralelo/etapa5/analisis_error/`, `paralelo/etapa5/figuras/` (3 PNG), MLflow `analisis-error` `8669017e7b1e493cb11c4d88f563a0b0` |
| controles | los 5 cumplidos |

## Estado de partida (revisión de la sesión 20)

- Notebook: 214 celdas; 5.1 y 5.2 completas con salidas iguales a lo documentado (constante −1.2210 / −1.0718; logística −0.9202 / −0.8201; A −1.1075 / −0.9695; B −0.9301 / −0.8403; A − logística −0.1874; B − logística −0.0100; huellas `206eeefe`, `e7d1e4ad`, `7c4b794c`, `ea0fd552`, `32ac4668`, `7f6d2e86`, `94bf2cb5`, `3a0ac58b`; MLflow `1744acdd…`, `31a8d66b…`). 5.3 solo con encabezado.
- Contadores: 183–187 = 8–12 (re-ejecutadas en la sesión 19), 188–194 = 6–12 (salidas de la sesión 18); falta el 13 (celda borrada). Nombres reutilizados sin riesgo: `w`, `k`, `cls`, `summary`, `ABBR`, `common_tags`; `model` = externo del pliegue 4. En una sesión nueva no existen `oof`, `lr_cv` ni `seg_id`: ninguna celda de la 5.3 depende de ellos.
- **Re-ejecución en sesión nueva**: de la 5.1, las celdas de código 1.ª (`import os, sys, gc, importlib`), 2.ª (`def oof_predict`), 3.ª (`GLOBAL = [...]`) y 5.ª (`import time, joblib`): arranque, constante, `interpolate_gaps`, arreglos; sin entrenamiento. Luego la 5.3. No correr la 4.ª (innecesaria), la 6.ª (reentrena 85 modelos), las siguientes de la 5.1 (dependen de `oof` o duplican MLflow) ni ninguna de la 5.2. En sesión nueva, `CODES` y `ABBR` se definen al inicio de la 5.3.
- Repositorio (clonado el 2026-11-19): `main` = `58c34af`; sin rama paralela; `requirements.txt` sin `mlflow` (pendiente de Juan José).
- Material del curso:
  - Estadística §7.7: P(j|i) (7.104), error total con costos (7.105 × C(j|i)), tasas aparentes (7.119) sesgadas en la muestra de entrenamiento → validación cruzada o bootstrap. **No trata comparación de grupos de pozos ni relación del error con covariables.**
  - Aprendizaje Profundo (sin cambios desde `6ebcff2`): confusión normalizada por fila y lectura de los pares más confundidos (3.6), F1 macro, análisis de error y limitaciones en S06; sin saliencia (solo mapa de atención opcional, 5.5).
  - Sistemas de Aprendizaje Automático: sin material.
- Verificación de la matriz de penalización: con las tasas por filas documentadas de la logística reproduce −0.9269 (−0.9271 con las tasas sin redondear) y el constante −1.1722. Descomposición por filas de la logística (de salidas ya documentadas): SsSh→Sh 25.2%, Ss→Sh 18.9%, Sh→Ss 7.1%, Ls→Ss 6.6%; Hal→Ss 3.0%, Chk→Ss 2.6%, Anh→Ls 0.25%.

## Cifras que condicionan el diseño

- Halite: 8,213 filas en 3 pozos del pool (pliegues 0, 2 y 3); el del pliegue 0 (`16/10-1`) tiene 20 filas → toda predicción de Halite fuera de pliegue viene de un modelo que vio Halite en un solo pozo real.
- Chalk: 11,724 filas en 12 pozos (pliegue 2 con el 43.8% de las filas de Chalk de los 118 pozos); Anhydrite: 1,332 filas en 8 pozos.
- Pozos con cada clase rara en los pliegues 1–4: Halite 2, Chalk 10, Anhydrite 7.
- Faltantes tras interpolar (pool): `PEF` 37.5%, `RXO` 76.8%, `RMIC` 85.2%; 36.4% de filas con alguna curva núcleo ausente. Bandera de barita: 8.5% de las lecturas de `PEF` (máximo 31.9% en un pozo; `25/3-1` 9.4%).
- Espaciamiento: vecino más cercano mediana 7.7 km; clases raras en los cuadrantes 15–17.
- Baja cobertura de contacto (Etapa 3, todos en el pool): `33/9-17`, `15/9-13`, `16/10-1`, `17/11-1`, `31/3-2`, `15/9-17`, `30/6-5`, `25/8-7`. Fuera de `cp_runs`: 15 de 118 (criterio: tramo conjunto de las 5 núcleo ≥ 2,000 filas dentro del sub-tramo), recalculable sin etiqueta.
- Terciles de suite (Etapa 4, 118 pozos): 8–12, 13–14, 15–18 curvas.

## Prerregistro (aprobado por Juan José el 2026-11-19, antes de ejecutar código)

### Datos y modelos
- Pool con `load_split` (celdas de la 5.1). Predicciones leídas de `paralelo/etapa5/` con huella verificada: `oof_logreg.parquet` (logística y constante), `oof_hmm.parquet` (A), `oof_hmm_b.parquet` (B); marginales y probabilidades solo si hacen falta. Ninguna celda lee el curado, el consolidado ni el sellado; nada sobre la prueba.
- Modelos: constante, logística, HMM A, HMM B. Viterbi fuera (descriptivo ya reportado). **Inferencia solo sobre la logística**; A y B descriptivos; B siempre marcado "exploratorio, posterior al prerregistro".

### Análisis por clase
- Tablas de `evaluate` (11 clases evaluables, regla de soporte, P̂(j|i) por filas).
- **Descomposición de la principal**: C_ij = (1/W)·Σ_w (n_w,ij / n_w)·A_ij; Σ_ij C_ij = −principal exactamente. Por modelo, y como diferencia A − logística y B − logística (explica la discrepancia entre principal y exactitud balanceada de A).
- **Evidencia física de las confusiones** (Hal→Ss, Chk→Ss, Anh→Ls) **solo con filas de pozos de los pliegues 1–4** (el protocolo evita inspección con etiqueta del pliegue 0): medianas de `GR`, `RHOB`, `NPHI`, `DTC`, `PEF`, `RDEP` por clase real y por clase confundida, fracción de faltante por curva, fracción con bandera de barita, pozos que contienen cada clase y parte del error de la clase por pozo.

### Análisis por pozo (96 pozos)
- Respuesta: S_w por modelo y **G_w = S_logística,w − S_constante,w**. S_constante,w = −Σ_i π_w,i·A[i, Shale] depende solo de la composición del pozo: es el control de composición.
- Covariables sin etiqueta: `nearest_train` (km al pozo más cercano de los otros 4 pliegues, coordenadas medianas por pozo, sin pozos de prueba); tercil de suite con cortes fijos 8–12 / 13–14 / 15–18 (número de las 20 curvas con algún dato en el pozo); cuadrante (15–17 frente al resto); fuera de `cp_runs` (recalculado); baja cobertura (lista documentada); fracción de faltante de `PEF`, `RXO`, `RMIC` y de filas con hueco núcleo.
- **Asociaciones declaradas (las únicas con inferencia)**, sobre la logística, bootstrap por pozo B = 2000, semilla 0, IC 95% por percentiles; real si el IC excluye 0:
  - H1: Spearman ρ(`nearest_train`, G_w).
  - H2: media de G_w en el tercil 2 − tercil 0 (remuestreo dentro de cada grupo).
  - H3: media de G_w en cuadrantes 15–17 − resto (remuestreo dentro de cada grupo).
  - Con tres asociaciones al 95% la tasa de error conjunta es ~14%; se declara. Todo lo demás es descriptivo.
- Concentración: participación de los pozos peores en la pérdida total Σ_w(−S_w).

### Análisis por fila (estratos vía la columna `stratum` de `evaluate`)
- Posición (`sin_ventana` / `borde` / `interior`): ya calculado; se reporta la ganancia contra el constante y la logística del mismo estrato.
- Huecos (curvas núcleo `GR`, `RHOB`, `NPHI`, `DTC`, `RDEP_log10` tras `interpolate_gaps`): `completa`; `hueco_interior` (toda curva núcleo ausente tiene dato a ambos lados dentro del sub-tramo; > G_max por construcción); `borde_o_no_corrida` (alguna ausente toca el borde del sub-tramo o no se midió en el pozo).
- `PEF`: válido sin bandera / con bandera de barita / ausente.
- Confianza de la etiqueta (1, 2, 3; NaN se reporta).
- Espesor de la capa real (racha de la misma etiqueta dentro de pozo + sub-tramo): < 8 filas (< 1.2 m), 8–19, 20–65, ≥ 66 (> 10 m).
- Distancia al contacto de la etiqueta más cercano dentro del sub-tramo (los extremos del sub-tramo no son contacto): ≤ 8 filas frente a > 8.

### Figuras (skill de visualización cargada antes)
1. Mapa de calor de la descomposición C_ij de la logística.
2. S_constante,w frente a S_logística,w por pozo, con diagonal.
3. Error por fila según el espesor de la capa real, tres modelos.
Las figuras con etiqueta de los representativos quedan para el objetivo 4.

### MLflow y productos
- Una corrida `analisis-error` en `paralelo-etapa5` (`objetivo = 3`, `oficial = false`, `tipo = analisis`), sin métricas `cv_`/`val_`; etiquetas con huellas e identificadores de las corridas de origen; artefactos: tabla por pozo, descomposición, JSON de asociaciones, figuras. No se tocan las corridas cerradas.
- `paralelo/etapa5/analisis_error_pozos.parquet` con huella.

### Predicciones (antes de correr)

| # | predicción | justificación |
|---|---|---|
| P1 | Descomposición por pozo de la logística: celdas del continuo Ss–SsSh–Sh ≥ 50%; Hal→Ss + Chk→Ss + Anh→Ls ≤ 8% | por filas ya se sabe ~61% y ~6% (contraste débil); la ponderación por pozo cambia poco porque Halite vive en 3 de 96 pozos |
| P2 | Los 19 peores pozos (20%) concentran ≥ 33% de Σ_w(−S_w) | los 10 peores suman ~22% |
| P3 | H1: ρ en [−0.3, 0.1], IC con 0 | pozos a 5–8 km, estratigrafía lateralmente continua, el modelo no usa posición |
| P4 | H2 > 0 y H3 < 0 en S_w, pero los IC de G_w incluyen 0 | indicadores de faltante absorben la suite; cuadrantes 15–17 difíciles por composición |
| P5 | Error por fila de la logística en capas < 1.2 m ≥ 2× el de capas > 10 m; ≥ 60% de la pérdida extra de B frente a la logística en capas < 3 m | B suaviza capas delgadas (Coal 0.237 → 0.190) |
| P6 | Filas a ≤ 8 filas de un contacto: participación en la pérdida 1.2–1.6 veces su participación en filas, y < 50% de la pérdida total (por filas) | errores dominantes en intervalos gruesos |
| P7 | Pliegues 1–4: P(Ss \| Chalk, `PEF` ausente o con barita) − P(Ss \| Chalk, `PEF` válido) ≥ 0.2; mediana de `RHOB` en Anhydrite predicha como Limestone > 2.8 g/cm³ | PEF separa calcita (~5.1) de cuarzo (~1.8) pero no anhidrita (~5.1) de calcita; la densidad sí (~2.98 frente a ~2.71); valores de tabla, no verificados en este proyecto |
| P8 | Confianza 3 ≥ 0.2 peor que confianza 1 (puntaje por pozo dentro del estrato) | etiquetas de baja confianza más ruidosas |

Confianza baja a moderada en P2–P8.

### Reglas de lectura
- **Composición**: si una covariable se relaciona con S_constante,w al menos tanto como con S_logística,w (|ρ| o diferencia de medias), el efecto se lee como composición del pozo, no como generalización.
- Si `evaluate` no reproduce exactamente las cifras documentadas, se detiene y se busca el error de alineación antes de seguir.
- Ningún hallazgo cambia los modelos de los objetivos 1 y 2; quedan como hipótesis para las Etapas 6–8, y cualquier cambio de diseño que motiven se valida según el protocolo.
- Nada de lo observado cambia las definiciones de estratos, covariables ni asociaciones.

### Controles de aceptación
1. Huellas de los archivos leídos; filas alineadas con el pool (`WELL`, `DEPTH_MD`, `fold`); el constante guardado = el recalculado.
2. `evaluate` reproduce los 4 puntajes de validación cruzada y del pliegue 0, y los contrastes A − logística y B − logística.
3. La descomposición suma la principal (diferencia < 1e-12) en cada modelo.
4. Covariables: número de curvas de los 7 representativos igual al documentado (`34/10-19` 11, `7/1-1` 14, `16/4-1` 16, `25/4-5` 13, `31/3-2` 14, `25/3-1` 17, `34/4-10 R` 13); `34/4-10 R` fuera de `cp_runs` (tramo más largo 1,762) y los otros 6 dentro; 12 pozos con G_w < 0.
5. `scan_notebook` limpio después de `# 5.`; `registro_ensayo.json` con 5 entradas; sin `registro_prueba.json`; `equipo/` sin cambios.

## Resultados por bloque

Todos los bloques con teoría previa (intuición, ejemplo de 5 datos, esquema).

- **Bloque 1** (arranque, reproducción y tabla por pozo): huellas `206eeefe`, `32ac4668`, `94bf2cb5` verificadas; filas alineadas con el pool; constante guardado = recalculado. `evaluate` reproduce exactamente constante (−1.2210, −1.0718), logística (−0.9202, −0.8201), A (−1.1075, −0.9695) y B (−0.9301, −0.8403); A − logística −0.1874 (15/81), B − logística −0.0100 (29/67). **Controles 1 y 2 cumplidos.** Tabla por pozo (96): puntajes de los 4 modelos, G_w, `nearest_train`, `n_curves`, tercil, cuadrante, tramo conjunto más largo, `in_cp`, baja cobertura, faltantes de `PEF`/`RXO`/`RMIC` y fracción de filas con hueco núcleo. Representativos con el número de curvas documentado; `34/4-10 R` fuera de `cp_runs` (1,762 filas) y los otros 6 dentro; 12 pozos con G_w < 0. **Control 4 cumplido.** Pool: **13 de 96 pozos fuera de `cp_runs`** (los otros 2 de los 15 están en prueba); 8 de baja cobertura; 19 en los cuadrantes 15–17; terciles 34 / 43 / 19. `nearest_train` (km, mín / P25 / mediana / máx por pliegue): 2.3–2.6 / 3.1–6.6 / 7.9–9.8 / 21.7–48.2.
  - Los 12 pozos donde la logística pierde contra el constante (G_w): `33/6-3 S` −0.704, `29/6-1` −0.499, `31/5-4 S` −0.325, `35/8-6 S` −0.316, `35/4-1` −0.283, `34/12-1` −0.271, `25/7-2` −0.246, `36/7-3` −0.210, `17/11-1` −0.069, `34/7-20` −0.059, `35/9-6 S` −0.009, `29/3-1` −0.002. Descriptivo: 6 de 12 con S_const ≥ −0.8 (pozos casi todo Shale; `33/6-3 S` −0.268), 6 de 12 con hueco núcleo en > 65% de sus filas, 5 de 12 a > 19 km del entrenamiento, 3 fuera de `cp_runs`, `17/11-1` de baja cobertura.
- **Bloque 2** (descomposición de la principal): Σ C_ij = −principal en los 4 modelos (**control 3 cumplido**). Logística, celdas principales (por pozo / por filas): SsSh→Sh 25.2 / 25.2%, Ss→Sh 19.1 / 18.9%, **Ls→Ss 9.0 / 6.6%** (sube al ponderar por pozo: caliza en 92 pozos, muchos cortos), Sh→Ss 6.3 / 7.2%, Ls→Sh 4.4%, Marl→Sh 4.3%, SsSh→Ss 4.3%, Sh→SsSh 3.4%, Tuf→Sh 3.2%, Ss→Ls 2.6%. **P1 cumplida**: continuo Ss–SsSh–Sh 60.5%; Hal→Ss + Chk→Ss + Anh→Ls 4.8% (Halite pesa menos por pozo que por filas: 2.2% frente a 3.0%; pozos con sal largos).
  - Pérdida por clase real (constante / logística / A / B): Ss 0.549 / 0.224 / 0.324 / 0.232; SsSh 0.318 / 0.291 / 0.324 / 0.294; Sh 0 / 0.111 / 0.195 / 0.103; Marl 0.059 / 0.065 / 0.059 / 0.065; Ls 0.189 / 0.133 / 0.141 / 0.139; Chk 0.034 / 0.027 / 0.003 / 0.027; Hal 0.020 / 0.020 / 0.018 / 0.020; Tuf 0.033 / 0.033 / 0.028 / 0.033; Coal 0.009 / 0.008 / 0.010 / 0.008; Dol 0.005; Anh 0.004 / 0.003 / 0.002 / 0.003. **La logística gana sobre el constante casi solo en Ss y Ls**; SsSh apenas, Marl empeora, Hal/Dol/Tuf/Coal sin cambio; paga con falsas alarmas de arena en lutita (fila Sh 0 → 0.111).
  - A − logística: pierde en rocas abundantes predichas como raras (Ss→Chk +0.072, Sh→Tuf +0.060, Sh→Marl +0.028, Ss→Sh +0.027, SsSh→Chk +0.027, Ls→Chk +0.025) y gana en rocas raras o en confusiones de carbonato (Ls→Ss −0.040, Ss→Ls −0.022, Chk→Ss −0.021, Sh→SsSh −0.020, Hal→Ss −0.020, Sh→Ls −0.016). **Explica la discrepancia con la exactitud balanceada**: la exactitud balanceada cuenta cada clase igual y premia las ganancias en clases raras; la principal pondera por filas dentro de cada pozo y castiga las pérdidas en Ss/Sh.
  - B − logística (exploratorio): pierde sobre todo en Ss→Sh (+0.016), Ls→Sh (+0.006), SsSh→Sh (+0.005): capas de arena y caliza absorbidas por la lutita; gana poco en falsas alarmas (Sh→Ss −0.004, Ss→Ls −0.004).
  - **P2 cumplida**: los 19 peores pozos concentran **35.8%** de Σ_w(−S_w) (reparto parejo: 19.8%): `16/5-3` 2.688, `35/9-10 S` 2.066, `34/2-4` 2.013, `34/12-1` 1.987, `16/11-1 ST3` 1.936, `17/11-1` 1.911, `34/10-35` 1.734, `25/11-15` 1.716, `25/7-2` 1.707, `16/2-7` 1.686, `25/9-1` 1.540, `36/7-3` 1.519, `16/8-1` 1.461, `25/5-1` 1.368, `31/3-4` 1.365, `15/9-14` 1.322, `29/6-1` 1.262, `32/2-1` 1.188, `25/6-1` 1.157. Cinco de 19 en los cuadrantes 16–17. (Una primera versión del código tomó los 19 mejores por un error de orden, 9.1%; corregida.)
- **Bloque 3** (estratos por fila; función propia que repite el `por_estrato` de `evaluate` sin bootstrap, verificada contra `evaluate` con la posición, diferencia ≤ 1e-12). Puntaje por pozo dentro del estrato (constante / logística / A / B; % filas; pozos; error por fila de la logística; logística − constante; B − logística):
  - Posición: igual a lo documentado (borde −1.5006 / −1.1938 / −1.3526 / −1.2051; ganancia 0.27–0.31 en los tres estratos).
  - Huecos: `completa` 63.6%, 96 pozos, −1.3575 / −0.9378 / −1.0920 / −0.9698, ganancia 0.420, B − log −0.032; `borde_o_no_corrida` 34.9%, 88 pozos, −1.1140 / −0.9272 / −1.0429 / −0.9368, ganancia 0.187; **`hueco_interior` 1.5%, 38 pozos, −1.0928 / −1.3964 / −1.5646 / −1.3723: la logística es 0.30 peor que el constante**; B − log +0.024 (la persistencia cruza el hueco).
  - `PEF`: válido 56.9%, 74 pozos, ganancia **0.414**; barita 5.6%, 59 pozos, 0.285; **ausente 37.5%, 89 pozos, ganancia 0.077** (y el constante es más fácil ahí: −1.136 frente a −1.320): sin `PEF` el modelo pierde casi toda su capacidad; B − log −0.053 sin `PEF`.
  - Confianza: 1 (78.8%, 88 pozos) −1.1700 / −0.8185, ganancia 0.352; 2 (9.4%, 86) −1.4471 / −1.3499, 0.097; 3 (1.8%, 60) −2.2294 / −2.1770, 0.052; `nan` (10.0%, 64 pozos) −1.2362 / −1.2325, 0.004, B − log +0.050 (significado de la confianza vacía no verificado; no se interpreta). **P8 cumplida** (3 − 1 = −1.358) pero mayormente composición: el constante también da −2.23 en confianza 3; lo atribuible al modelo es que su ganancia cae de 0.35 a 0.05.
  - Espesor de la capa real: < 1.2 m (5.4%) −2.3979 / −2.2203 / −2.4829 / −2.3372, error 0.713, B − log −0.117; 1.2–3 m (9.6%) error 0.558, B − log −0.081; 3–10 m (19.4%) error 0.403, B − log −0.012; > 10 m (65.6%) −0.9223 / −0.6827 / −0.8228 / −0.6729, error 0.238, **B − log +0.010**. **P5a cumplida** (razón de error 3.0). **P5b cumplida**: B pierde en capas < 3 m y gana en capas > 10 m; el neto es el −0.010 conocido (el porcentaje 169% sobre el neto no se interpreta).
  - Contacto: ≤ 8 filas 28.3% de las filas, error 0.503, B − log −0.051; > 8 filas error 0.257, B − log +0.007. **P6 cumplida**: 43.6% de la pérdida, razón 1.54.
- **Bloque 4** (asociaciones por pozo, logística, bootstrap por pozo B = 2000, semilla 0):
  - **H1** ρ(`nearest_train`, G) = **−0.201**, IC [−0.390, −0.002], **real** (al borde); en S_log −0.271, en S_const −0.131 → no es composición. **P3 falla** (el IC excluye 0 por 0.002). Lectura: asociación débil; los pozos más lejos del entrenamiento ganan menos; frágil frente a la tasa conjunta de ~14% de las tres asociaciones.
  - **H2** tercil 2 − tercil 0 en G = +0.094, IC [−0.105, 0.327], no real; en S_log −0.080 y en S_const −0.174 → composición. **P4**: IC con 0 cumple; el signo predicho en S_log (> 0) falla.
  - **H3** cuadrantes 15–17 − resto en G = +0.076, IC [−0.103, 0.274], no real; en S_log −0.235 y en S_const −0.311 → **composición**: los pozos de los cuadrantes 15–17 salen peor porque su roca es más difícil; el modelo gana en ellos algo más que en el resto. **P4** cumple en H3.
  - Descriptivo (ρ de Spearman con G / S_log / S_const / B − log): `core_gap` −0.192 / −0.052 / 0.052 / **+0.204**; `miss_pef` −0.128 / −0.156 / −0.039 / +0.213; `rows` −0.178 / −0.047 / 0.127 / +0.163; `n_curves` 0.065 / −0.040 / −0.136 / −0.043; `miss_rxo` 0.036; `miss_rmic` 0.030. Coherente con los estratos: más huecos núcleo → menos ganancia de la logística y más ventaja relativa de B.
  - Grupos: fuera de `cp_runs` (13) ganancia 0.383 frente a 0.288 (S_const −1.527 frente a −1.173); baja cobertura (8) 0.156 frente a 0.314 (S_const −0.989: unidades homogéneas gruesas, casi todo Shale, poco margen); terciles 0/1/2: ganancia 0.246 / 0.326 / 0.341.
- **Bloque 5** (lectura geológica; solo filas de pozos de los pliegues 1–4; predicciones fuera de pliegue de la logística). Medianas (GR, RHOB, NPHI, DTC, PEF válida, RDEP; % faltante RHOB/NPHI/PEF; % barita):
  - Ss (141,917 filas, 76 pozos): 42.7, 2.253, 0.229, 96.1, 3.66, 1.07; 12/32/36%; 6.1%. Ls (44,447, 74): 33.9, 2.513, 0.181, 75.8, 4.99, 2.57; 6/30/33%.
  - Chk (10,711, 11 pozos): 12.2, 2.412, 0.167, 79.8, 5.30, 1.37; 11/22/**72%**. Predicho como Ss 67.7%, Ls 15.6%, Sh 11.2%, Chk 5.3%.
  - Hal (8,193, 2 pozos: `16/11-1 ST3` 4,294, `17/11-1` 3,899): 9.3, 2.072, 0.041, 68.4, —, **1954** (techo de herramienta); 49/47/**100%**. Predicho como Ss 99.8%.
  - Anh (1,315, 8 pozos): 16.6, 2.920, 0.001, 53.0, 5.83, 104; 2/0/77%. Predicho como Ls 54.9%, Anh 18.9%, Ss 11.0%.
  - **P7a cumplida numéricamente pero no concluyente**: P(Ss | Chalk, PEF ausente o con barita) 0.797 (7,696 filas) frente a 0.368 (3,015) con PEF válida, diferencia 0.429. La disponibilidad de PEF es casi constante dentro de cada pozo (solo `16/10-3` y `16/7-6` tienen ambos tipos de filas, con 14 y 2 filas sin PEF; en `16/10-3` la diferencia sale al revés, 0.286 frente a 0.472); `16/5-3` tiene PEF válida y 100% de su Chalk como Ss. La diferencia mezcla curva y pozo. El Chalk se distingue además por GR (12 frente a 43), RHOB y DTC; la PEF mediana de las areniscas es 3.66, no ~1.8 (causa no verificada), lo que reduce el contraste.
  - **P7b cumplida**: RHOB mediana 2.93 en Anh→Ls (722 filas, 6 pozos), presente en el 100%; NPHI −0.007, DTC 53. La información para separarla de la caliza estaba; el modelo lineal muy regularizado no la usó.
  - **Halite**: confusión total con o sin RHOB/NPHI (8,175 de 8,193 filas como Ss; PEF ausente en el 100%). Gana la explicación de un solo pozo de entrenamiento por pliegue más un modelo que no aprovecha lo que ve.
  - Diagnóstico no prerregistrado (descriptivo): **la hipótesis del recorte de RDEP queda refutada**. Con mediana 0.161 y escala 0.323 (filas submuestreadas de los pliegues 1–4), ninguna fila de Hal, Anh, Ls, Chk, Ss ni Sh supera |z| = 10 (la sal queda en z ≈ 9.7, justo debajo). La señal de resistividad de la sal llega entera al modelo.
  - **Estratigrafía** (columna `GROUP`, interpretación, no la etiqueta): Halite 100% Zechstein; Anhydrite 1,266 de 1,315 en Zechstein (resto Boknfjord 28, Shetland 21); Chalk 10,684 de 10,711 en Shetland (Cromer Knoll 23, Rogaland 4). **Las tres confusiones llamativas son dos unidades**: las evaporitas del Zechstein y el chalk del Grupo Shetland, concentradas en pocos pozos de los cuadrantes 15–17 (`16/11-1 ST3` y `17/11-1` tienen las tres rocas y están entre los 19 peores pozos).

- **Bloque 6** (figuras; skill de visualización cargada antes; paleta azul/naranja/aqua validada con el script de la skill, aqua con contraste < 3:1 compensado con marcador, leyenda, rótulo directo y tablas): (1) `etapa5_3_descomposicion_logistica.png`, mapa de calor de C_ij en % (celdas ≥ 1% rotuladas); (2) `etapa5_3_pozos_constante_vs_logistica.png`, S_const frente a S_log por pozo con diagonal, cuadrantes 15–17 en otro color y los 5 pozos que más pierden rotulados (`33/6-3 S`, `29/6-1`, `31/5-4 S`, `35/8-6 S`, `35/4-1`: todos casi Shale, abajo a la derecha); (3) `etapa5_3_error_por_espesor.png`, error por fila por espesor para logística, A y B. Lectura adicional de (3): **B tiene casi el mismo error por fila que la logística en todos los espesores** (0.74 frente a 0.71 en < 1.2 m; igual en > 10 m); su desventaja de −0.117 por pozo en capas delgadas viene de errores más caros (arena → lutita, 3.5), no de más errores. Código probado antes con datos sintéticos y revisado visualmente.
- **Bloque 7** (registro y cierre): tabla por pozo `paralelo/etapa5/analisis_error_pozos.parquet` (`99f7ad2a…`); `paralelo/etapa5/analisis_error/` (`descomposicion.csv`, `estratos.csv`, `perfiles_pliegues1-4.csv`, `asociaciones.json`); MLflow corrida `analisis-error` `8669017e7b1e493cb11c4d88f563a0b0` (etiquetas `objetivo = 3`, `oficial = false`, `tipo = analisis`, huellas de partición, trabajo, matriz, notebook, tabla y predicciones de origen, `run_` de las 4 corridas de origen; métricas `analisis_` sin `cv_`/`val_`; artefactos tabla, tablas y figuras); base copiada a `paralelo/mlflow/`. **Cierre**: `scan_notebook` después de `# 5.` → `[]`; `registro_ensayo.json` con 5 entradas, sin `registro_prueba.json`; `equipo/` sin cambios (7 archivos); huellas de origen intactas (`206eeefe`, `32ac4668`, `94bf2cb5`). **Control 5 cumplido.** La celda de MLflow no debe re-ejecutarse (duplicaría la corrida).

### Revisión de las predicciones

| # | resultado | estado |
|---|---|---|
| P1 | continuo 60.5%; tres confusiones geológicas 4.8% | cumple (contraste débil, declarado) |
| P2 | 35.8% | cumple |
| P3 | ρ = −0.201, IC [−0.390, −0.002] | **falla** (IC excluye 0 por 0.002; ρ dentro del rango) |
| P4 | IC de G con 0 en H2 y H3; H3 < 0 en S_log; H2 en S_log −0.080 (predicho > 0) | cumple en parte |
| P5 | razón 3.0; B pierde en < 3 m y gana en > 10 m | cumple |
| P6 | 28.3% filas, 43.6% pérdida, razón 1.54 | cumple |
| P7 | P7a diferencia 0.429 (no concluyente: confundida con el pozo); P7b RHOB 2.93 | cumple |
| P8 | −1.358 (mayormente composición) | cumple |

### Lectura

1. **El error de los modelos de referencia es sobre todo siliciclástico**: distinguir arena, arena arcillosa y lutita explica el 60% de la principal; las confusiones geológicamente llamativas pesan < 5%. La barra que deben superar los modelos con contexto está en el continuo Ss–SsSh–Sh, no en las clases raras.
2. **La logística es un detector de arena (y algo de caliza) sobre fondo de lutita**: casi toda su ganancia sobre el constante está en Ss y Ls; SsSh casi no mejora.
3. **Las confusiones raras son dos unidades estratigráficas en pocos pozos**: evaporitas del Zechstein (Halite, Anhydrite) y chalk del Grupo Shetland, concentradas en `16/11-1 ST3` y `17/11-1` (cuadrantes 16–17). Para Halite, cada pliegue vio un solo pozo con sal: el problema es de muestra de pozos, no de representación (la hipótesis del recorte de RDEP quedó refutada). Para Anhydrite, la densidad separaba y no se usó.
4. **`PEF` es la curva de la que más depende el modelo**: sin ella la ganancia cae de 0.41 a 0.08 aunque esas filas sean más fáciles para el constante.
5. **Los huecos interiores largos son el único estrato donde la logística es peor que el constante** (−0.30; 1.5% de las filas, 38 pozos).
6. **Distancia**: asociación débil y frágil (ρ = −0.20, IC al borde); los cuadrantes 15–17 y la suite se explican por composición. La lectura "cinco de los diez peores pozos son de los cuadrantes 16–17" (objetivo 1) era composición, no falta de generalización.
7. **La persistencia del HMM ayuda en intervalos gruesos y estorba en capas delgadas**, donde convierte capas reales en lutita con errores caros.
8. **Etiquetas de baja confianza** (11% de filas con confianza 2–3): la logística casi no supera al constante; 10% de filas con confianza vacía (significado no verificado).

## Implicaciones para objetivos y etapas posteriores

- **Objetivo 4**: matriz de transición frente a la escala vertical; verificación de W con la etiqueta (pliegues 1–4); figuras con etiqueta de los representativos (pliegues 1–4). Este objetivo aporta la distribución de espesores de capa de la etiqueta (5.4% de filas en capas < 1.2 m, 65.6% en capas > 10 m) y la concentración del error cerca de los contactos.
- **Etapa 6 (hipótesis, no decisiones)**: el tratamiento de huecos interiores > G_max importa (único estrato peor que el constante); la ausencia de `PEF` en 37.5% de las filas limita fuertemente a un modelo por fila; las clases del Zechstein y del Shetland dependen de pocos pozos (pesos de clase no resuelven la falta de pozos).
- **Etapa 7**: la ganancia del contexto debe leerse en el continuo Ss–SsSh–Sh y por espesor de capa y distancia al contacto, contra la logística del mismo estrato; un modelo con contexto debe no repetir el defecto de B (absorber capas delgadas).
- **Etapa 8**: repetir este análisis (descomposición, estratos, asociaciones) sobre el modelo final y, tras la evaluación única, sobre las predicciones de prueba; estrato de confianza de la etiqueta; investigar el significado de la confianza vacía.
- **Cortafuegos**: nada de esto cambia los modelos de los objetivos 1 y 2. Los hallazgos usan predicciones fuera de pliegue que incluyen el pliegue 0; si motivan diseño en las Etapas 6–7, la evidencia física de apoyo es la de los pliegues 1–4 y cualquier cambio se valida según el protocolo.
- **Repositorio**: agregar `mlflow` a `requirements.txt` y subir el trabajo paralelo (objetivos 1–3) en rama propia.

## Celdas del notebook (sección 5.3, todas nuevas)

1. Bloque 1, celda 1: carga con huellas, alineación, reproducción de cifras y contrastes.
2. Bloque 1, celda 2: tabla por pozo y covariables sin etiqueta.
3. Bloque 2, celda 3: descomposición de la principal, P1 y P2 (con la línea corregida de P2).
4. Bloque 3, celda 4: estratos por fila, P5, P6, P8.
5. Bloque 4, celda 5: asociaciones H1–H3 y descriptivos.
6. Bloque 5, celda 6: perfiles de los pliegues 1–4 y P7.
7. Diagnóstico no prerregistrado: recorte de RDEP y `GROUP`.
8. Bloque 6, celda 7: figuras.
9. Bloque 7, celda 8: productos, MLflow y cierre (no re-ejecutar).

**Re-ejecución en una sesión nueva**: celdas de código 1.ª, 2.ª, 3.ª y 5.ª de la 5.1; luego la 5.3 en orden sin la celda 8 (definir antes `CODES` y `ABBR` si no existen).

## Bibliografía

- Shumway, R. H. & Stoffer, D. S. *Time Series Analysis and Its Applications*, 3.ª ed., §7.7 (ecs. 7.104, 7.105, 7.119).
- Meyer, H. & Pebesma, E. (2021). Predicting into unknown space? Estimating the area of applicability of spatial prediction models. *Methods Ecol. Evol.* 12(9), 1620–1633. DOI 10.1111/2041-210X.13650 (verificado; cuartil no verificado). Relación entre error y distancia al entrenamiento.
- Ellis, D. V. & Singer, J. M. (2007). *Well Logging for Earth Scientists*, 2.ª ed., Springer. DOI 10.1007/978-1-4020-4602-5 (verificado; libro). Respuesta de minerales en los registros; página no verificada.
- Sodir/FORCE (2020): retrospectiva técnica y resumen geológico (literatura gris; errores de etiqueta documentados).
- **No se encontró literatura Q2+ verificable que relacione el error de litofacies con la distancia entre pozos o la disponibilidad de curvas bajo evaluación por pozos ciegos.**
