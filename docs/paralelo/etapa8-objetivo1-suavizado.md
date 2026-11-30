# Etapa 8, objetivo 1 — Aplicar suavizado estructurado sobre las predicciones para respetar la continuidad de las capas (trabajo paralelo)

Estado: **CERRADO** (sesión 30, 2026-11-28). **No se adopta suavizado: las candidatas `cnn_s0` y `bilstm_s0` siguen con sus salidas crudas.** Trabajo paralelo, no oficial (reglas de la sesión 18). Productos en `paralelo/etapa8/suavizado/`; MLflow `paralelo-etapa8`, `oficial = false`. Nada en `equipo/`; sin `evaluate_test`; sin predicciones sobre la prueba; sin reentrenar ningún modelo.

## Revisión inicial (sesión 30)

- Hoja de ruta, Etapa 8: OE1 suavizado, OE2 análisis de error, OE3 calibración y confianza, OE4 saliencia. La regla de costo mínimo no figura en la hoja de ruta (viene de la bitácora, sesiones 16, 25, 27, 28). **Orden de ejecución acordado: OE1 → OE3 (calibración, costo mínimo, designación del modelo de despliegue) → OE2 → OE4.** OE1 puede ir primero porque el suavizador elegido no necesita probabilidades calibradas (ver S3); el análisis de error va al final, sobre el flujo ya fijado.
- Notebook: 316 celdas; 7.4 completa (13 celdas con salidas; cierre K1–K4 en `True`); sección 8 solo con los encabezados `# 8` y `## 8.1`. Contadores vacíos (orden no verificable desde el archivo).
- Repositorios clonados el 2026-11-28: equipo `juanjo2684/force2020-litofacies` sin cambios (`58c34af`; ramas `main` y `etapa4-completa`): sin Etapas 6–8 oficiales, sin rama paralela, sin `mlflow` en `requirements.txt` (lista de PR no consultada). Curso `EAFIT-IA/si7011-DeepLearning` sin cambios (`6ebcff2`): no trata calibración (S06: "Not covered"), HMM, CRF, Viterbi ni suavizado de predicciones.
- Estadística: suavizador de Kalman (Prop. 6.2, ec. 6.46–6.48; estado continuo lineal gaussiano) y su forma de densidad (6.52–6.53), que con estado discreto es el paso hacia atrás del HMM; HMM en §6.8 (Ej. 6.17, filtro 6.152–6.153); suavizadores de series continuas en el cap. 2 (media móvil, núcleo, lowess, splines; `chapter2_examples.R`). **No cubre modelos de duración ni semi-Markov**: literatura externa.

### Inconsistencias registradas
1. La precisión de re-ejecución de la sesión 29 (bitácora y `etapa7-objetivo4-comparacion.md`) omite la celda 2 de la 6.2: `ref_arr` solo se define en ella (celda 248) y la celda 1 de la 7.1 la usa. El prerregistro de la 7.4 sí la incluía.
2. El protocolo (§3) permite elegir suavizado y calibración en el pliegue 0; la regla de Juan José prohíbe ajustar parámetros fuera de los pliegues 1–4. Compatibles solo si en el pliegue 0 se elige de una rejilla con regla prerregistrada. Aquí: un solo λ, sin la etiqueta del pliegue 0. Una temperatura ajustada en el pliegue 0 (OE3) violaría la regla: a resolver en OE3.
3. "31 configuraciones" mezcla unidades (30 corridas de los objetivos 1–3 + el control como 1). Hay 33 modelos entrenados y 11 configuraciones. Lo que genera optimismo son las decisiones tomadas con la etiqueta del pliegue 0: parada (33), penalización (no), α (0).
4. El producto de OE1 dice "predicciones finales suavizadas": supone que se adopta el suavizado y que no hay cambios posteriores (OE3). Aquí: predicciones suavizadas comparadas con la cruda; "finales" al cerrar OE3.
5. Vigentes: `transiciones.npz` trae los conteos del pliegue 0 (no se usa); `pool` y `y_all` en memoria traen la etiqueta del pliegue 0 (todo se enmascara con `in_train`); las permanencias de la sesión 19 llevan seudoconteo (no se usan).

## Decisiones (aprobadas por Juan José el 2026-11-28)

| # | decisión | valor | criterio |
|---|---|---|---|
| S1 | suavizador | **Markov oculto de duración explícita (semi-Markov)**, marginales hacia adelante–hacia atrás, decisión por argmax | Etapa 5 obj. 4: duración no geométrica (exceso de capas finas, cola gruesa); HMM de primer orden ya perdió (B −0.010, real); Viterbi peor que las marginales con métrica por fila; filtro de moda o mínima longitud borra capas reales (mediana de capa 1.37 m; < 1.2 m: Dol 83%, Ls 72%, Coal 48%) |
| S2 | salidas | deciden `cnn_s0` y `bilstm_s0`; semillas 0–2 de cada arquitectura (cifra del informe = media por pozo); semillas 0–2 del control `cnn_r1` (nunca candidato). Sin ensambles | sesión 29 (C1) |
| S3 | emisión | e_t(s) = p_t(s)^λ con p de la softmax guardada, piso 1e-12; **sin dividir por el prior** | la división por el prior arruinó al HMM A; con p^λ una temperatura global T equivale a λ/T (el normalizador de la fila se cancela): no hace falta calibrar para OE1. Si OE3 adopta una calibración por clase, este contraste se repite una vez (declarado) |
| S4 | parámetros estructurales | solo con la etiqueta de los pliegues 1–4 (ver prerregistro) | regla de Juan José |
| S5 | único parámetro elegido en el pliegue 0 | λ, por la regla de densidad de contactos, **sin la etiqueta del pliegue 0** | las redes no tienen predicciones fuera de muestra en los pliegues 1–4; usar las de entrenamiento sesgaría λ; generarlas exigiría reentrenar |
| S6 | contrastes | 5 declarados, lectura conjunta con Bonferroni al 99% (k = 5) | precedente C4 (sesión 29) |
| S7 | adopción | por arquitectura, solo si el contraste suavizado − crudo de la candidata es real y positivo; si no, cruda | precedente α (sesión 28) |
| S8 | regla de costo mínimo | fuera de OE1 (OE3), sobre la salida que adopte OE1 | requiere calibración |

## Prerregistro (escrito antes de ejecutar código)

### Datos y frontera
- Arranque: celdas 1–4 de la 6.1, 1–2 de la 6.2 y 1 de la 7.1 (más la 6 de la 6.1 antes de MLflow). Ninguna carga nueva con etiqueta; ninguna celda lee el curado, el consolidado ni el sellado.
- Entradas: predicciones guardadas del pliegue 0 de `cnn_s0–2`, `bilstm_s0–2` (`paralelo/etapa7/`, huellas en `config.json`) y `cnn_r1_s0–2` (`paralelo/etapa7/comparacion/control/`, huellas en `config_control.json`); π̃ de `paralelo/etapa6/desbalance.json`.
- La etiqueta de los pliegues 1–4 solo estima Q, duraciones, D_max y la densidad de referencia. La etiqueta del pliegue 0 solo entra en `evaluate` y en los contrastes declarados; no entra en la elección de λ.
- Nada de lo observado mueve W_ref, las candidatas, α, las arquitecturas ni las predicciones de las redes.

### Modelo
- Estados = 12 clases. Representación como cadena con contador de duración: estado (s, k), k = 1…D_max; desde (s, k < D_max) la capa termina con riesgo h_s(k) = g_s(k)/S_s(k) o pasa a (s, k + 1); en (s, D_max) sigue con probabilidad ρ_s (cola geométrica) o termina; al terminar pasa a (s′, 1) con Q(s, s′), s′ ≠ s.
- **Q** (cadena encajada, diagonal 0): conteo de contactos i → j entre filas consecutivas del mismo pozo y sub-tramo, en el orden de las filas (de arriba abajo), etiqueta de los pliegues 1–4, +1 en cada celda fuera de la diagonal, normalizada por fila. Asimetrías ≤ 0.12 (Etapa 5): el sentido no importa.
- **Duración** g_s(d) en filas: lognormal con μ, σ = media y desviación de ln(d) de las capas interiores (sin tocar el borde del sub-tramo) de los pliegues 1–4; clases con < 30 capas interiores (Halite, Basement) usan la lognormal de todas las capas; discretizada g(d) = Φ((ln(d + 0.5) − μ)/σ) − Φ((ln(d − 0.5) − μ)/σ) para d ≥ 2, g(1) = Φ((ln 1.5 − μ)/σ).
- **D_max** = percentil 99 de las longitudes (filas) de las capas interiores de los pliegues 1–4, todas las clases. **ρ_s** = m_s/(1 + m_s), con m_s = media residual E[d − D_max | d ≥ D_max] de la lognormal discretizada de la clase.
- **Inicio**: (s, 1) con probabilidad π̃_s (pliegues 1–4, recalculado y verificado contra `desbalance.json`). Reinicio en cada sub-tramo (unidad de la Etapa 6). **Censura a la derecha** de la última capa: β_T = 1 (equivale a usar la supervivencia). La primera capa empieza "nueva" (aproximación declarada).
- Hacia adelante–hacia atrás escalado (ec. 6.152–6.153 del curso sobre la cadena con contador); marginal de la clase = suma sobre k; decisión = argmax (empate → menor índice). **Crudo** = `y_pred` guardado.

### Regla de λ (sin la etiqueta del pliegue 0)
- D_ref = contactos por km de la etiqueta de los pliegues 1–4 (esperado 184.2).
- Rejilla Λ = {∞, 4, 2, 1, 0.5, 0.25, 0.125, 0.0625} (∞ = salida cruda).
- Por arquitectura (cnn, bilstm, cnn_r1), con la semilla 0: λ* = el mayor λ de Λ cuya salida suavizada en el pliegue 0 tenga ≤ D_ref contactos/km. Si la cruda ya cumple → λ* = ∞ (no se suaviza; el contraste de esa arquitectura es 0 por construcción). Si ninguno cumple → 0.0625 (borde, se reporta). λ* se aplica a las tres semillas.
- No se calcula ninguna métrica con etiqueta sobre λ ≠ λ*.

### Contrastes declarados (pliegue 0, diferencia pareada por pozo)
1. HSMM(`cnn_s0`) − `cnn_s0` (decide la CNN).
2. HSMM(`bilstm_s0`) − `bilstm_s0` (decide la BiLSTM).
3. HSMM(CNN1) − CNN1, medias de semillas.
4. HSMM(CNN1) − CNN339, medias de semillas (crudas).
5. [HSMM(CNN1) − CNN1] − [HSMM(CNN339) − CNN339], medias de semillas.

Regla: real si el IC 95% bootstrap por pozo excluye 0 (protocolo); robusto si además lo excluye el IC de Bonferroni (1 − 0.05/5). Adopción (S7) solo con 1 y 2. Lectura conjunta: 3 real y positivo y 5 positivo y real → el prior de continuidad reproduce parte del contexto aprendido (sustitutos); 3 real pero 1–2 no → la red ya contiene esa continuidad; 3 no real → el +0.033 del contexto no es continuidad sino patrón local en los contactos. Descriptivo (sin contraste): medias de semillas suavizado − crudo de la CNN y la BiLSTM, estratos, clases, contactos/km.

### Reglas de lectura y alarmas
- Principal > −0.35 en cualquier salida suavizada, o suavizado − crudo > +0.05 en una candidata → se detiene y se busca fuga primero.
- Un control fallido detiene el objetivo. Cualquier cambio después de ver el pliegue 0 se marca "posterior al prerregistro".
- Halite, Anhydrite y `SGR` no juzgables en el pliegue 0. La diferencia suavizado − crudo comparte la misma red: el optimismo de la parada (~0.04 en las s0) se cancela en buena parte.
- Reúso del pliegue 0: este objetivo agrega 1 configuración del suavizador (sin selección por métrica), 2 decisiones de adopción y 5 contrastes.

### Controles de aceptación
1. **Frontera**: Q, duraciones, D_max, π̃ y D_ref solo con filas `in_train`; recalculados con la etiqueta del pliegue 0 permutada o constante → idénticos. Contactos de los pliegues 1–4 = 26,652 y D_ref = 184.2 (Etapa 5).
2. **Entradas**: huellas de las 9 predicciones = registro; claves = pliegue 0; probabilidades suman 1 (tolerancia 1e-5); argmax de las probabilidades frente a `y_pred` (diferencias reportadas); `evaluate(y_pred)` = JSON guardado.
3. **Suavizador**: (a) igual a la enumeración exhaustiva en un ejemplo de 5 filas con 3 clases, D_max = 3, cola y censura (dif. < 1e-12); (b) con duraciones geométricas igual al HMM de primer orden (dif. < 1e-10); (c) con λ = 1000, concordancia con el argmax crudo ≥ 0.999; (d) marginales finitas que suman 1.
   - *Enmienda del control 3c (2026-11-28, antes de ejecutarlo con datos reales; detectada en la prueba sintética)*: con λ = 1000 el prior todavía puede cambiar filas con empate casi exacto entre las dos primeras clases (en datos sintéticos, 0.5% de las filas), así que "concordancia ≥ 0.999" puede fallar sin error de código. Criterio nuevo: toda discrepancia con el argmax crudo ocurre en filas con brecha de log-probabilidad < 0.05 entre la clase cruda y la elegida (con λ = 1000 el prior, de magnitud ≤ ~40 en log, solo puede invertir brechas menores que ~0.04); la concordancia se reporta.
4. **Filas**: cada fila del pliegue 0 suavizada exactamente una vez; claves = pliegue 0.
5. **Regla de λ**: no recibe etiquetas; con la etiqueta del pliegue 0 permutada, mismo λ*.
6. **Cierre**: `scan_notebook` limpio después de `# 5.`; 5 ensayos sin `registro_prueba.json`; `equipo/` con los mismos 7 archivos; huellas de las Etapas 5–7 (`cierre_etapa7.json`) intactas.

### Predicciones (antes de correr; confianza baja)

| # | predicción |
|---|---|
| P1 | contactos/km crudos en el pliegue 0: `cnn_s0` ~160 [110, 230]; `bilstm_s0` ~120 [80, 180]; `cnn_r1_s0` ~260 [180, 350] |
| P2 | λ* = ∞ en al menos una candidata; λ* finito en CNN1 |
| P3 | contrastes 1 y 2 entre 0.000 y +0.01, no reales → crudas |
| P4 | contraste 3: +0.005 [−0.02, +0.03], no real |
| P5 | contraste 4: ≈ −0.03, negativo (al borde de ser real) |
| P6 | contraste 5: ≈ +0.005, no real |
| P7 | exhaustividad de Coal en CNN1 suavizada baja ≥ 0.03 |
| P8 | densidad suavizada 184 ± 15 contactos/km (por construcción) |

### Productos y MLflow
- `paralelo/etapa8/suavizado/`: `parametros_hsmm.json` (Q, μ, σ, D_max, ρ, π̃, D_ref, huellas de origen), `densidad_contactos.csv`, `seleccion_lambda.json`, `pred_pliegue0_<corrida>_hsmm.parquet` (12 marginales + `y_pred`), `evaluate_pliegue0_<corrida>_hsmm.json`, `contrastes_suavizado.json`, `config_suavizado.json`.
- MLflow `paralelo-etapa8`: madre `suavizado-hsmm` con 9 hijas (tags `oficial = false`, `objetivo = 1`, `fuente_run_id`, `pred_sha256` de origen y de salida, `lambda`) y decisión `seleccion-suavizado` (`tipo = decision`). Base copiada a `paralelo/mlflow/mlflow.db`.

## Plan de bloques
1. Carga, huellas y diagnóstico sin etiqueta (contactos/km y espesores predichos); referencia de los pliegues 1–4.
2. Parámetros desde los pliegues 1–4 (Q, duraciones, D_max, ρ, π̃) y control 1.
3. Suavizador y control 3.
4. Regla de λ (sin etiqueta) y control 5; suavizado de las 9 corridas y control 4.
5. Evaluación y contrastes declarados.
6. Productos, MLflow y cierre (control 6).

## Resultados

Todos los bloques con teoría previa (intuición, ejemplo de 5 datos, esquema).

### Bloque 1 — carga, huellas y densidad de contactos (sin la etiqueta del pliegue 0)
- **Control 2 cumplido**: huellas de las 9 predicciones iguales al registro (candidatas = `config_hiperparametros.json`), claves = pliegue 0, probabilidades suman 1 (< 1e-5; del orden de 4e-8 por venir de float32, la tabla imprimió 0.0 por redondeo), argmax de las probabilidades = `y_pred` en todas las filas (0 diferencias), `evaluate` = JSON guardados. Probabilidad mínima 1.1e-12 (`cnn_s2`) a 3.8e-7 (BiLSTM), ningún cero: el piso de 1e-12 no altera nada.
- Referencia de los pliegues 1–4: 26,652 contactos en 144.73 km → **D_ref = 184.15 contactos/km** (la Etapa 5 dio 184.2 con 144.7 km; mismo conteo, distinto redondeo). Capas (todas, incluidas las censuradas): 26,843; fracción < 8 filas 0.414; mediana 1.37 m.

| corrida | contactos/km | capas < 8 filas | capa mediana (m) |
|---|---|---|---|
| etiqueta, pliegues 1–4 | 184.1 | 0.414 | 1.37 |
| cnn_s0 / s1 / s2 | 145.6 / 132.4 / 120.3 | 0.526 / 0.511 / 0.496 | 1.06 / 1.06 / 1.22 |
| bilstm_s0 / s1 / s2 | 108.2 / 87.6 / 94.4 | 0.402 / 0.413 / 0.363 | 1.52 / 1.52 / 1.67 |
| cnn_r1_s0 / s1 / s2 | 255.0 / 249.2 / 265.4 | 0.688 / 0.688 / 0.675 | 0.61 |

- **Consecuencia de la regla prerregistrada (sin etiqueta del pliegue 0)**: las dos candidatas ya están por debajo de D_ref → **λ*_cnn = λ*_bilstm = ∞**: no se suavizan, los contrastes 1 y 2 valen 0 por construcción, no se adopta suavizado para ninguna candidata y el segundo término del contraste 5 es 0. Solo la red por fila (255 contactos/km) recibe λ finito (bloque 4). La regla no se cambia: cualquier suavizado de las candidatas sería posterior al prerregistro.
- **P1 cumplida** (145.6 ∈ [110, 230]; 108.2 ∈ [80, 180]; 255.0 ∈ [180, 350]); **P2, primera parte, cumplida en las dos candidatas**.
- Lectura descriptiva: las redes con contexto **subsegmentan** (CNN 65–79% y BiLSTM 48–59% de los contactos de la etiqueta), y la CNN339 lo hace con exceso de capas cortas (≈ 0.51 frente a 0.41): pierde contactos reales y parpadea en otros puntos. Un suavizador que solo reduce contactos no corrige eso. La BiLSTM tiene la fracción de capas cortas de la etiqueta con la mitad de sus contactos. La red por fila sobresegmenta (255/km; 69% de capas cortas). Insumo para OE2.

### Bloque 2 — parámetros desde los pliegues 1–4
- **Control 1 cumplido** (tras corregir un NaN, ver abajo): Q, μ, σ, g, ρ, π̃ y D_max idénticos con la etiqueta del pliegue 0 permutada o constante; 26,652 contactos (= referencia); π̃ = `desbalance.json` (tolerancia 1e-6).
- Precisiones de implementación: σ con divisor n (máxima verosimilitud de la lognormal); D_max = techo del percentil 99; la cola de la lognormal discretizada se calcula con la función de supervivencia (`norm.sf`): la primera ejecución con `norm.cdf` redondeó a 0 la masa de Dolomite más allá de D_max (≈ 3e-19), dio ρ = NaN y el control 1 salió `False` solo porque NaN ≠ NaN; la corrección no cambió ningún otro valor (verificado contra `norm.sf` directo). El riesgo S(k) se acumula desde la cola (sin cancelación).
- **D_max = 416 filas (63.2 m)**; 12 × 416 = 4,992 estados con contador. Masa más allá de 10⁶ filas ≤ 2e-15.
- Duraciones (lognormal, filas): mediana e^μ en m — Ss 1.84, SsSh 1.41, Sh 3.04, Marl 1.59, Dol 0.73, Ls 0.97, Chk 3.60, Anh 1.56, Tuf 2.97, Coal 1.15; Halite (27 capas interiores) y Basement (0) con la lognormal agrupada (1.85 m). g(1) entre 0.002 (Coal) y 0.054 (Anh); ρ 0.96–0.997.
- Diagnóstico de ajuste (descriptivo): la lognormal subestima algo las capas < 8 filas frente a lo observado en la Etapa 5 (Ls 0.57 frente a 0.72; Marl 0.38/0.44; SsSh 0.42/0.47; Ss 0.34/0.38; Sh 0.24/0.27; Coal 0.49/0.48; Dol 0.82/0.83). Límite declarado: el prior tenderá a absorber caliza delgada en la rama de CNN1.
- Q (sentido de las filas, de arriba abajo) reproduce la cadena encajada de la Etapa 5: Ss→SsSh 0.50, SsSh→Sh 0.54, Sh→SsSh 0.41, Chk→Ls 0.67, Hal→Anh 0.50, Dol→Sh 0.86, Coal→Ss 0.32. La fila de Basement queda uniforme (sin salidas; clase ausente del pliegue 0).

### Bloque 3 — suavizador y control 3
- Implementación: hacia adelante–hacia atrás escalado sobre la cadena con contador (12 × 416), por sub-tramo; se guardan por fila solo α(s, 1), β(s, 1), el fin de capa y los factores de escala; la marginal se obtiene como (inicios acumulados hasta t) − (fines acumulados antes de t). Riesgos finitos en [0, 1].
- **Control 3 cumplido**: (a) enumeración de 3⁵ caminos con cola y censura, dif. 3.3e-16; (b) duraciones geométricas = HMM de primer orden, dif. 1.2e-14; (c, enmendado) λ = 1000 sobre `cnn_r1_s0`: concordancia 0.9996 con el argmax crudo, brecha máxima de log-probabilidad en las discrepancias 0.0137 < 0.05; (d) marginales finitas, suma 1 a 4.8e-13, mínimo −8.5e-14 (redondeo).
- Tiempo: 34 s por pasada sobre las 234,596 filas del pliegue 0 (CPU de Colab).
- Precisión para el bloque 4: la tolerancia de suma 1 del control 4 es 1e-6 porque las salidas con λ* = ∞ son las probabilidades crudas en float32.

### Bloque 4 — regla de λ (sin etiqueta) y suavizado de las 9 corridas
- Trazas (contactos/km en el pliegue 0, sin etiqueta): cnn [∞: 145.6] → **λ* = ∞**; bilstm [∞: 108.2] → **λ* = ∞**; cnn_r1 [∞: 255.0; 4: 95.2] → **λ* = 4** (el mayor de la rejilla; ya con él la densidad cae por debajo de D_ref).
- **Control 4 cumplido** (9 salidas de 234,596 × 12, finitas, suma 1 a 1e-6); **control 5 cumplido** (la regla solo recibe probabilidades y sub-tramos; `PRM8` no depende de la etiqueta del pliegue 0, control 1). Tiempo 2.5 min.
- Candidatas sin cambios (0 filas cambiadas). CNN1 con λ = 4: cambian solo el 2.6–3.1% de las filas, pero los contactos caen de 249–265 a 92–98 por km, las capas < 8 filas de 0.68 a 0.36–0.41 y la capa mediana de 0.61 a 1.52–1.67 m. El parpadeo de la red por fila está en pocas filas con probabilidades casi empatadas: cualquier prior estructural lo elimina en bloque. Con el suavizado, CNN1 queda con las estadísticas de capa de la BiLSTM cruda (88–108 contactos/km; 0.36–0.41 de capas cortas; 1.52–1.67 m).
- **P2 cumplida** (∞ en las dos candidatas; finito en CNN1). **P8 falla**: 95.2 contactos/km, no 184 ± 15. La rejilla prerregistrada no tenía valores mayores que 4; el suavizado más débil disponible ya sobrepasa el objetivo. Se mantiene λ* = 4 (regla prerregistrada, aplicada sin cambios). Límite de lectura: si el contraste 3 sale negativo, no se puede separar "el suavizado no ayuda" de "el suavizado más débil de la rejilla sobresuaviza".

### Bloque 5 — evaluación y contrastes declarados (primer uso de la etiqueta del pliegue 0 en este objetivo)
- Decisión previa: se mantuvo λ* = 4 para CNN1 (opción A, prerregistrada); no se amplió la rejilla.

| contraste | diferencia | IC 95% | real | gana / pierde / empata | Bonferroni 99% | robusto |
|---|---|---|---|---|---|---|
| 1 HSMM(cnn_s0) − cnn_s0 | 0.0000 | [0, 0] | no | 0 / 0 / 20 | [0, 0] | no |
| 2 HSMM(bilstm_s0) − bilstm_s0 | 0.0000 | [0, 0] | no | 0 / 0 / 20 | [0, 0] | no |
| 3 HSMM(CNN1) − CNN1 (medias) | +0.0043 | [−0.0013, +0.0102] | no | 13 / 7 / 0 | [−0.0036, +0.0126] | no |
| 4 HSMM(CNN1) − CNN339 (medias) | −0.0288 | [−0.0608, −0.0025] | sí | 7 / 13 / 0 | [−0.0704, +0.0052] | no |
| 5 interacción | +0.0043 | [−0.0013, +0.0102] | no | 13 / 7 / 0 | [−0.0036, +0.0126] | no |

- **Adopción: ninguna** (`cnn`: no; `bilstm`: no). Las candidatas siguen siendo las salidas crudas de `cnn_s0` y `bilstm_s0`. Alarma de fuga: no.
- Medias de semillas (crudo → suavizado): CNN −0.6464 → −0.6464; BiLSTM −0.6809 → −0.6809; CNN1 −0.6795 → −0.6752. Por corrida de CNN1: −0.6822 → −0.6764, −0.6662 → −0.6630, −0.6901 → −0.6862; F1 macro baja en las tres (media 0.296 → 0.287); exactitud sube ~0.003.
- Estratos (CNN1, por semilla): interior mejora 0.003–0.005; borde y sin ventana ±0.005 sin patrón.
- Exhaustividad de CNN1 (media de semillas): **Coal 0.123 → 0.085 (−0.037)**, SsSh −0.010, Marl −0.007, Chalk −0.001; Shale +0.006, Sandstone +0.003, Limestone +0.002.
- **Predicciones**: P1, P2, P3, P4, P5, P6 y P7 cumplidas; P8 falla (bloque 4).

### Lectura
1. **No se adopta ningún suavizado.** La regla sin etiqueta ya excluía a las candidatas: sus salidas tienen menos contactos que la geología (subsegmentan); un suavizado que solo quita contactos no tiene qué corregir en ellas.
2. **En la red por fila, el suavizado cambia mucho la forma y casi nada la métrica**: quita el 63% de los contactos cambiando el 3% de las filas y gana +0.004 (no real). El parpadeo estaba en filas con probabilidades casi empatadas, de costo similar con cualquiera de las dos clases. La continuidad de la salida y el puntaje de penalización son casi independientes en este régimen.
3. **El prior de continuidad no sustituye al contexto aprendido**: cierra el 13% de la brecha CNN339 − CNN1 (0.0043 de 0.0331); HSMM(CNN1) sigue 0.029 por debajo de la CNN339 (real, no robusto). Según la lectura prerregistrada (contraste 3 no real): **el +0.033 del contexto no es continuidad de capas sino patrón local cerca de los contactos** (coherente con la Etapa 7: 54% del aporte del contexto a ≤ 8 filas de un contacto).
4. **El límite de la opción A queda acotado**: el suavizado más débil de la rejilla no dañó la métrica (+0.004), así que un λ mayor (menos suavizado) daría un efecto entre 0 y +0.004; la conclusión no depende de la granularidad de la rejilla.
5. **Costo del suavizado**: absorbe capas delgadas reales (Coal −0.037, SsSh, Marl) y baja el F1 macro, como el HMM B de la Etapa 5. La recuperación de Coal y de las rocas raras queda para la regla de costo mínimo (OE3), no para el suavizado.
6. **Reúso del pliegue 0**: 9 evaluaciones nuevas (6 idénticas a las crudas), 5 contrastes declarados, 2 decisiones de adopción (ambas "no", el valor por defecto); ninguna selección por métrica.

### Bloque 6 — productos, MLflow y cierre
- Precisión de los productos: cuando λ* = ∞ la salida suavizada es la cruda; no se duplica el archivo y se registra la huella original (`config_suavizado.json`, `salidas_pred_sha256`). Solo se guardan las predicciones y `evaluate` de CNN1 suavizada.
- `paralelo/etapa8/suavizado/`: `parametros_hsmm.json` `69fd36b2`, `densidad_contactos.csv` `c87eaefc`, `seleccion_lambda.json` `2916dc3a`, `contrastes_suavizado.json` `f6e9058b`, `config_suavizado.json` `b2e64eed`, `pred_pliegue0_cnn_r1_s0/s1/s2_hsmm.parquet` `18f95c93` / `bf2be624` / `cde2ad7f`, `evaluate_pliegue0_cnn_r1_s0/s1/s2_hsmm.json` `7b4249d4` / `9eb44322` / `c36c63f6`, `mlflow_run_ids.json` `b0933ac1`.
- MLflow `paralelo-etapa8` (experimento nuevo): madre `suavizado-hsmm` `ff73c84f226f4735862bbd3b60584054` (parámetros, Q y duraciones, densidades, selección de λ) con 9 hijas `<corrida>_hsmm` (tags `lambda`, `candidata`, `fuente_run_id`, huellas de origen y salida; métricas `val_` y contactos/km): `cnn_s0_hsmm` `ca429bfd…`, `cnn_s1_hsmm` `81b7edc4…`, `cnn_s2_hsmm` `f9564e5a…`, `bilstm_s0_hsmm` `7ddbb099…`, `bilstm_s1_hsmm` `e8af8541…`, `bilstm_s2_hsmm` `8b1ea26b…`, `cnn_r1_s0_hsmm` `b184e3c7…`, `cnn_r1_s1_hsmm` `f6065bae…`, `cnn_r1_s2_hsmm` `28218959…`; decisión `seleccion-suavizado` `493bedec281040ffa4133b725e96d42f` (`tipo = decision`, adopción no/no). Base copiada a `paralelo/mlflow/mlflow.db`.
- **Control 6 cumplido** (todos `True`): `scan_notebook` limpio después de `# 5.`; 5 ensayos sin `registro_prueba.json`; `equipo/` con los mismos 7 archivos; productos de la Etapa 7 con las huellas de `cierre_etapa7.json` (`e4f875f8`); las 9 predicciones de origen intactas; cada corrida de MLflow una sola vez; sin prueba en memoria.

## Productos de la hoja de ruta que aporta este objetivo

| producto (Etapa 8) | aporte del objetivo 1 | estado |
|---|---|---|
| predicciones finales suavizadas, comparadas contra la salida cruda | comparación hecha con contrastes declarados; ningún suavizado adoptado: las salidas de las candidatas son las crudas (huellas `ea453cf0`, `97f82d58`); "finales" queda sujeto a OE3 | cumplido (resultado negativo) |
| análisis de error | estadísticas de capa de las salidas (subsegmentación, capas cortas) como insumo | OE2 |
| figuras de interpretabilidad y calibración | — | OE3, OE4 |

## Implicaciones
- **OE3** (siguiente): calibración y regla de costo mínimo sobre las 12 probabilidades crudas de `cnn_s0` y `bilstm_s0`; la recuperación de Coal y de rocas raras va por la regla de costo mínimo, no por suavizado. Resolver antes cómo elegir la calibración sin ajustar parámetros fuera de los pliegues 1–4 (inconsistencia 2). Si OE3 adopta una calibración por clase, repetir una vez el contraste del suavizado (S3). Designar el modelo de despliegue al cierre de OE3.
- **OE2**: leer el error con la subsegmentación de las redes con contexto y el exceso de capas cortas de la CNN339.
- **Informe**: resultado negativo con mecanismo: el prior de continuidad casi no mueve la métrica (+0.004) aunque cambia mucho la forma de la columna predicha; el aporte del contexto (+0.033) no es continuidad.
- **Equipo**: contraste para un eventual suavizado en su Etapa 7/8 oficial.
- **Repositorio**: incluir este documento y `paralelo/etapa8/suavizado/` en la rama paralela.

## Celdas del notebook (sección 8.1, todas nuevas)
1. Bloque 1: `SM_DIR`, `CTRL_DIR8`, `PCOLS8`, `RUNS8`, `cand8`, `val_seg8`, `val_depth8`, `probs8`, `raw8`, `chk8`, `layer_stats`, `ref8`, `D_REF8`, `dens8`; control 2. Se puede repetir.
2. Bloque 2: `K8`, `D_CAP8`, `layers_table`, `lognormal_pmf`, `hsmm_params`, `PRM8`, `dur8`; control 1. Se puede repetir.
3. Bloque 3: `chain_arrays`, `smooth_segment`, `smooth_hsmm`, `brute_marginals`, `hmm_marginals`; control 3 (~35 s). Se puede repetir.
4. Bloque 4: `LAMBDAS8`, `choose_lambda`, `LAM8`, `trail8`, `smooth8`, `hsmm8`, `dens_hsmm8`; controles 4 y 5 (~2.5 min). Se puede repetir.
5. Bloque 5: `evals_r8`, `evals_h8`, `well8`, `contrast8`, `CONTRASTS8`, `tab8`, `ADOPT8`, `alarm8`, `summ8`, `strata8`, `recall8`. Se puede repetir.
6. 6a: productos (`dump8`, `team8`, `out_sha8`). Se puede repetir.
7. 6b: MLflow (**ejecutada una vez; no re-ejecutar**).
8. 6c: cierre (control 6). Se puede repetir (necesita el notebook guardado).

**Re-ejecución en una sesión nueva** (CPU basta): celdas 1–4 de la 6.1, 1–2 de la 6.2 y 1 de la 7.1; luego 1–5 y 6a de la 8.1 en orden; `%pip install -q mlflow` (celda 6 de la 6.1) solo antes de la 6c; nunca la 6b.

## Errores de Claude registrados
- `norm.cdf` en la cola de la lognormal: NaN en Dolomite y control 1 en `False` (sin fuga); corregido con `norm.sf`.
- El criterio prerregistrado del control 3c (concordancia ≥ 0.999) no anticipaba los empates casi exactos; enmendado antes de ejecutarlo.
- La impresión de `max_|suma-1|` en el bloque 1 mostró 0.0 (era ~4e-8, float32) y la primera tolerancia del control 4 (1e-9) no lo consideraba; corregido antes de ejecutar.
- La rejilla de λ no incluyó valores > 4: el suavizado más débil disponible sobrepasó el objetivo de densidad (P8 falla); la conclusión no depende de ello (bloque 5, lectura 4).

## Bibliografía
- Yu, S.-Z. (2010). Hidden semi-Markov models. *Artificial Intelligence* 174(2), 215–243. DOI 10.1016/j.artint.2009.11.011 (verificado; cuartil no verificado). Representación como cadena expandida y hacia adelante–hacia atrás.
- Guédon, Y. (2003). Estimating hidden semi-Markov chains from discrete sequences. *Journal of Computational and Graphical Statistics* 12(3), 604–639 (existencia verificada; DOI no verificado). Censura a la derecha de la última capa con la función de supervivencia.
- Guédon, Y. (2005). Hidden hybrid Markov/semi-Markov chains. *Computational Statistics & Data Analysis* 49(3), 663–688 (visto citado; no verificado). Base de la cola geométrica.
- Krumbein & Dacey (1969), Bourlard & Wellekens (1990): ver `etapa5-objetivo2-markov-oculto.md`.
- Shumway & Stoffer, §6.2 (Prop. 6.2, ec. 6.52–6.53), §6.8 (Ej. 6.17), §7.7.
