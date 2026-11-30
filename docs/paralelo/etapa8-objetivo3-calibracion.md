# Etapa 8, objetivo 3 — Revisar la calibración de las probabilidades y proponer una medida de confianza por intervalo predicho (trabajo paralelo)

Estado: **CERRADO** (sesión 31, 2026-11-28). **Sin recalibración (T = 1); regla de costo mínimo no adoptada (argmax); modelo de despliegue `cnn_s0` con argmax y medida de confianza por capa predicha.** Las "predicciones finales" de la hoja de ruta son las crudas de `cnn_s0` (huella `ea453cf0`). Trabajo paralelo, no oficial (reglas de la sesión 18). Productos en `paralelo/etapa8/calibracion/`; MLflow `paralelo-etapa8`, `oficial = false`. Nada en `equipo/`; sin `evaluate_test`; sin predicciones sobre la prueba; sin reentrenar ningún modelo.

## Revisión inicial (sesión 31)

- Hoja de ruta, Etapa 8: productos "predicciones finales suavizadas, comparadas contra la salida cruda", "análisis de error", "figuras de interpretabilidad y evaluación de la calibración". OE3 aporta la evaluación de la calibración y cierra las "predicciones finales" (OE1 no adoptó suavizado). La regla de costo mínimo no figura en la hoja de ruta: entra por el protocolo §5 (la principal es el costo esperado de §7.7) y por las dependencias de las sesiones 16, 18, 25, 27, 28 y 30. Orden acordado (sesión 30): OE1 → OE3 → OE2 → OE4; designación del modelo de despliegue al cerrar OE3.
- Notebook: 326 celdas; 8.1 = celdas 316–324 (9 de código, contadores 9–19; faltan 15–16 por re-ejecuciones); 8.3 = solo encabezado (325); no existe 8.2. La celda 317 es la primera versión fallida del bloque 2 de OE1 (`norm.cdf`, control 1 en `False`, ρ de Dolomite NaN) y quedó antes de la 318 corregida.
- Repositorios clonados el 2026-11-28: equipo `juanjo2684/force2020-litofacies` sin cambios (`58c34af`; ramas `main` y `etapa4-completa`; nada oficial de las Etapas 6–8; sin rama paralela; sin `mlflow` en `requirements.txt`; lista de PR no consultable desde la sesión). Curso `EAFIT-IA/si7011-DeepLearning` sin cambios (`6ebcff2`): el plan de S06 dice "Not covered: … calibration"; la única "confianza" del curso es el máximo de la softmax en `predict_raw` (2.6, 3.6), sin validarla; la temperatura aparece solo en aprendizaje contrastivo (S04) y en generación (S06).
- Estadística: §7.7 (P(j|i) 7.104; error total con costos C(j|i) 7.105; regla de Bayes 7.106; posterior 7.107 con forma softmax 7.111; tasas aparentes 7.119 y validación cruzada; Ej. 7.11 con posteriores por *jackknife*, el análogo del curso a una posterior fuera de muestra). El libro dice "multiplicar P(j|i) por C(j|i)" sin escribir la regla de costo mínimo como fórmula. **No cubre calibración, diagramas de confiabilidad, Brier, log-loss como evaluación ni ECE**; tampoco las diapositivas ni los archivos de R (capítulos 1–3, series financieras, GARCH). Búsqueda semántica sobre los documentos del proyecto (confianza moderada).
- Otros documentos: `De_la_Tierra_al_Tensor.pdf` promete "bandas de incertidumbre en los tramos dudosos" (OE3 es lo que la cumple); rúbricas (Aprendizaje Profundo: análisis del desempeño; MLOps: monitoreo y degradación); `equipo/metricas.py` y `penalty_matrix.npy` del repositorio (geometría de la matriz, abajo).

### Geometría de la matriz de FORCE (verificada con `penalty_matrix.npy` del repositorio)
- Simétrica y **sin ninguna violación de la desigualdad triangular** en los 66 pares (A[i,k] + A[k,j] ≥ A[i,j] siempre).
- Consecuencia: entre dos clases la regla de costo mínimo coincide con el argmax (costo de elegir i = p_j·c, de elegir j = p_i·c). Una tercera clase solo gana si tiene masa propia: Sandstone/Shale necesita ≥ 0.18 cuando Sandstone y Shale empatan; Marl ≥ 0.12 cuando empatan Shale y Limestone. Coal frente a Shale (3.25 en ambos sentidos) decide la mayor probabilidad.

### Inconsistencias registradas
1. **"El costo mínimo es la vía para recuperar Coal"** (sesiones 28 y 30; implicaciones de OE1) es falso con esta matriz: la regla no puede promover Coal sobre Shale, y con probabilidades calibradas elegir Coal más a menudo baja el puntaje esperado por construcción (la regla de Bayes es óptima para el costo). La tensión Coal ↔ principal es de la métrica (ya visible con α = 0.5). OE3 no promete recuperar Coal.
2. Protocolo §3/§9 (calibración elegida en el pliegue 0) frente a la regla de Juan José (ningún parámetro ajustado fuera de los pliegues 1–4): resuelta con E2 (no se ajusta ningún parámetro).
3. "La CE de validación sube desde la época 1–3 (posible sobreconfianza)" viene de los modelos con penalización (pararon en 6–8 con la pérdida compuesta). Las candidatas y la red por fila pararon en el mínimo de la CE del pliegue 0 (un voto por pozo): su calibración global en el pliegue 0 está casi optimizada por construcción y toda medida de calibración en el pliegue 0 es optimista para ellas.
4. Celda 317 del notebook (ver arriba): la lista "1–5 y 6a de la 8.1" de OE1, contada por celdas físicas, incluye la versión fallida. Para OE3 no importa (solo se usa la 316). Se propone borrarla en la próxima entrega completa del notebook.
5. La precisión de re-ejecución de la sesión 30 es correcta frente al código (la celda 272 usa `C` de la 247 y `ref_arr` de la 248).
6. "Corregir por el prior volvería α = 0.5 casi a α = 0" (`etapa7-objetivo3-hiperparametros.md`) no se ha probado: aquí se mide (descriptivo).
7. La condición S3 de OE1 (repetir el contraste del suavizado si se adopta una calibración por clase) no se dispara: no hay calibración por clase. Si se adopta la regla de costo mínimo, su densidad de contactos se reporta (descriptivo) sin reabrir OE1.
8. Confianza de la etiqueta: 10% de filas con confianza vacía, significado no verificado (pendiente desde la sesión 20): estrato descriptivo, vacía aparte.

## Decisiones (aprobadas por Juan José el 2026-11-28)

| # | decisión | valor | criterio |
|---|---|---|---|
| E1 | salidas | deciden `cnn_s0` y `bilstm_s0`; semillas 0–2 de cada arquitectura para la cifra del informe (media por pozo); red por fila `cnn_r1_s0–2` como control (nunca candidata); modelos con α = 0.5 (`cnn_a05_s0–2`, `bilstm_a05_s0–2`) corregidos por prior, solo descriptivos; modelos con penalización fuera (probabilidades inclinadas, no corregibles sin ajustar); marginales del HSMM fuera (no adoptado) | sesiones 27–30 |
| E2 | recalibración | **ninguna**: temperatura T = 1 para todas las salidas (el argmax no depende de T); α = 0.5 corregido por Saerens (p/v renormalizado, v de los pliegues 1–4, sin parámetros) | regla de los pliegues 1–4; rejilla en el pliegue 0 rechazada (elegir T de una rejilla es estimarlo con la etiqueta del pliegue 0; no existe criterio sin etiqueta); calibración por clase, isotónica o Dirichlet rechazadas (20 pozos; clases raras en 1–2 pozos; equivale a reajustar el prior con el pliegue 0) |
| E3 | reentrenamiento | **no** (predicciones fuera de muestra en los pliegues 1–4 quedan como trabajo futuro) | calibraría redes de 57 pozos para aplicarlo a una de 76; argmax invariante; geometría de la matriz; calendario |
| E4 | diagnóstico de temperatura (DT) | T ajustada dejando un pozo fuera dentro del pliegue 0, **solo descriptivo, no adoptable**; aprobado explícitamente aunque ajusta T con pozos del pliegue 0 | responde si la mala calibración es común entre pozos o propia de cada pozo |
| E5 | regla de costo mínimo | ŷ = argmin_j Σ_i p_i·A[i, j], A de FORCE tal cual (`c312481a`), sin parámetros; empate → menor índice; sobre las probabilidades de E1/E2 | protocolo §5; §7.7 |
| E6 | adopción | por arquitectura, solo si el contraste costo mínimo − argmax de la candidata es real y positivo; si no, argmax | precedentes de la penalización, α y suavizado |
| E7 | medida de confianza por intervalo | intervalo = capa predicha; **pureza esperada** q = media de p(ŷ) en la capa; alternativa y costo esperado; niveles fijados ahora: alta q ≥ 0.80, media 0.60 ≤ q < 0.80, baja q < 0.60 | interpretable para el geólogo y validable contra la pureza realizada |
| E8 | modelo de despliegue | **CNN por defecto** (`cnn_s0` con la regla adoptada y la medida de confianza); la BiLSTM solo si el contraste 5 sale real a su favor | estimación puntual mayor en todas las comparaciones previas; 4–5× más barata; equivalencia recortes = sub-tramo exacta (0.0); r = W_ref explícito |
| E9 | prueba | el modelo designado solo llega a la prueba si el equipo lo incluye en su lista cerrada | regla de la sesión 18 |

## Prerregistro (escrito antes de ejecutar código)

### Datos y frontera
- Arranque: celdas 1–4 de la 6.1 (238–241), 1–2 de la 6.2 (247–248), 1 de la 7.1 (272) y 1 de la 8.1 (316); la 6 de la 6.1 (243, `%pip install mlflow`) solo antes de MLflow. CPU basta. No hacen falta 318–321 (suavizador). Nunca la 317 ni celdas de MLflow ya ejecutadas.
- Entradas: predicciones guardadas del pliegue 0 de las 9 corridas de OE1 (`RUNS8`, huellas en `config.json` y `config_control.json`) y de las 6 corridas con α = 0.5 (`paralelo/etapa7/hiperparametros/`, huellas en `config_hiperparametros.json`, clave `corridas`); v (α = 0.5) de `config_hiperparametros.json` (`v_cls`), verificado contra la fórmula con π̃ de `desbalance.json`; matriz de `metricas.PENALTY`.
- Ninguna carga nueva con etiqueta; ninguna celda lee el curado, el consolidado ni el sellado. `pool` y `y_all` traen la etiqueta del pliegue 0: las decisiones (regla), las capas, q, los niveles y la alternativa se calculan sin etiqueta (control 5). La etiqueta del pliegue 0 solo entra en las métricas de calibración, en `evaluate`, en la validación de la confianza, en DT y en los contrastes declarados.
- Nada de lo observado mueve las candidatas, W_ref, α, las arquitecturas, la matriz, los umbrales de confianza ni las predicciones guardadas.

### Ponderación y remuestreo
- Cada pozo pesa igual: fila con peso 1/(20·n_w), como la principal. IC por bootstrap de pozos (`resample_index`, B = 2000, semilla 0, percentiles 95%).

### Evaluación de la calibración (sin decisión)
- **NLL** por pozo: media de −ln max(p_y, 1e-12); métrica = media de pozos (= `val_loss` de la mejor época en las corridas con α = 0).
- **Brier** multiclase por fila Σ_c (p_c − 1[y = c])², media por pozo y entre pozos.
- **Confiabilidad de la clase elegida**: confianza = p(ŷ) (ŷ = argmax); 15 bins de igual masa ponderada por cuantiles de la confianza; ECE = Σ_b W_b·|acierto_b − confianza_b| con medias ponderadas; también confianza media − exactitud (signo = dirección).
- **Por clase** (uno contra el resto) para las 9 clases evaluables del pliegue 0: p_c frente a 1[y = c], 15 bins de igual masa; ECE por clase y media.
- **En unidades de la métrica**: costo esperado de la decisión ĉ_t = Σ_i p_t(i)·A[i, ŷ_t]; **puntaje autoestimado** por pozo S̃_w = −media(ĉ) (sin etiqueta) frente al real S_w; brecha S̃ − S con IC.
- **Estratos** (descriptivos): `interior` / `borde` / `sin_ventana`; confianza de la etiqueta 1 / 2 / 3 / vacía; ECE por pozo (dispersión).
- Salidas: las 9 de OE1 y las 6 de α = 0.5 corregidas (y sin corregir, solo NLL y confiabilidad).

### Diagnóstico de temperatura DT (descriptivo, no adoptable)
- Para `cnn_s0`, `bilstm_s0` y `cnn_r1_s0`: para cada pozo w del pliegue 0, T_w = argmin de la NLL media por pozo de los otros 19 pozos con p_T = softmax(ln p / T), T ∈ [0.25, 4] (búsqueda acotada sobre ln T); se aplica a w. Se reportan la distribución de T_w, la NLL y la ECE fuera del pozo con T = 1 y con T_w, y (descriptivo) la principal con la regla de costo mínimo bajo T_w. Nada de DT entra al flujo ni motiva ningún cambio en este objetivo.

### Regla de costo mínimo (E5)
- Primero sin etiqueta, por salida: fracción de filas que cambian frente al argmax, clases de origen y destino, densidad de contactos/km y fracción de capas < 8 filas (misma `layer_stats` de OE1), ganancia autoestimada (Σ costo esperado argmax − costo mínimo, por pozo).
- Después, `evaluate` y contrastes.

### Contrastes declarados (pliegue 0, diferencia pareada por pozo; lectura conjunta con Bonferroni al 99%, k = 5)
1. CM(`cnn_s0`) − `cnn_s0` (decide la CNN, E6).
2. CM(`bilstm_s0`) − `bilstm_s0` (decide la BiLSTM, E6).
3. CM(CNN1) − CNN1, medias de semillas.
4. CM(CNN1) − CNN339, medias de semillas (CNN339 con la salida adoptada en 1).
5. Flujo final de la CNN − flujo final de la BiLSTM, medias de semillas, cada una con la regla adoptada (designación, E8).

Real si el IC 95% excluye 0; robusto si además lo excluye el IC de Bonferroni. Lectura conjunta: 1–2 no reales → argmax (la matriz casi no premia cubrirse); 3 real y 1 no → la regla ayuda a una red sin contexto (probabilidades más repartidas) pero no a la que tiene contexto; 4 real y negativo → ni el suavizado (OE1) ni una regla de decisión sustituyen al contexto (+0.033). Descriptivos (sin contraste): CM en las semillas 1–2 y en α = 0.5 corregido; principal y F1 macro de α = 0.5 corregido frente a α = 0.

### Medida de confianza por intervalo (E7)
- Intervalo = racha máxima de la misma clase decidida dentro de un sub-tramo (las "capas" de `layer_stats`). Para la salida final de `cnn_s0` y `bilstm_s0` (y `cnn_r1_s0`, descriptivo).
- Por capa: tope, base, espesor (filas × 0.152 m), clase ŷ, q = media de p_t(ŷ), nivel (E7), alternativa = clase j ≠ ŷ con mayor media de p_t(j) y su valor, costo esperado medio ĉ. Todo sin etiqueta.
- Validación: pureza realizada r = fracción de filas con etiqueta = ŷ; costo realizado medio. (1) Confiabilidad por capas: peso de la capa = n_I/(20·n_w), 10 bins de igual masa por q, |r − q| ponderado; (2) discriminación: Spearman q–r entre capas (todas y solo capas ≥ 8 filas), IC por bootstrap de pozos; (3) riesgo–cobertura: capas ordenadas por q ascendente, fracción del costo de error (filas con peso 1/(20·n_w)) contenida en las capas de menor q que cubren el 10, 20 y 30% del espesor ponderado; fracción de espesor y de costo por nivel; (4) costo esperado frente a realizado por bin.
- Reporte para el geólogo: tabla por pozo (tope, base, espesor, litología, confianza %, nivel, alternativa) y columna predicha con pista de confianza para 1–2 pozos del pliegue 0 **sin la etiqueta** (el protocolo pide evitar la inspección con etiqueta del pliegue 0); con etiqueta solo figuras agregadas.

### Reglas de lectura y alarmas
- Principal > −0.35 en cualquier salida, o costo mínimo − argmax > +0.05 en una candidata → se detiene y se busca fuga o error primero.
- Un control fallido detiene el objetivo; cualquier cambio después de ver el pliegue 0 se marca "posterior al prerregistro".
- Halite, Anhydrite y `SGR` no juzgables en el pliegue 0. Las métricas de calibración del pliegue 0 son optimistas (la parada eligió la época con la menor CE del pliegue 0). Las diferencias costo mínimo − argmax comparten la misma red: el optimismo de la parada se cancela en buena parte.
- **Reúso del pliegue 0, en decisiones tomadas con su etiqueta**: ya tomadas por candidata: parada (1; la única con efecto distinto del valor por defecto), penalización (1, no), α (1, 0); suavizado (λ sin etiqueta; adopción "no" por construcción). OE3 agrega: adopción del costo mínimo (1 por arquitectura) y designación (1). Parámetros ajustados con el pliegue 0: 0. DT no decide nada.

### Controles de aceptación
1. **Entradas**: huellas de las 15 predicciones = registro; claves = pliegue 0; probabilidades suman 1 (< 1e-5); argmax = `y_pred`; `evaluate` = JSON guardado.
2. **NLL**: la NLL por pozo de cada corrida = la pérdida de validación registrada de su mejor época (`val_loss` en `config.json`/`config_control.json`; `val_ce` de la historia para α = 0.5), tolerancia 1e-4.
3. **Regla de costo mínimo**: ejemplo de 5 filas resuelto a mano; con la matriz 0-1 (1 − I) da exactamente el argmax; con probabilidades degeneradas da el argmax; se reproducen los umbrales 0.18 (SsSh) y 0.12 (Marl).
4. **Corrección por prior**: con v = 1 es la identidad; las corregidas suman 1; v (α = 0.5) del registro = fórmula con π̃ de `desbalance.json` (tolerancia relativa 1e-3).
5. **Frontera**: con la etiqueta del pliegue 0 permutada o constante, las decisiones de costo mínimo, las capas, q, niveles y alternativas son idénticos.
6. **Capas**: cada fila del pliegue 0 en exactamente una capa; ninguna cruza sub-tramo; con argmax, número de capas = `layer_stats` (5,240 en `cnn_s0`; 3,904 en `bilstm_s0`); suma de espesores = 35.66 km.
7. **Métricas**: con probabilidades sintéticas calibradas por construcción la ECE queda en el ruido (≤ 0.01 con 200,000 filas); DT recupera una temperatura conocida en datos sintéticos (error < 5%).
8. **Cierre**: `scan_notebook` limpio después de `# 5.`; 5 ensayos sin `registro_prueba.json`; `equipo/` con los mismos 7 archivos; huellas de la Etapa 7 (`cierre_etapa7.json`) y de OE1 (`config_suavizado.json`) intactas; cada corrida de MLflow una sola vez; sin prueba en memoria.

### Predicciones (antes de correr; confianza baja)

| # | magnitud | predicción |
|---|---|---|
| P1 | confianza media − exactitud (candidatas) | +0.02 a +0.08 (sobreconfianza) |
| P2 | ECE de la clase elegida | 0.02–0.08; mayor en `borde` y `sin_ventana` que en `interior` |
| P3 | puntaje autoestimado frente al real | más optimista por 0.03–0.12 |
| P4 | DT | mediana de T_w en [1.0, 1.4]; mejora de NLL fuera del pozo < 0.03; T_w muy dispersa entre pozos |
| P5 | filas que cambia el costo mínimo (candidatas) | 0.5–4%, sobre todo hacia Sandstone/Shale y Marl |
| P6 | contrastes 1 y 2 | entre −0.005 y +0.015, no reales → argmax |
| P7 | contraste 3 | entre 0 y +0.02, no real |
| P8 | contraste 4 | ≈ −0.03, real o al borde |
| P9 | contraste 5 | ≈ +0.035, no real → CNN |
| P10 | exhaustividad de Coal con costo mínimo | cambia ≤ 0.02 |
| P11 | α = 0.5 corregido | principal a ±0.02 del de α = 0 (misma semilla); Coal en la CNN 0.76 → 0.10–0.40 |
| P12 | capas de nivel bajo | 15–35% del espesor y 40–65% del costo de error |
| P13 | Spearman q–r por capa | 0.3–0.6 |

### Productos y MLflow
- `paralelo/etapa8/calibracion/`: `config_calibracion.json`, `calibracion.json` (NLL, Brier, ECE, por clase, estrato, confianza de la etiqueta, por pozo; bins), `costo_minimo.json` (cambios sin etiqueta, contrastes, adopción), `diagnostico_temperatura.json`, `intervalos_pliegue0_<corrida>.parquet`, `validacion_confianza.json`, `designacion_despliegue.json`, `pred_pliegue0_<corrida>_cm.parquet` solo si la regla se adopta para esa corrida, y figuras `etapa8_3_confiabilidad.png`, `etapa8_3_confianza_capas.png`, `etapa8_3_columna_<pozo>.png` (skill de visualización cargada antes).
- MLflow `paralelo-etapa8`: madre `calibracion-costo-minimo` (`tipo = analisis`) con una hija por salida evaluada y decisión `designacion-despliegue` (`tipo = decision`); tags `oficial = false`, `objetivo = 3`, huellas de origen. Base copiada a `paralelo/mlflow/mlflow.db`.

## Plan de bloques
1. Carga, huellas y corrección por prior de α = 0.5 (controles 1, 2 y 4).
2. Regla de costo mínimo sin etiqueta (controles 3 y 5).
3. Evaluación de la calibración (control 7, primera parte).
4. Diagnóstico de temperatura DT (control 7, segunda parte).
5. Contrastes declarados, adopción y designación.
6. Capas y medida de confianza; validación (control 6).
7. Figuras.
8. Productos, MLflow y cierre (control 8).

## Precisiones posteriores al prerregistro (antes de ver el resultado que afectan)
- Control 3: los umbrales exactos son 0.1795 (SsSh) y 0.1111 (Marl); 0.18 y 0.12 venían de una rejilla de paso 0.02. El control usó los exactos.
- DT (P4): la dispersión entre pozos se mide con la T óptima propia de cada pozo (descriptiva), porque la T de dejar un pozo fuera comparte 18 de 19 pozos entre ajustes y casi no puede variar.
- ECE con IC por bootstrap solo para las tres salidas de semilla 0 (tiempo de cómputo); el resto, valor puntual.
- La comparación α = 0.5 corregido − α = 0 se reporta sin IC ni veredicto (no es un contraste declarado).
- Figura de columna: ventana de 200 m elegida sin etiqueta (más litologías predichas distintas; empate → menos capas; solo ventanas completas).

## Resultados

Todos los bloques con teoría previa (intuición, ejemplo de 5 datos, esquema) y probados antes con datos sintéticos (bloque 8 con MLflow 3.18 y sqlite). Bloques 1–7 ejecutados en la mañana y re-ejecutados en la tarde con salidas idénticas.

### Bloque 1 — carga, huellas, corrección por prior
- **Controles 1, 2 y 4 cumplidos**: 15 predicciones con huella, claves, suma 1 (< 5e-7), argmax = `y_pred` y `evaluate` = JSON; NLL por pozo = pérdida registrada de la mejor época al quinto decimal (0.698–0.778 con α = 0; 0.730–0.867 con α = 0.5 sin corregir); v (α = 0.5) = fórmula con π̃.
- Saerens acerca α = 0.5 a α = 0 (concordancia de argmax con α = 0 de 0.77–0.87 → 0.85–0.91) sin igualarlos; en la CNN sobrecorrige (SsSh 0.046 frente a 0.127; Shale 0.751 frente a 0.698). Inconsistencia 6: solo se cumple en parte.

### Bloque 2 — costo mínimo sin etiqueta
- **Controles 3 y 5 cumplidos.** Cambia 2.0–3.2% de las filas, casi todo hacia rocas intermedias (`cnn_s0`: Sh→SsSh 1.37%, Ss→SsSh 0.55%, Ls→Marl 0.32%). Ganancia autoestimada +0.002 a +0.004 por pozo. Contactos/km suben (CNN 145.6 → 161.8; BiLSTM 108.2 → 122.2), aún bajo D_ref = 184.1. **P5 cumple.**

### Bloque 3 — calibración (sin decisión)
- Control 7a: ECE 0.0045 (calibradas) frente a 0.208 (sobreconfiadas).

| salida | NLL | Brier | conf. media | exactitud | brecha [IC] | ECE [IC] | autoest. − real [IC] |
|---|---|---|---|---|---|---|---|
| `cnn_s0` | 0.707 | 0.348 | 0.767 | 0.753 | +0.014 [−0.008, 0.039] | 0.025 [0.018, 0.049] | +0.044 [−0.015, 0.109] |
| `bilstm_s0` | 0.763 | 0.378 | 0.790 | 0.736 | +0.054 [0.017, 0.095] | 0.054 [0.027, 0.096] | +0.148 [0.044, 0.262] |
| `cnn_r1_s0` | 0.770 | 0.370 | 0.773 | 0.739 | +0.034 [0.007, 0.060] | 0.034 [0.018, 0.061] | +0.094 [0.024, 0.161] |

- ECE por pozo (P10 / P50 / P90): CNN 0.041 / 0.067 / 0.129; BiLSTM 0.039 / 0.073 / 0.169. ECE por clase mayor en Shale (0.04–0.07) y SsSh (0.03–0.05).
- Estratos (`cnn_s0`, brecha): interior +0.007; borde +0.083; sin ventana +0.209; **etiqueta con confianza 1 +0.001, 2 +0.146, 3 +0.373**, vacía +0.119. BiLSTM: interior +0.045, borde +0.130, confianza 3 +0.472.
- α = 0.5 sin corregir: subconfiado (brecha −0.004 a −0.072); corregido: sobreconfiado (−0.000 a +0.040).
- **P1 falla en la CNN** (+0.014, mejor calibrada de lo previsto); **P2 cumple**; **P3 falla en la BiLSTM** (+0.148).

### Bloque 4 — diagnóstico de temperatura (descriptivo)
- Control 7b: T recuperada 1.506 frente a 1.5.
- T dejando un pozo fuera: CNN 1.06–1.10 (mediana 1.09); BiLSTM y red por fila 1.09–1.14 (1.13). Mejora de NLL fuera del pozo +0.001 / +0.005 / +0.005, ninguna real; ECE BiLSTM 0.054 → 0.028, red por fila 0.034 → 0.015, CNN igual; principal con costo mínimo bajo T −0.001 (no real); argmax intacto.
- T propia por pozo: 0.73–1.76 (P10–P90 ≈ 0.83–1.43): pozos sobreconfiados (25/11-24, 25/4-5, 15/9-23) y subconfiados (35/3-7 S, 25/2-14, 25/6-2). **P4 cumple.**

### Bloque 5 — contrastes declarados, adopción y designación
- Reproducción del puntaje por pozo: `True`. Alarma: no.

| contraste | diferencia | IC 95% | real | gana/pierde | Bonferroni 99% | robusto |
|---|---|---|---|---|---|---|
| 1 CM(cnn_s0) − cnn_s0 | +0.0000 | [−0.0125, 0.0119] | no | 9 / 11 | [−0.0162, 0.0157] | no |
| 2 CM(bilstm_s0) − bilstm_s0 | −0.0022 | [−0.0104, 0.0065] | no | 10 / 10 | [−0.0129, 0.0100] | no |
| 3 CM(CNN1) − CNN1 (medias) | −0.0001 | [−0.0098, 0.0117] | no | 7 / 13 | [−0.0124, 0.0158] | no |
| 4 CM(CNN1) − CNN339 (medias) | −0.0332 | [−0.0691, −0.0054] | sí | 9 / 11 | [−0.0809, 0.0025] | no |
| 5 CNN final − BiLSTM final (medias) | +0.0345 | [−0.0082, 0.0874] | no | 11 / 9 | [−0.0174, 0.1023] | no |

- **Adopción del costo mínimo: no (CNN), no (BiLSTM) → argmax. Modelo de despliegue: `cnn_s0`.**
- Descriptivo: con costo mínimo, SsSh y Marl suben, Shale baja; **Coal baja ~0.04** en las tres semillas de la CNN (`cnn_s0` 0.063 → 0.024); F1 macro ±0.015.
- α = 0.5 corregido − α = 0 (medias, argmax; sin IC, no declarado): CNN +0.025 (14/20 pozos), con Coal 0.49–0.53; BiLSTM +0.012 (10/10).
- **P6, P8, P9 cumplen; P7 falla por 0.0001; P10 falla (Coal −0.04); P11 falla (CNN +0.025; Coal 0.51).**

### Bloque 6 — capas y medida de confianza
- **Controles 5 y 6 cumplidos** en las tres salidas (5,240 / 3,904 / 9,139 capas; 35.66 km; Σ costo por capa = −principal).

| salida | ECE capas | Spearman q–r [IC] | ≥ 8 filas | costo en el 10 / 20 / 30% menos confiable [IC 20%] |
|---|---|---|---|---|
| `cnn_s0` | 0.038 | 0.297 [0.225, 0.347] | 0.288 | 24 / **43** / 58% [36, 50] |
| `bilstm_s0` | 0.056 | 0.312 [0.247, 0.372] | 0.250 | 22 / 38 / 51% [32, 45] |
| `cnn_r1_s0` | 0.040 | 0.297 [0.258, 0.333] | 0.304 | 24 / 43 / 58% [36, 49] |

- Niveles (`cnn_s0`): alta 315 capas (58.9 m de media), 53% del espesor, 28% del costo, q 0.91 / pureza 0.88; media 713 capas, 23% / 21%, 0.71 / 0.76; baja 4,212 capas (1.9 m), 24% / 51%, 0.50 / 0.47. En los bins más altos el costo real (0.18–0.40) duplica o triplica el esperado (0.05–0.14).
- Vista para el geólogo (15/9-13, sin etiqueta): p. ej. "516.7–847.0 m, 330 m, Shale, 96% (alta)"; "907.1–908.1 m, 1.1 m, Shale, 39% (baja), alternativa Sandstone 32%".
- **P12 cumple en la CNN (24% / 51%) y la red por fila; falla en el costo de la BiLSTM (33%). P13 falla por 0.003 en la CNN y la red por fila; cumple en la BiLSTM.**

### Bloque 7 — figuras (skill de visualización cargada; paleta validada)
- `etapa8_3_confiabilidad.png` (`90f0f412`), `etapa8_3_confianza_capas.png` (`bb4f7492`), `etapa8_3_columna_25-4-5.png` (`c7e14b97`; ventana 25/4-5, sin etiqueta).

### Bloque 8 — productos, MLflow y cierre
- `paralelo/etapa8/calibracion/`: `calibracion.json` `3dcd19ae`, `costo_minimo.json` `35d08229`, `diagnostico_temperatura.json` `67c63465`, `validacion_confianza.json` `dd6688e7`, `designacion_despliegue.json` `16ae1ddf`, `config_calibracion.json` `3e37aede`, `intervalos_pliegue0_cnn_s0.parquet` `7b86c9a1`, `intervalos_pliegue0_bilstm_s0.parquet` `08d182e2`, `intervalos_pliegue0_cnn_r1_s0.parquet` `7ba0db3f`, `mlflow_run_ids.json` `1f77a636`. Sin `pred_*_cm.parquet` (regla no adoptada).
- MLflow `paralelo-etapa8`: madre `calibracion-costo-minimo` (15 hijas `<salida>_cal`) y decisión `designacion-despliegue` (ids en `mlflow_run_ids.json`); base copiada a `paralelo/mlflow/mlflow.db`. **No re-ejecutar la celda 8b.**
- **Control 8 cumplido** (todos `True`): `scan_notebook` limpio; 5 ensayos sin `registro_prueba.json`; `equipo/` con 7 archivos; Etapa 7 (`e4f875f8`) y OE1 (`b2e64eed`) intactos; 15 entradas intactas; cada corrida de MLflow una vez; sin prueba en memoria.

### Lectura
1. **No se recalibra y no hace falta.** La CNN está casi calibrada en conjunto (brecha +0.014); una temperatura global (~1.1) no mejora nada que importe, porque la mala calibración es propia de cada pozo y va en los dos sentidos (T propia 0.73–1.76). En pozos ciegos la confianza debe leerse por pozo y por capa, no corregirse con un factor.
2. **La sobreconfianza aparente se concentra donde el intérprete dudó** (etiqueta con confianza 2–3) y en el borde. Con confianza de etiqueta 1 (78% de las filas) la CNN está calibrada. Parte del "error" medido es ruido de la etiqueta.
3. **La regla de costo mínimo no aporta** (+0.000 y −0.002) y empuja el carbón hacia rocas intermedias: la matriz de FORCE, al cumplir la desigualdad triangular, casi no premia cubrirse. Ni el suavizado (OE1) ni una regla de decisión sustituyen al contexto (contraste 4 −0.033).
4. **La medida de confianza por capa sirve para priorizar la revisión**: revisar el 20% del espesor menos confiable encuentra el 43% del costo de error (2.2× el azar); por niveles está razonablemente calibrada (ECE 0.038). Su discriminación es modesta (Spearman ~0.3) y "alta" no es "libre de error" (28% del costo; los errores con mucha confianza son caros).
5. **La CNN queda como modelo de despliegue** por el criterio prerregistrado (contraste 5 no real); además está mejor calibrada que la BiLSTM (sobreconfiada, +0.148 en costo).
6. **Hipótesis para el informe y el equipo (no adoptada, descriptiva, pliegue 0 ya visto):** entrenar con pesos de clase (α = 0.5) y corregir por el prior en la decisión dio en la CNN +0.025 en la principal (14/20 pozos) y Coal ~0.5. Requiere prerregistro propio y validación fuera del pliegue 0.
7. **Reúso del pliegue 0**: OE3 agregó 3 decisiones con su etiqueta (adopción ×2 = "no", designación = valor por defecto), 0 parámetros ajustados, 5 contrastes declarados y el diagnóstico DT descriptivo.

## Productos de la hoja de ruta que aporta este objetivo

| producto (Etapa 8) | aporte del objetivo 3 | estado |
|---|---|---|
| predicciones finales (comparadas contra la salida cruda) | finales = crudas de `cnn_s0` (`ea453cf0`): ni suavizado (OE1) ni costo mínimo (OE3) adoptados; modelo de despliegue designado | cumplido |
| evaluación de la calibración (figuras) | `calibracion.json`, `diagnostico_temperatura.json`, `etapa8_3_confiabilidad.png` | cumplido |
| medida de confianza por intervalo | `intervalos_pliegue0_*.parquet`, `validacion_confianza.json`, `etapa8_3_confianza_capas.png`, `etapa8_3_columna_25-4-5.png` | cumplido |
| análisis de error | insumos: estratos por confianza de etiqueta y borde; niveles de confianza por capa | OE2 |

## Implicaciones
- **OE2** (siguiente): analizar el error de `cnn_s0` con argmax por clase, pozo, posición y nivel de confianza; separar el error atribuible a etiquetas de confianza 2–3; subsegmentación (OE1).
- **Etapa 9**: el puntaje autoestimado (sin etiqueta) y la proporción de espesor en nivel bajo son señales de monitoreo para pozos nuevos; la confianza por capa es parte de la salida empaquetada.
- **Informe**: tres resultados negativos con mecanismo (sin recalibración útil; costo mínimo sin ganancia por la geometría de la matriz; sobreconfianza ligada a la duda del intérprete) y un producto útil (confianza por capa con riesgo–cobertura).
- **Equipo**: si la Etapa 7 oficial usa pesos de clase, probar la corrección por prior en la decisión (hipótesis del punto 6 de la lectura).
- **Repositorio**: incluir este documento y `paralelo/etapa8/calibracion/` en la rama paralela.

## Celdas del notebook (sección 8.3, todas nuevas)
1. Bloque 1: carga, huellas, Saerens (`CAL_DIR`, `RUNS_CAL`, `probs_cal`, `prior_correct`, …). Se puede repetir.
2. Bloque 2: `min_cost`, `decision_cost`, `cm_summary`, `dec_cal`, `cm_tab_cal`; controles 3 y 5. Se puede repetir.
3. Bloque 3: `cal_metrics`, `ece_bins`, `cal_res_cal`, `gap_cal`, `ece_ci_cal`, estratos. Se puede repetir (~2 min).
4. Bloque 4: `temper`, `lowo_temperature`, `dt_res_cal`, `dt_wells_cal`. Se puede repetir.
5. Bloque 5: `well_cal`, `CONTRASTS_CAL`, `ADOPT_CAL`, `DEPLOY_CAL`, `evals_am_cal`, `evals_cm_cal`. Se puede repetir (~3 min).
6. Bloque 6: `predicted_layers`, `INTERVALS_CAL`, `truth_cal`, `conf_val_cal`. Se puede repetir.
7. Bloque 7: figuras. Se puede repetir.
8. 8a productos (se puede repetir); 8b MLflow (**ejecutada una vez; no re-ejecutar**); 8c cierre (se puede repetir; necesita el notebook guardado).

**Re-ejecución en una sesión nueva** (CPU): 238–241, 247, 248, 272, 316; 243 solo antes de MLflow; bloques 1–7 en orden; nunca la 8b ni la 317.

## Errores de Claude registrados
- El bloque 2 se mostró primero con `exp_cost`, nombre que ya existía en el notebook; se corrigió (`decision_cost`) antes de ejecutar.
- `diagonal` (bloque 7) existía en el notebook; renombrada `diag_line` antes de ejecutar. Primera versión de la figura de columna con la línea escalonada desalineada y ventana que podía caer al final del pozo; corregidas con datos sintéticos antes de entregar.
- P4 se redactó con "T_w muy dispersa", que la T de dejar un pozo fuera no puede mostrar; precisado antes de ejecutar (T propia por pozo).
- Los umbrales 0.18 / 0.12 del prerregistro venían de una rejilla gruesa (exactos 0.1795 / 0.1111).

## Bibliografía
- Silva Filho, T., Song, H., Perello-Nieto, M., Santos-Rodriguez, R., Kull, M. & Flach, P. (2023). Classifier calibration: a survey on how to assess and improve predicted class probabilities. *Machine Learning* 112(9), 3211–3260. DOI 10.1007/s10994-023-06336-7 (verificado).
- Gneiting, T. & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA* 102(477), 359–378. DOI 10.1198/016214506000001437 (verificado).
- Saerens, M., Latinne, P. & Decaestecker, C. (2002). *Neural Computation* 14(1), 21–41. DOI 10.1162/089976602753284446 (verificado en la sesión 25).
- Hossain, T. M. et al. (2022). Uncertainty quantification in classifying complex geological facies using Bayesian deep learning. *IEEE Access* 10, 113767–113777. DOI 10.1109/ACCESS.2022.3218331 (verificado; cuartil no verificado).
- Artículo de *Mathematical Geosciences* sobre rasgos geológicos e incertidumbre en clasificación de facies, DOI 10.1007/s11004-019-09838-0 (enlace verificado; autores, Halotel et al. 2020, de memoria).
- Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. (2017). On calibration of modern neural networks. ICML (congreso, fuera de Q2; fuente canónica de la sobreconfianza de las redes y de la temperatura; no verificado en esta sesión).
- Elkan, C. (2001). The foundations of cost-sensitive learning. IJCAI (congreso; regla de costo mínimo; no verificado en esta sesión).
- Shumway & Stoffer, §7.7 (ecs. 7.104–7.107, 7.111, 7.119; Ej. 7.11).
