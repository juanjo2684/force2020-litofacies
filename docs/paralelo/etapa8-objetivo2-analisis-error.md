# Etapa 8, objetivo 2 — Analizar el error por clase de roca, por pozo y por posición dentro del pozo (trabajo paralelo)

Estado: **CERRADO** (sesión 32, 2026-11-28). Prerregistro escrito y aprobado por Juan José antes de ejecutar código. Trabajo paralelo, no oficial (reglas de la sesión 18). Productos en `paralelo/etapa8/analisis_error/`; MLflow `paralelo-etapa8` / `analisis-error` `707e5d0ad649433cb4053ba4d13d429e`, `oficial = false`. Nada en `equipo/`; sin `evaluate_test`; sin predicciones sobre la prueba; sin reentrenar ni generar predicciones nuevas. **Este objetivo no tomó ninguna decisión que cambie predicciones.** Controles 1–7 en `True`.

**Resumen:**

| elemento | resultado |
|---|---|
| dónde está el error (`cnn_s0`) | continuo Ss–SsSh–Sh **66%** (logística 67%); **SsSh↔Sh = 40%** (SsSh→Sh 21%, Sh→SsSh 19%); Ls 16% como roca real; Coal 1.4% |
| qué gana la CNN sobre la logística | Ss→Sh +0.133, SsSh→Sh +0.108, Ls→Ss +0.053; paga Sh→SsSh −0.110 (falsas alarmas de arena arcillosa en lutita) |
| tipología (`cnn_s0`) | capa delgada perdida 19%, contacto corrido 18%, capa espuria 8%, **confusión sostenida 56%** |
| mecanismo | **78% de la ventaja sobre la logística está en la confusión sostenida**; capas delgadas y contactos (~0.12 + ~0.11) casi iguales en todos los modelos. **El contexto quita capas espurias** (red por fila 0.109 → 0.046) y paga algo en confusión sostenida (+0.030) |
| contactos (τ = 0.6 m) | recall 0.37 (azar 0.13), precisión 0.53 (azar 0.21); 2/3 de los contactos reales sin pareja |
| confianza por capa | errores con confianza alta: 28% del costo, capas delgadas y contactos **siempre hacia lutita** |
| etiqueta | confianza 2–3: 9.9% de las filas, 18.4% de la pérdida, mayormente composición; **techo atribuible a la etiqueta 0.018 [−0.006, 0.033]** (~3% de la principal) |
| curvas | **sin `PEF` la CNN es 0.18 peor que el constante** (27.6% de las filas); con curva núcleo ausente en el borde o no corrida es peor que la logística |
| por pozo | A1–A3 no reales; 3 de los 4 peores pozos por composición; `30/3-3` (revestimiento) es el caso de fallo del modelo; la CNN nunca pierde contra el constante, sí contra la logística en 6 pozos |
| geología | Shetland, Viking y Cromer Knoll cargan la pérdida; Hordaland/Nordland baratas; Dunlin = resolución; **SsSh–Sh físicamente traslapadas (AUC 0.81); Ss–Sh (0.95) y Coal–Sh (0.94) separables** |
| predicciones | cumplen P1, P2, P3, P6, P7, P10, P12, P13; fallan P4, P5, P8 (por poco), P9 (signo contrario); P11 no evaluable |
| productos | 16 archivos en `paralelo/etapa8/analisis_error/` (`config_analisis_error.json` `0dfcb4a1`); 3 figuras; MLflow `707e5d0a…` |

## Revisión inicial (sesión 32)

- Hoja de ruta, Etapa 8: producto "análisis de error documentado, señalando las confusiones sistemáticas y su lectura geológica". Orden acordado OE1 → OE3 → OE2 → OE4. Para cerrar la etapa después de OE2 y OE4 faltan: figuras de interpretabilidad (OE4; la CNN no tiene atención → saliencia por gradiente u oclusión, que exige correr la red con sus `.pt`, sin reentrenar), celda y JSON de cierre de la Etapa 8 con MLflow `cierre-etapa8`, la precisión de que las "predicciones finales suavizadas" son las crudas de `cnn_s0`, y el análisis de error sobre la prueba como condicional (solo si el equipo incluye el modelo en su lista cerrada).
- Notebook: 337 celdas; 8.1 = 316–324 y 8.3 = 326–335 completas; **8.2 existe como encabezado (celda 336) después de la 8.3**, sin celdas: se deja ahí (orden de ejecución; mover exigiría entregar el notebook completo). Los contadores confirman el arranque de la sesión 31: 238–241, 243, 247, 248, 272, 316 (ec 1–9) y luego la 8.3 (ec 10–19).
- Repositorios clonados el 2026-11-28: equipo sin cambios (`58c34af`; ramas `main` y `etapa4-completa`; solo PR #1; nada oficial de las Etapas 6–8; sin rama paralela; sin `mlflow` en `requirements.txt`; módulos de `equipo/` iguales a los `%%writefile` del notebook salvo el salto de línea final). Curso `EAFIT-IA/si7011-DeepLearning` sin cambios (`6ebcff2`): el análisis de error es un entregable de S06 (`course/evaluation_strategy.md`: final evaluation, error analysis, limitations) y la confusión normalizada por fila con "¿qué pares se confunden más?" (3.6); no trata error por grupos ni por posición; calibración "Not covered".
- Estadística: §7.7 (P(j|i) 7.104; error total con costos C(j|i) 7.105; regla de Bayes 7.106; tasas aparentes 7.119 con validación cruzada o bootstrap; la 7.119 escribe P(i|j) con la suma en el otro índice: inconsistencia de notación del libro). La única comparación entre grupos del libro es ANOVA en frecuencia (§7.4–7.6, igualdad de funciones medias): no aplica a tasas de error por pozo. **El curso no cubre comparar errores entre grupos ni asociar el error con covariables**; diapositivas y archivos de R tampoco (búsqueda semántica, confianza moderada).
- Documentos que condicionan el diseño: `etapa5-objetivo3-analisis-error.md` (plantilla: C_ij, estratos, H1–H3 con regla de composición, perfiles solo de los pliegues 1–4; sus cifras son de la logística fuera de pliegue en 96 pozos); `etapa7-objetivo4-comparacion.md` (cortes por posición, espesor y contacto y descomposición por clase de `cnn_s0` ya hechos: se reproducen como control, no se repiten como hallazgo); `etapa8-objetivo1-suavizado.md` (subsegmentación: CNN 65–79% de los contactos de la etiqueta, capas cortas 0.51 frente a 0.41); `etapa8-objetivo3-calibracion.md` (intervalos y niveles de confianza; sobreconfianza en etiqueta de confianza 2–3 y en el borde); protocolo y métricas (inspección con etiqueta del pliegue 0: evitar; regla de soporte; Halite 20 filas y Anhydrite 17 no juzgables); `etapa3-objetivo4-pozos-representativos.md` (revisar el error de los pozos de baja cobertura —5 de los 20 del pliegue 0: `33/9-17`, `15/9-13`, `16/10-1`, `30/6-5`, `25/8-7`— y de los pozos fuera de `cp_runs`); `etapa5-objetivo4-matriz-transicion.md` (capas < 1.2 m: Dol 83%, Ls 72%, Coal 48%).

### Inconsistencias registradas
1. La lista de arranque del "Próximo paso" de la bitácora ("… bloques 1, 2 y 6 de la 8.3") falla: el bloque 6 (celda 331) usa `mass_bins`, `W_ROW_CAL`, `WELL_CODE_CAL`, `boot_idx_cal` (bloque 3) y `ADOPT_CAL` (bloque 5) → `NameError`. Correcta la del documento de OE3 (bloques 1–7 en orden). La lista de la bitácora omite además la 243. OE2 no usa ninguna celda de la 8.3. (Corregida en la bitácora en esta sesión.)
2. A la bitácora le faltaban la entrada de decisiones de la Etapa 8 OE3 y "Dependencias registradas en sesión 31" (agregadas en esta sesión).
3. La celda 317 (versión fallida de OE1) sigue en el notebook (ya registrada).
4. La dependencia de la sesión 20 ("repetir sobre las predicciones de prueba") choca con la regla de la lista cerrada: queda condicional.
5. `34/5-1 A` y `34/5-1 S` (una familia en la partición) están ambos en el pliegue 0 y cuentan como 2 de los 20 pozos en todo bootstrap; coherente con las cifras previas; declarado en las asociaciones.
6. En la celda 241 `val_wells` es un conjunto; la 272 lo redefine como arreglo (sin riesgo si se corre en orden).

## Decisiones (aprobadas por Juan José el 2026-11-28)

| # | decisión | valor |
|---|---|---|
| R1 | objeto del análisis | `cnn_s0` con argmax y T = 1 (modelo de despliegue). **Inferencia solo sobre `cnn_s0`** |
| R2 | salidas descriptivas | `cnn_s1–s2` (robustez; cifra del informe = media de semillas, C1); `bilstm_s0` (comparador); `cnn_r1_s0–s2` (dónde reduce el error el contexto); logística y constante en los mismos 20 pozos (referencias; el constante es el control de composición) |
| R3 | comparabilidad con la Etapa 5 | se repiten con las mismas definiciones: pérdida por clase real, C_ij con cuota del continuo y de Hal/Chk/Anh (marcadas no juzgables), concentración en el 20% peor, estratos (posición, huecos núcleo, `PEF`, confianza, espesor, contacto), G_w con regla de composición, perfiles de los pliegues 1–4. Los cortes de la 7.4 se reproducen (control 3) |
| R4 | cortes nuevos | tipología del error (aditiva); detección de contactos; nivel de confianza de la capa predicha cruzado con celdas y tipos; confianza de la etiqueta con exceso calibrado; `GROUP` agregado en el pliegue 0; grupos de pozos por señales documentadas |
| R5 | inferencia | tres asociaciones por pozo (A1–A3) sobre G_w de `cnn_s0`; todo lo demás descriptivo; los IC de los descriptivos miden precisión, no son contrastes; OE2 no agrega contrastes entre modelos |
| R6 | evidencia física | solo con la etiqueta de los pliegues 1–4 y sin predicciones de la CNN (en esos pliegues serían de entrenamiento); en el pliegue 0 solo tablas agregadas; ninguna figura por pozo con etiqueta del pliegue 0 |
| R7 | separación etiqueta–modelo | estratos de confianza con S_const del mismo estrato y exceso calibrado estandarizado por clase × espesor; confianza vacía aparte, sin interpretar |

## Prerregistro (escrito antes de ejecutar código; no se modificó después)

### Datos y frontera
- Arranque: 238, 239, 240, 241, 247, 248, 272 y 316; la 243 (`%pip install -q mlflow`) antes de MLflow. CPU basta. Ninguna celda de la 7.4, de los bloques 2–6 de la 8.1 ni de la 8.3. Nunca la 317 ni celdas de MLflow ya ejecutadas.
- Entradas (con huella): predicciones del pliegue 0 de las 9 corridas de OE1 (`RUNS8`, ya verificadas en la 316 y re-verificadas aquí); logística y constante de `paralelo/etapa5/oof_logreg.parquet` (`206eeefe`); `paralelo/etapa8/calibracion/intervalos_pliegue0_cnn_s0.parquet` (huella completa en `validacion_confianza.json`, `7b86c9a1`); `paralelo/etapa5/analisis_error_pozos.parquet` (`99f7ad2a`, covariables por pozo sin etiqueta: `nearest_train`, `n_curves`, `suite`, `in_cp`, `low_coverage`, `miss_pef`, `core_gap`); `comparacion/cortes.csv` y `comparacion/descomposicion_clase.csv` (huellas en `cierre_etapa7.json`).
- Etiqueta: solo `pool` (vía `load_split`, celda 238); columnas `FORCE_2020_LITHOFACIES_CONFIDENCE`, `GROUP`, `pef_posible_contaminacion` del mismo `pool`. Curvas interpoladas de `X_df` (celda 240). Ninguna celda lee el curado, el consolidado ni el sellado.
- La etiqueta del pliegue 0 entra en: `evaluate`, C_ij, estratos, tipología, contactos, niveles, exceso calibrado, `GROUP` agregado y asociaciones. Nada de eso cambia el flujo.
- Ponderación: fila con peso w = 1/(20·n_w) (como la principal); Σ w·A[y, ŷ] = −principal. Participación = fracción de ese total.
- Nombres nuevos con sufijo `_ae` / prefijo `AE_`.

### Análisis por clase
- Por salida: C_ij = Σ_filas w·A[y, ŷ] en la celda (i real, j predicha); Σ C_ij = −principal (control 2). Pérdida por clase real (filas) y por clase predicha (columnas: falsas alarmas). P̂(j|i) por filas. Cuota del continuo Ss–SsSh–Sh (bloque 3×3); Hal→Ss + Chk→Ss + Anh→Ls (Hal y Anh no juzgables en el pliegue 0). ΔC = C_log − C_cnn_s0 (y frente a `bilstm_s0` y `cnn_r1`, descriptivo). Coal: destinos de sus filas.
- Concentración: participación de los 4 peores pozos (20%) en Σ_w(−S_w).

### Estratos por fila (puntaje por pozo dentro del estrato; S_const, S_log, S_cnn; participación en la pérdida)
- Posición (`stratum`), espesor de la capa real (< 8, 8–19, 20–65, ≥ 66 filas), contacto (≤ 8 / > 8 filas; fila vecina = 1; extremos del sub-tramo no son contacto): definiciones de la 7.4 (control 3).
- Huecos núcleo (`GR`, `RHOB`, `NPHI`, `DTC`, `RDEP_log10` tras `interpolate_gaps`): `completa` / `hueco_interior` / `borde_o_no_corrida`, definición de la Etapa 5.
- `PEF`: `valido` / `barita` / `ausente` (definición de la Etapa 5).
- Confianza de la etiqueta: 1 / 2 / 3 / vacía.
- Nivel de confianza de la capa predicha (OE3): alta / media / baja.

### Tipología del error (solo filas con A[y, ŷ] > 0; asignación en este orden; aditiva)
Capas reales = rachas de la etiqueta dentro del sub-tramo; rachas predichas = rachas de ŷ dentro del sub-tramo.
1. **Capa delgada perdida**: la capa real de la fila tiene < 8 filas.
2. **Contacto corrido**: capa real ≥ 8 filas y, para un contacto real a ≤ 8 filas (arriba o abajo, dentro del sub-tramo), ŷ = clase de la capa real del otro lado de ese contacto.
3. **Capa espuria corta**: el resto con racha predicha < 8 filas.
4. **Confusión sostenida**: el resto (racha predicha ≥ 8 filas).
Se reporta la participación de cada tipo en la pérdida por salida y, para `cnn_s0`, cruzada con celdas, niveles de confianza y confianza de la etiqueta.

### Detección de contactos
- Contacto = cambio de clase entre filas consecutivas del mismo sub-tramo (real y predicho). Recall = fracción de contactos reales con un contacto predicho a ≤ τ filas; precisión = fracción de contactos predichos con un contacto real a ≤ τ. τ = 4 filas (principal) y 13 (comparable con la Etapa 5). Por pozo (media de pozos, principal) y agregado. Línea de azar analítica: fracción de filas del sub-tramo dentro de ±τ de un contacto del otro conjunto.

### Etiqueta frente a modelo
- Estratos de confianza con S_const, S_log y S_cnn; participación en filas y en pérdida.
- **Exceso calibrado**: por fila, costo esperado ĉ = Σ_i p_i·A[i, ŷ] (probabilidades de `cnn_s0`) y realizado c = A[y, ŷ]. E_s = Σ_{filas de s} w·(c − ĉ). Referencia: exceso medio por fila de las filas con confianza 1 en la misma celda clase real × espesor (si la celda no tiene filas con confianza 1, solo el espesor). Techo atribuible a la etiqueta en el estrato s = E_s − Σ_{filas de s} w·r(celda). Supuesto declarado: dentro de la misma celda, el modelo estaría igual de calibrado con etiqueta de confianza 1 que con 2–3. Es una cota con supuesto, no una separación exacta.
- Confianza vacía: estrato aparte; se verifica si es atributo de pozo completo (en el pliegue 0 y en los pliegues 1–4); no se interpreta.

### Análisis por pozo (20 pozos)
- S_w de cada salida; G_w = S_cnn_s0,w − S_const,w; S_cnn_s0,w − S_log,w. Covariables del parquet de la Etapa 5 más la fracción de filas con confianza 2–3 y las señales documentadas (baja cobertura, fuera de `cp_runs`, calidad de la Etapa 3).
- **Asociaciones declaradas (las únicas con inferencia)**, Spearman, bootstrap por pozo (`resample_index`, B = 2000, semilla 0):
  - A1: ρ(`nearest_train`, G_w) (réplica de H1).
  - A2: ρ(`miss_pef`, G_w).
  - A3: ρ(fracción de filas con confianza de etiqueta 2–3, G_w).
- Regla: real si el IC 95% excluye 0 (protocolo); robusta si además lo excluye el IC de Bonferroni (1 − 0.05/3). Composición si |ρ con S_const| ≥ |ρ con S_cnn_s0|. Con 20 pozos solo se detecta |ρ| ≳ 0.45 (se declara). `34/5-1 A`/`S` cuentan como dos pozos.

### Lectura geológica
- Pliegue 0 (agregado, sin figuras por pozo con etiqueta): por `GROUP`, filas %, participación en la pérdida de `cnn_s0`, costo por fila (ponderado), composición de la etiqueta (Ss + SsSh, Sh) y costo por fila del constante. Grupos "heterolíticos" = Ss + SsSh ≥ 30% de sus filas; "lutíticos" = Sh ≥ 80%.
- **Pares para la evidencia física, fijados por regla**: las 5 celdas fuera de la diagonal con mayor C_ij de `cnn_s0`, más Coal→Sh y Ls→Marl si no están.
- Evidencia física (solo filas de los pliegues 1–4, `in_train`): por par (i, j), medianas de `GR`, `RHOB`, `NPHI`, `DTC`, `PEF` y `RDEP` (las dos últimas desde `_log10`) de las clases i y j; separabilidad univariada por pozo (AUC de cada curva entre las filas de i y de j en pozos con ≥ 30 filas de cada clase; mediana entre pozos); P(j|i) de la logística fuera de pliegue restringida a los pliegues 1–4 (separabilidad de un modelo por fila).
- `25/4-5` (pliegue 0) solo sin etiqueta, como en OE3. Zechstein (Hal, Anh): no juzgables en el pliegue 0.

### Figuras (skill de visualización cargada antes)
1. C_ij de `cnn_s0` (% de la principal) y ΔC frente a la logística (divergente).
2. Tipología del error apilada por salida (constante, logística, `cnn_r1`, `cnn_s0`, `bilstm_s0`).
3. Separabilidad física de los pares en los pliegues 1–4.

### Reglas de lectura
- Si `evaluate` no reproduce los JSON o los cortes de la 7.4 no se reproducen exactamente, se detiene y se busca el error de alineación.
- Ningún hallazgo cambia candidatas, modelo de despliegue, regla de decisión, T, W, α, penalización ni predicciones; los que motiven diseño quedan como hipótesis para trabajo futuro (validación fuera del pliegue 0).
- Nada de lo observado cambia las definiciones de estratos, tipología, pares, covariables ni asociaciones.
- **Reúso del pliegue 0**: decisiones con su etiqueta hasta ahora: parada (33 modelos), penalización 2, α 2, adopción del suavizado 2 (λ sin etiqueta), costo mínimo 2, designación 1. **OE2: 0 decisiones.** Afirmaciones inferenciales previas en el pliegue 0: 24 (7.4: 9 + 5; OE1: 5; OE3: 5); OE2 agrega 3 → 27. Cualquier resultado "real" en el pliegue 0 es frágil.

### Controles de aceptación
1. **Entradas**: huellas = registro; claves = pliegue 0; `evaluate` de las 11 salidas = JSON guardados (redes: sus `evaluate_pliegue0_*`; logística y constante: los de `paralelo/etapa7/`); parquet de la Etapa 5 con los 20 pozos del pliegue 0.
2. **Aditividad**: Σ C_ij = −principal, Σ tipos = total, Σ estratos = total (< 1e-12) en cada salida.
3. **Reproducción de la 7.4**: cortes por posición, espesor y contacto y pérdida por clase de `cnn_s0`, logística y constante iguales a `cortes.csv` y `descomposicion_clase.csv`.
4. **Tipología**: ejemplo a mano resuelto = función; cada fila con error en exactamente un tipo; filas sin error en ninguno.
5. **Intervalos**: Σ filas = 234,596; 5,240 capas; capas = rachas de `y_pred` de `cnn_s0` dentro del sub-tramo; pozo, tope y clase coinciden; q recalculada desde las probabilidades = guardada; nivel recalculado = guardado.
6. **Frontera**: la evidencia física usa solo filas `in_train`; con la etiqueta del pliegue 0 permutada sus tablas son idénticas; ninguna figura por pozo con etiqueta del pliegue 0.
7. **Cierre**: `scan_notebook` limpio después de `# 5.`; 5 ensayos sin `registro_prueba.json`; `equipo/` con los mismos 7 archivos; huellas de la Etapa 7 (`cierre_etapa7.json`), OE1 (`config_suavizado.json`) y OE3 (`config_calibracion.json`) intactas; corrida de MLflow una sola vez; sin prueba en memoria.

### Predicciones (antes de correr; confianza baja)

| # | predicción |
|---|---|
| P1 | continuo Ss–SsSh–Sh = 55–68% de la principal de `cnn_s0` |
| P2 | la celda mayor es SsSh→Sh o Sh→SsSh, con 12–22% |
| P3 | pérdida por clase real: Ls 13–18%, Marl 6–9%, Tuf 3–5%, Coal ≤ 2% |
| P4 | ≥ 50% de las filas de Coal predichas como Shale |
| P5 | los 4 peores pozos concentran 33–45% de Σ(−S_w) |
| P6 | tipología de `cnn_s0`: delgada perdida 15–25%, contacto corrido 15–25%, espuria 5–12%, sostenida 40–60%; espuria de `cnn_r1` ≥ 1.5× la de `cnn_s0`; la de `bilstm_s0` menor que la de `cnn_s0` |
| P7 | contactos con τ = 4 (`cnn_s0`): recall 0.35–0.55, precisión 0.40–0.60; `bilstm_s0` con menos recall y más precisión |
| P8 | confianza 2–3 (~11% de las filas) = 20–32% de la pérdida; techo de exceso calibrado 0.02–0.06 en unidades de la principal |
| P9 | sin `PEF`, ganancia de `cnn_s0` sobre el constante > 0.15 |
| P10 | ninguna asociación real; A1 ρ ∈ [−0.45, 0.15]; A2 y A3 con ρ < 0 |
| P11 | costo por fila en grupos heterolíticos ≥ 2× el de los lutíticos |
| P12 | ≥ 60% del costo de las capas de confianza "alta" en el continuo |
| P13 | las cuotas de P1 y P6 varían ≤ 5 puntos entre semillas de la CNN |

### Productos y MLflow
- `paralelo/etapa8/analisis_error/`: `config_analisis_error.json`, `descomposicion.csv` (C_ij por salida), `estratos.csv`, `tipologia.csv`, `contactos.csv`, `pozos.parquet`, `asociaciones.json`, `etiqueta.json` (exceso calibrado), `grupos.csv`, `perfiles_pliegues1-4.csv`, figuras `etapa8_2_*.png`.
- MLflow `paralelo-etapa8`: una corrida `analisis-error` (`tipo = analisis`, `objetivo = 2`, `oficial = false`), métricas `analisis_` sin `val_`, huellas de origen y artefactos. Base copiada a `paralelo/mlflow/mlflow.db`. Se ejecuta una sola vez.

## Plan de bloques
1. Carga, huellas, reproducción de `evaluate`, intervalos y tabla por pozo (controles 1 y 5).
2. Descomposición por clase, reproducción de la 7.4 y concentración (controles 2 y 3; P1–P5).
3. Estratos y etiqueta frente a modelo (P8, P9).
4. Tipología, contactos y niveles de confianza (control 4; P6, P7, P12, P13).
5. Por pozo y asociaciones (P10).
6. Lectura geológica: `GROUP` agregado y evidencia física de los pliegues 1–4 (control 6; P11).
7. Figuras.
8. Productos, MLflow y cierre (control 7).

## Resultados

Todos los bloques con teoría previa (intuición, ejemplo de 5 datos, esquema) y probados antes en un entorno sintético (pool falso, `metricas.py` y matriz del repositorio, MLflow 3.18 con sqlite), con controles negativos donde aplicaba.

### Bloque 1 — carga, huellas, reproducción e intervalos
- **Controles 1 y 5 cumplidos**: 9 huellas de redes y la de la logística (`206eeefe`); `evaluate` de las 11 salidas = JSON guardados; parquet de la Etapa 5 (`99f7ad2a`) con los 20 pozos y sus puntajes de logística y constante = `evaluate` (1e-12); `cortes.csv` y `descomposicion_clase.csv` = `cierre_etapa7.json`; intervalos (`7b86c9a1`): 234,596 filas, 5,240 capas = rachas de `y_pred`, pozo, tope y clase coinciden, q recalculada exacta, nivel igual. Columnas de confianza, `GROUP` y barita presentes.
- Principales: `cnn_s0` −0.6366, `cnn_s1` −0.6762, `cnn_s2` −0.6264, `bilstm_s0` −0.6921, `cnn_r1_s0–s2` −0.6822 / −0.6662 / −0.6901, logística −0.8201, constante −1.0718. Filas por nivel de capa: alta 121,963 (52%), media 61,147 (26%), baja 51,486 (22%).

### Bloque 2 — descomposición por clase y concentración
- **Controles 2 y 3 cumplidos** (Σ C_ij = −principal en 14 salidas; pérdida por clase = 7.4).
- Cuota del continuo: constante 70.7%, logística 66.9%, red por fila 65.4%, `cnn_s0` 66.3% (s1 67.8, s2 68.1), BiLSTM 69.7%. Hal/Chk/Anh ≤ 0.13% en las redes (1.1% en la logística).
- Celdas de `cnn_s0` (% de su pérdida): SsSh→Sh 20.9, Sh→SsSh 19.1, Ss→Sh 13.3, Ss→SsSh 6.7, Ls→Sh 6.0, Marl→Sh 5.4, Ls→Ss 4.8, SsSh→Ss 3.2, Sh→Ss 3.1, Ls→SsSh 2.7, Tuf→Sh 2.5, Ls→Marl 2.0. Frente a la logística gana Ss→Sh +0.133, SsSh→Sh +0.108, Ls→Ss +0.053, Sh→Ss +0.021, Marl→Ss +0.020; pierde Sh→SsSh −0.110, Ss→SsSh −0.019, Ls→Marl −0.012, Ls→SsSh −0.009, Tuf→SsSh −0.007.
- Por clase real (`cnn_s0` / logística): Ss 21.3 / 30.5, SsSh 25.0 / 31.2, **Sh 23.5 / 7.3**, Ls 15.8 / 17.6, Marl 7.7 / 7.7, Tuf 4.2 / 3.4, Coal 1.4 / 0.9, Chk 0.6 / 1.1. Por clase predicha, la columna SsSh carga el 30.5% de la pérdida de `cnn_s0`.
- Destino de las filas de Coal: `cnn_s0` → Ss 0.49, Sh 0.34, SsSh 0.11, Coal 0.06 (exhaustividad s1 0.09, s2 0.27; BiLSTM 0); logística → Sh 0.58, Coal 0.26.
- Concentración en los 4 peores pozos: `cnn_s0` 30.9% (constante 33.1, logística 37.2, BiLSTM 33.7): `25/4-5` 1.016, `30/3-3` 0.976, `31/3-4` 0.976, `35/9-10 S` 0.966.
- Pares fijados por regla para el bloque 6: SsSh→Sh, Sh→SsSh, Ss→Sh, Ss→SsSh, Ls→Sh, Coal→Sh, Ls→Marl.

### Bloque 3 — estratos y etiqueta frente a modelo
- **Controles 2 y 3 cumplidos** (estratos suman 100%; posición, espesor y contacto = 7.4).
- Huecos núcleo (filas %, `cnn_s0` − constante, `cnn_s0` − logística, % de la pérdida de `cnn_s0` / de la logística): completa 73.0%, +0.53, +0.23, 76.4 / 83.7; hueco interior 3.8% (5 pozos), +0.20, +0.16, 2.0 / 3.2; **borde o no corrida 23.2% (20 pozos), +0.12, −0.06, 21.6 / 13.1**.
- `PEF`: válido 63.1%, +0.59, +0.23; barita 9.3%, +0.16, +0.10; **ausente 27.6% (17 pozos), −0.18, +0.06** (constante −0.70 frente a −1.21 con `PEF` válido; logística − constante −0.24); 24.4% de la pérdida de `cnn_s0`.
- Confianza de la etiqueta: 1 77.6% (18 pozos), +0.43, 72.7% de la pérdida, error 0.22; 2 8.3%, +0.31, 14.6%, error 0.41; 3 1.6%, +0.10, 3.8%, error 0.73; vacía 12.5% (9 pozos), +0.08 (logística − constante −0.56), 8.9%. El constante también se hunde en confianza 2–3 (−1.47, −2.22).
- Nivel de la capa predicha: alta 52.0% de las filas, 28.1% de la pérdida, `cnn_s0` − logística +0.05, error 0.12; media 26.1%, 21.3%, +0.54; baja 21.9%, 50.6%, +0.38, error 0.55.
- **Exceso calibrado**: total realizado − esperado 0.0438 (coincide con el autoestimado − real de OE3, +0.044). Por confianza (exceso; techo atribuible a la etiqueta [IC 95% por pozos]): 1: 0.0038; 0 (control); 2: 0.0230; 0.0112 [−0.015, 0.025]; 3: 0.0130; 0.0072 [0.001, 0.017]; vacía: 0.0040; 0.0038 [−0.025, 0.037]; **2 + 3: 0.0359; 0.0184 [−0.006, 0.033]**. La mitad del exceso de confianza 2–3 se explica por roca y espesor.
- Confianza vacía: no es atributo de pozo completo (pliegue 0: 2 pozos completos, 7 parciales, 11 sin; pliegues 1–4: 6 / 49 / 21; 9.45% de las filas). No se interpreta.
- **P8 falla por poco** (18.4% de la pérdida; techo 0.018). **P9 falla con signo contrario** (−0.18).

### Bloque 4 — tipología, contactos y niveles
- **Control 4 cumplido** (ejemplo a mano, exclusividad, suma 100%).
- Tipología (% de la pérdida; en unidades de la principal: delgada / contacto / espuria / sostenida):

| salida | % | absoluto |
|---|---|---|
| constante | 13.1 / 16.9 / 0.0 / 70.0 | 0.140 / 0.181 / 0.000 / 0.751 |
| logística | 15.8 / 16.3 / 7.1 / 60.8 | 0.130 / 0.134 / 0.058 / 0.499 |
| red por fila (media) | 17.8 / 17.2 / 16.1 / 48.9 | 0.121 / 0.117 / 0.109 / 0.333 |
| `cnn_s0` | 18.6 / 17.8 / 7.7 / 55.9 | 0.119 / 0.113 / 0.049 / 0.356 |
| CNN (media) | 18.3 / 18.4 / 7.1 / 56.1 | 0.118 / 0.119 / 0.046 / 0.363 |
| `bilstm_s0` | 17.6 / 17.1 / 5.4 / 59.9 | 0.122 / 0.118 / 0.038 / 0.415 |

- Contactos (7,101 reales en el pliegue 0; recall / precisión por pozo con τ = 4; azar): logística 0.315 / 0.501 (5,009 predichos; azar 0.115 / 0.209); red por fila 0.451 / 0.480 (9,092; 0.186 / 0.209); `cnn_s0` 0.374 / 0.531 (5,193; 0.134 / 0.209); s1 0.339 / 0.515; s2 0.343 / 0.540; `bilstm_s0` 0.343 / 0.547 (3,857; 0.113 / 0.209). Con τ = 13: `cnn_s0` 0.514 / 0.702 (azar 0.243 / 0.380).
- `cnn_s0` por nivel de capa (delgada / contacto / espuria / sostenida): alta 30.9 / 25.5 / 0.0 / 43.5; media 19.5 / 25.1 / 0.3 / 55.0; baja 11.5 / 10.3 / 15.1 / 63.1. Capas de confianza alta: continuo 60.9%; Ss→Sh 27.4, SsSh→Sh 27.1, Ls→Sh 15.2, Marl→Sh 12.3, Tuf→Sh 6.8, SsSh→Ss 3.5.
- `cnn_s0` por confianza de la etiqueta: 1 19.0 / 18.4 / 8.3 / 54.3; 2 15.2 / 14.8 / 6.4 / 63.6; 3 10.1 / 10.4 / 5.3 / 74.2; vacía 25.2 / 20.3 / 6.4 / 48.2.
- Celdas: SsSh→Sh 16 / 25 / 5 / 54; Sh→SsSh 6 / 7 / 12 / 76; Ss→Sh 23 / 27 / 2 / 48; Ss→SsSh 18 / 14 / 14 / 55; **Ls→Sh 68 / 20 / 0 / 11**; **Marl→Sh 6 / 8 / 4 / 82**; Ls→Ss 22 / 14 / 8 / 56; SsSh→Ss 33 / 28 / 15 / 24.
- **P6, P7, P12 (60.9%) y P13 (rangos ≤ 3.4 puntos) cumplen.**

### Bloque 5 — por pozo y asociaciones
- `miss_pef` de la Etapa 5 = el de este objetivo (diferencia 0.0).

| asociación | ρ con G | IC 95% | real | Bonferroni | ρ con S_cnn | ρ con S_const | composición |
|---|---|---|---|---|---|---|---|
| A1 `nearest_train` | 0.110 | [−0.389, 0.603] | no | [−0.453, 0.676] | −0.047 | −0.099 | sí (ρ ≈ 0) |
| A2 `miss_pef` | −0.089 | [−0.538, 0.366] | no | [−0.624, 0.456] | −0.119 | 0.136 | sí (ρ ≈ 0) |
| A3 confianza 2–3 | −0.282 | [−0.771, 0.186] | no | [−0.860, 0.306] | 0.067 | 0.292 | **sí** |

- Descriptivo: `core_gap` con G −0.36 (con S_const +0.31). Grupos: baja cobertura (5) G 0.33 frente a 0.47, S_const −0.83 (unidades gruesas de lutita: composición); fuera de `cp_runs` (1, `34/5-1 S`) normal; con señal documentada (12) G 0.35 frente a 0.56.
- La CNN nunca pierde contra el constante (20/20); pierde contra la logística en 6 pozos: `25/2-14` −0.31, `30/3-3` −0.21, `25/6-2` −0.05, `35/3-7 S` −0.02, `31/2-10`, `33/9-17` (≈ 0). `35/9-10 S`, `25/4-5` y `31/3-4` están entre los peores por composición (constante −1.70 a −2.37; G 0.71–1.40); **`30/3-3` (revestimiento) es el caso de fallo del modelo** (G 0.055, composición media). Hipótesis de calidad de datos, no verificada.
- **P10 cumple.**

### Bloque 6 — lectura geológica
- **Control 6 cumplido** (tablas físicas idénticas con la etiqueta del pliegue 0 permutada; solo pliegues 1–4).
- `GROUP` en el pliegue 0 (filas %, % de la pérdida de `cnn_s0`, costo por fila de la CNN / constante, tipología dominante): Shetland 20.8, 19.3, 0.72 / 1.20, 68% sostenida; Viking 9.2, 16.7, 0.72 / 1.46, heterolítico; Hordaland 28.1, 15.2, 0.44 / 0.53; Rogaland 11.0, 14.9, 0.75 / 1.16; Cromer Knoll 5.2, 14.4, 0.78 / 1.21, 10% espuria; Dunlin 8.1, 7.5, 0.52 / 1.04, **69% delgada + contacto**; Nordland 12.3, 5.4, 0.44 / 0.78; Vestland 3.0, 3.7, 1.01 / 1.71, **20% espuria**; Baat 2.0, 2.6, 0.89 / 2.40; Zechstein 0.07 (no juzgable); Hegre 0.09; sin grupo 0.02.
- **P11 no evaluable**: ningún grupo cumple Sh ≥ 80% (Hordaland 77.8%, Nordland 75.3%); la regla no se cambió. Descriptivo posterior al prerregistro: Hordaland + Nordland 0.44 por fila frente a 0.69 de los heterolíticos (razón ~1.6).
- Evidencia física (pliegues 1–4; AUC por pozo, mediana; mejor curva; P(j|i) / P(i|i) de la logística fuera de pliegue):

| par | pozos | mejor curva (AUC) | GR | RHOB | NPHI | DTC | RDEP | PEF | log P(j\|i) | log P(i\|i) |
|---|---|---|---|---|---|---|---|---|---|---|
| SsSh→Sh | 76 | NPHI 0.814 | 0.745 | 0.648 | 0.814 | 0.766 | 0.696 | 0.615 | 0.730 | 0.079 |
| Sh→SsSh | 76 | NPHI 0.814 | (igual) | | | | | | 0.033 | 0.913 |
| Ss→Sh | 76 | GR 0.945 | 0.945 | 0.671 | 0.910 | 0.766 | 0.690 | 0.673 | 0.323 | 0.549 |
| Ss→SsSh | 76 | GR 0.863 | 0.863 | 0.705 | 0.713 | 0.632 | 0.658 | 0.658 | 0.057 | 0.549 |
| Ls→Sh | 71 | NPHI 0.855 | 0.841 | 0.774 | 0.855 | 0.843 | 0.720 | 0.691 | 0.236 | 0.346 |
| Coal→Sh | 29 | RDEP 0.936 | 0.704 | 0.823 | 0.734 | 0.703 | 0.936 | 0.784 | 0.396 | 0.232 |
| Ls→Marl | 54 | GR 0.778 | 0.778 | 0.664 | 0.702 | 0.746 | 0.660 | 0.685 | 0.004 | 0.346 |

- Medianas (pliegues 1–4): Sh GR 77.9, RHOB 2.29, NPHI 0.365, DTC 119.8, RDEP 1.39, PEF 4.20; SsSh 61.2, 2.41, 0.277, 95.9, 1.88, 4.04; Ss 42.7, 2.25, 0.229, 96.1, 1.07, 3.66; Ls 33.9, 2.51, 0.181, 75.8, 2.57, 4.99; Marl 60.2, 2.47, 0.279, 90.8, 1.90, 4.52; Coal 60.0, **1.92**, 0.433, 110.0, **6.60**, 3.28.
- Límite declarado antes de ver resultados: la P(j|i) de la logística en los pliegues 1–4 lleva influencia indirecta de la etiqueta del pliegue 0 (cada pliegue se predijo con un modelo ajustado con los otros cuatro); el AUC y las medianas no.

### Bloque 7 — figuras (skill de visualización cargada; 4 colores de tipo validados en modo claro, contraste < 3:1 compensado con leyenda y valores escritos; divergente azul ↔ rojo con gris al centro)
- `etapa8_2_descomposicion.png` (`f7b8b903`), `etapa8_2_tipologia.png` (`bed90554`), `etapa8_2_separabilidad.png` (`312104d9`). Todas agregadas; ninguna figura por pozo con etiqueta del pliegue 0.

### Bloque 8 — productos, MLflow y cierre
- `paralelo/etapa8/analisis_error/`: `asociaciones.json` `f671ca4a`, `config_analisis_error.json` `0dfcb4a1`, `contactos.csv` `f75c9854`, `descomposicion.csv` `087306b7`, `estratos.csv` `9b2bb5ca`, `etiqueta.json` `ec879bd9`, `grupos.csv` `87051377`, `perfiles_pliegues1-4.csv` `2cdc8e03`, `pozos.parquet` `73923a7d`, `separabilidad_pliegues1-4.csv` `90d38bc6`, `tipologia.csv` `c610a9e9`, `tipologia_cruces.csv` `6ba81f18`, las 3 figuras y `mlflow_run_ids.json` `cd49b02d`.
- MLflow `paralelo-etapa8` / `analisis-error` `707e5d0ad649433cb4053ba4d13d429e` (`tipo = analisis`, `objetivo = 2`, `oficial = false`; tags con huellas de partición, trabajo, notebook y predicción de `cnn_s0`, y `run_id` de origen; métricas `analisis_`; los 15 archivos como artefactos). Base copiada a `paralelo/mlflow/mlflow.db`. **No re-ejecutar la 8b.**
- **Control 7 cumplido** (todos `True`): `scan_notebook` limpio; 5 ensayos sin `registro_prueba.json`; `equipo/` con 7 archivos; Etapa 7 (`e4f875f8`), OE1 (`b2e64eed`) y OE3 (`3e37aede`) intactos; entradas intactas; corrida de MLflow una vez; sin prueba en memoria.

### Revisión de las predicciones

| # | resultado | estado |
|---|---|---|
| P1 | continuo 66.3% | cumple |
| P2 | SsSh→Sh 20.9% | cumple |
| P3 | Ls 15.8, Marl 7.7, Tuf 4.2, Coal 1.4 | cumple |
| P4 | Coal→Sh 0.34; destino principal Ss 0.49 | falla |
| P5 | 30.9% | falla |
| P6 | 18.6 / 17.8 / 7.7 / 55.9; espuria red por fila 2.1×; BiLSTM menor | cumple |
| P7 | 0.374 / 0.531; BiLSTM 0.343 / 0.547 | cumple |
| P8 | 18.4%; techo 0.018 | falla por poco |
| P9 | −0.18 | falla (signo contrario) |
| P10 | 0.11 / −0.09 / −0.28, ninguna real | cumple |
| P11 | ningún grupo lutítico | no evaluable |
| P12 | 60.9% | cumple |
| P13 | rangos ≤ 3.4 puntos | cumple |

## Lectura

1. **El error de la CNN sigue siendo siliciclástico** (continuo 66%, como la logística) y **se concentra en la frontera SsSh/Sh (40%)**, el par menos separable con estas curvas (AUC 0.81 por pozo): es un continuo de contenido de arcilla cortado por una decisión del intérprete. Buena parte de esa pérdida es irreducible con los registros disponibles.
2. **La CNN gana identificando bien capas enteras, no resolviendo capas delgadas ni ubicando contactos.** El 78% de su ventaja sobre la logística está en la confusión sostenida; las pérdidas por capas delgadas (~0.12) y por contactos (~0.11–0.13) son casi iguales en todos los modelos, incluido el constante.
3. **El aporte del contexto vertical es quitar capas espurias eligiendo la roca correcta** (red por fila → CNN: −0.063 en capas espurias, +0.030 en confusión sostenida; neto +0.033, la cifra de la 7.4). El prior de continuidad de OE1 eliminaba el mismo parpadeo y solo ganaba +0.004: absorbe la capa espuria en la vecina, que a menudo es la equivocada.
4. **Límite de resolución**: capas < 1.2 m = 19% de la pérdida; Ls→Sh es 68% capas delgadas aunque la caliza gruesa es separable (AUC 0.86): las herramientas promedian los niveles finos de caliza con la lutita que los rodea (resolución 0.9–1.7 m, Etapa 3). Dos tercios de los contactos de la etiqueta no tienen pareja a 0.6 m.
5. **Confianza alta no protege de perder intercalaciones finas**: en las capas de confianza alta el 56% del costo son capas delgadas y contactos corridos, siempre hacia lutita (Ss, SsSh, Ls, Marl y Tuf dentro de paquetes gruesos de lutita). Para el usuario geólogo: "alta" significa unidad correcta, no detalle fino.
6. **La duda del intérprete explica poco del error**: techo atribuible a la etiqueta 0.018 (~3% de la principal), IC con 0; la mitad del exceso de las filas de confianza 2–3 es roca y espesor; A3 por pozo es composición. Matiza la lectura 2 de OE3.
7. **Dependencia de la suite de curvas**: sin `PEF` la CNN no supera al constante (−0.18), y con curvas núcleo ausentes en el borde o no corridas es peor que la logística. Por pozo no hay asociación (A2 ≈ 0): es un efecto de intervalo, no de pozo. Hipótesis no verificada: tramos someros de lutita perfilados con suite reducida.
8. **Por pozo**: ninguna asociación real; los peores pozos lo son por composición salvo `30/3-3` (revestimiento documentado), fallo real del modelo; la CNN supera al constante en los 20 pozos y pierde contra la logística en 6.
9. **Geología**: la pérdida está en Shetland (carbonato–marga–lutita en capas completas), Viking y Cromer Knoll; Hordaland y Nordland son baratas; Dunlin es un problema de resolución (capas finas) y Vestland de capas espurias. Asignaciones de unidad y edad de memoria, no verificadas en el proyecto. **El carbón es físicamente inconfundible** (`RDEP` 6.6 frente a 1.4 ohm·m, `RHOB` 1.92 frente a 2.29; AUC 0.94): su pérdida es del modelo (rareza, α = 0, 48% de capas delgadas), lo que respalda la hipótesis α = 0.5 + corrección por prior (no adoptada).
10. **Reúso del pliegue 0**: 0 decisiones; 3 asociaciones (27 afirmaciones inferenciales acumuladas en el pliegue 0).

## Productos de la hoja de ruta que aporta este objetivo

| producto (Etapa 8) | aporte del objetivo 2 | estado |
|---|---|---|
| análisis de error documentado, con confusiones sistemáticas y su lectura geológica | este documento; `paralelo/etapa8/analisis_error/` (16 archivos); 3 figuras; MLflow `analisis-error` | cumplido |
| figuras de interpretabilidad | — | OE4 |
| cierre de la Etapa 8 | — | después de OE4 |

## Implicaciones
- **OE4 (saliencia)**: requiere correr la red con sus `.pt` (arquitecturas de la 7.1), no predicciones guardadas. Preguntas prioritarias que deja OE2: qué curvas usa la CNN en la frontera SsSh/Sh (¿`NPHI`, `GR`?); qué hace la red en los tramos sin `PEF` (indicador de faltante); qué ve en `30/3-3`. Prerregistrar las preguntas antes de mirar mapas.
- **Cierre de la Etapa 8** después de OE4: `cierre_etapa8.json` con controles tipo K y MLflow `cierre-etapa8`; precisar que las "predicciones finales suavizadas" son las crudas de `cnn_s0`.
- **Etapa 9 (monitoreo)**: fracción de filas sin `PEF` y con curvas núcleo ausentes en el borde como señales por pozo nuevo; la confianza por capa alta no garantiza capas finas.
- **Informe**: (i) el error vive en un continuo físicamente traslapado; (ii) la red gana identificando capas, no en resolución; (iii) el contexto quita capas espurias; (iv) la etiqueta dudosa explica poco; (v) dependencia de `PEF`.
- **Equipo**: la evidencia física del carbón (AUC 0.94) respalda probar α = 0.5 + corrección por prior en su Etapa 7 oficial; la tipología y los contactos son una herramienta reutilizable; repetir el control de campo receptivo 1.
- **Prueba**: análisis condicional a la lista cerrada del equipo. `error_types` y `near` son genéricas; el resto de las funciones usa variables del pliegue 0 y habría que parametrizarlas.
- **Repositorio**: incluir este documento y `paralelo/etapa8/analisis_error/` en la rama paralela.

## Celdas del notebook (sección 8.2, todas nuevas, después de la celda 336)
1. Bloque 1: `AE_DIR`, `y_ae`, `w_ae`, `pred_ae`, `evals_ae`, `well_ae`, `wt_ae`, `lay_ae`, `level_row_ae`; controles 1 y 5. Se puede repetir.
2. Bloque 2: `cell_matrix`, `C_ae`, `share_ae`, `top_ae`, `by_cls_ae`, `coal_ae`, `conc_ae`, `pairs_ae`; controles 2 y 3. Se puede repetir.
3. Bloque 3: capas reales, `interior_gap`, `FAM_AE`, `cost_ae`, `stratum_table`, `strata_ae`, `label_ceiling`, `ceil_ae`, `boot_ae`; controles 2 y 3. Se puede repetir (~1 min).
4. Bloque 4: `error_types`, `types_ae`, `typ_ae`, `near`, `contact_match`, `cont_ae`, cruces; control 4. Se puede repetir.
5. Bloque 5: `pw_ae`, `assoc_ae`, `desc_ae`, `groups_ae`. Se puede repetir.
6. Bloque 6: `grp_ae`, `physical_tables`, `sep_ph_ae`, `med_ph_ae`; control 6. Se puede repetir.
7. Bloque 7: figuras. Se puede repetir.
8. 8a productos (se puede repetir); 8b MLflow (**ejecutada una vez; no re-ejecutar**); 8c cierre (se puede repetir; necesita el notebook guardado).

**Re-ejecución en una sesión nueva** (CPU): 238–241, 247, 248, 272, 316; bloques 1–7 y 8a en orden; 243 antes de la 8c; nunca la 8b ni la 317.

## Errores de Claude registrados
- P11 se prerregistró con un umbral (Sh ≥ 80%) que ningún grupo del pliegue 0 cumple; no se cambió la regla (no evaluable).
- La primera versión del bloque 6 permutaba `y_all` en el lugar (falló en la prueba sintética con un arreglo de solo lectura); se entregó con una copia permutada.
- En la prueba sintética del bloque 6, `idxmax` fallaba con pares sin pozos suficientes; corregido antes de entregar.
- Figura 2 con la leyenda encima del título e impresión de P7 del bloque 4 con claves de tupla; corregidas antes de entregar.
- La lista de señales documentadas por pozo (`SIGNALS_AE`) se armó a mano desde `etapa3-objetivo4-pozos-representativos.md` (supuesto declarado).

## Bibliografía
- Shumway & Stoffer, §7.7 (ecs. 7.104–7.106, 7.119).
- Frénay, B. & Verleysen, M. (2014). Classification in the presence of label noise: a survey. *IEEE TNNLS* 25(5), 845–869. DOI 10.1109/TNNLS.2013.2292894 (verificado; cuartil no verificado). Supone etiquetas sin confianza; FORCE la trae, lo que permite el exceso calibrado.
- Northcutt, C., Jiang, L. & Chuang, I. (2021). Confident learning: estimating uncertainty in dataset labels. *JAIR* 70, 1373–1411. DOI 10.1613/jair.1.12125 (verificado; cuartil no verificado). Solo como trabajo futuro (requiere probabilidades fuera de muestra en entrenamiento).
- No se buscó literatura Q2+ sobre tipologías de error en contactos de litofacies ni se verificó la litoestratigrafía noruega citada de memoria.
