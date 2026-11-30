# Etapa 5 — Objetivo específico 2: modelo de Markov oculto (CERRADO, 2026-11-19)

Sesión 19, 2026-11-19, con Claude. Sección 5.2 del notebook del custodio. **Trabajo paralelo, no oficial** (reglas de la sesión 18, en `etapa5-objetivo1-regresion-logistica.md`): nada en `equipo/`, todo en `paralelo/`, sin `evaluate_test` ni en ensayo, sin predicciones sobre los pozos de prueba, MLflow propio con `oficial = false`, rama propia en el repositorio. Depende del protocolo cerrado (`protocolo-evaluacion.md`) y de la logística del objetivo 1 (`206eeefe…`, `e7d1e4ad…`).

**Resumen:**

| elemento | valor |
|---|---|
| modelo prerregistrado (A) | Markov oculto supervisado; estados = litofacies; emisión híbrida (p_LR/prior)^λ de la logística sin pesos; transiciones por conteo (todas las filas, pozo + sub-tramo, +1); marginales hacia adelante–hacia atrás; λ por validación cruzada anidada |
| variante exploratoria (B) | igual, con emisión p_LR^λ (sin dividir por el prior); prerregistrada después del ciclo interno de A y antes de evaluar ningún pliegue decodificado |
| λ elegido | A: 0.02 (borde inferior) en los 5 pliegues; B: 1 (borde superior) en los 5 |
| principal, fuera de pliegue | A **−1.1075** [−1.2153, −1.0046]; B **−0.9301** [−1.0305, −0.8378]; logística −0.9202; constante −1.2210 |
| contrastes declarados (A) | A − logística **−0.187** [−0.276, −0.114], real, gana en 15 de 96; A − constante +0.113 [0.035, 0.196], real |
| contrastes posteriores al prerregistro (B) | B − logística **−0.010** [−0.016, −0.004], real, gana en 29 de 96; B − constante +0.291 [0.215, 0.375], real |
| pliegue 0 | A −0.9695; B −0.8403; logística −0.8201; constante −1.0718 |
| conclusión | **ninguna versión del HMM supera a la logística sin contexto bajo la métrica principal**; sin alarma de fuga |
| controles | los 6 cumplidos, más el control propio de B |
| MLflow | `hmm-a-hibrido` `1744acdd49cb499596195e7700310231`; `hmm-b-posterior` `31a8d66ba6e443f8b82041d3f8f9b67c` |

## Estado de partida (revisión de la sesión 19)

- Notebook: 196 celdas; sección 5.1 completa (12 celdas, contadores 1–12, sin errores); salidas iguales a lo documentado (constante −1.2210 / −1.0718; logística −0.9202 / −0.8201; C = {0.01, 1.0, 0.01, 0.01, 0.01}; huellas `206eeefe` y `e7d1e4ad`; `scan_notebook` → `[]`; `registro_ensayo.json` con 5 entradas; sin `registro_prueba.json`). Sección 5.2 solo con encabezado.
- Las predicciones guardadas de la logística son clases, no probabilidades; los modelos internos de la elección de C no se guardaron. Hubo que regenerar las probabilidades (bloque 1).
- Trampas de memoria tras la 5.1: `model` es el modelo externo del pliegue 4 (último del ciclo), no el del pliegue 0; `prep` es el del pliegue 0 de la celda 186.
- Repositorio `juanjo2684/force2020-litofacies` (verificado clonándolo el 2026-11-19): `main` = `58c34af`, ramas `main` y `etapa4-completa`; **no existe la rama del trabajo paralelo; `requirements.txt` sin `mlflow`** (pendiente de Juan José).
- Material del curso:
  - Estadística: §6.8, Ej. 6.17 (cadena de Markov oculta): filtro π_j(t|t−1) = Σ_i π_i(t−1|t−1)·π_ij (6.153) y π_j(t|t) ∝ π_j(t|t−1)·f_j(t) (6.152), que es la recursión hacia adelante normalizada; en el Ej. 6.18 las transiciones se fijan (0.75) y el resto se estima por cuasi-Newton; el suavizador π_j(t|n) se declara complicado en el modelo con cambio de régimen y se aproxima por el filtro. **No trata** Viterbi, el paso hacia atrás exacto ni la estimación de transiciones por conteo. Diapositivas y archivos de R: nada.
  - Aprendizaje Profundo: nada sobre Markov oculto, CRF ni Viterbi (solo decodificador seq2seq); sin cambios desde `6ebcff2` (2026-10-27).
  - Sistemas de Aprendizaje Automático: sin material en el proyecto.
- Rúbricas: Estadística pide coherencia método–objetivo, comparación crítica e interpretación; el documento final (3.4) pide modelos, **supuestos** e interpretación. Supuestos del HMM a declarar: Markov de orden 1, cadena homogénea entre pozos y profundidades, emisiones condicionalmente independientes dado el estado, duración geométrica de las capas.

## Cifras que condicionan el diseño

- Paso 0.152 m; permanencia por clase 1/(1 − p_ii)·0.152 m.
- Etapa 3: sin escala de capa única (espesor mediano 6–62 m según el orden; 6.2 m con β = 31.6); distancia al contacto mediana ~5 m, Q₀.₉ 24.5–25.7 m; capas < 1.2 m no resueltas por las curvas → el supuesto de duración geométrica del HMM (Krumbein & Dacey, 1969) está violado de entrada; se declara.
- Etapa 2: 296 sub-tramos (frontera dura), el más corto de 3 filas; 86% de las celdas interiores faltantes en huecos > 100 filas.
- W_ref = 339 filas; verificación con etiqueta en [231, 471] (objetivo 4). Estratos del pool: interior 1,115,017, borde 66,924, sin ventana 4,835.
- Logística: C = 0.01 en 4 de 5 pliegues (probabilidades aplanadas); errores sistemáticos en intervalos gruesos (Sandstone/Shale → Shale 75%, Tuff → Shale 86%, Halite → Sandstone 99.7%); Coal en capas delgadas (3,875 filas, 49 pozos). Basement solo en el pliegue 4 (`16/4-1`).

## Prerregistro (aprobado por Juan José el 2026-11-19, antes de ejecutar código) — modelo A

### Datos
- Las mismas variables de la 5.1 (`pool`, `X`, `y_all`, `fold`, `thin`, `wells`), cargadas con `load_split`. Ninguna celda nueva lee el curado, el consolidado ni el sellado. Las predicciones guardadas de la logística se leen de `paralelo/etapa5/oof_logreg.parquet` con su huella verificada (no contienen etiqueta).

### Modelo
- **Markov oculto supervisado**: estados = litofacies presentes (≥ 1 fila) en el entrenamiento del pliegue. Una clase ausente del entrenamiento (Basement al decodificar el pliegue 4) no es estado.
- **Emisiones híbridas**: e_t(s) = [p_LR(s | x_t) / p(s)]^λ, con la logística sin pesos del objetivo 1 (mismo pipeline, mismo C elegido) y p(s) = frecuencia de clases de las filas con que se ajustó esa logística (submuestreadas, pozos de entrenamiento del pliegue). Faltantes: heredados de la logística (relleno 0 + indicador).
- **Transiciones**: conteo de pares de filas consecutivas del mismo pozo y sub-tramo, con **todas las filas** de los pozos de entrenamiento del pliegue (no el submuestreo: estimaría P¹⁰), más 1 seudoconteo en cada celda entre estados presentes (Laplace, fijo, sin ajustar). Conteo agregado entre pozos (máxima verosimilitud de una cadena homogénea); límite declarado: los pozos largos pesan más.
- **Probabilidad inicial**: p(s) del entrenamiento, en cada reinicio.
- **Reinicio** de la cadena en cada pozo y en cada sub-tramo (`WELL` + `depth_segment`). Sin reinicio en huecos de curva: todas las filas tienen emisión y todas se predicen.
- **Decodificación principal**: marginales hacia adelante–hacia atrás (hacia adelante escalado = ec. 6.152–6.153 del curso; hacia atrás con las mismas constantes) y argmax por fila. **Viterbi** (en logaritmos) solo como fila descriptiva, sin contraste. La regla de costo mínimo con la matriz de penalización queda para la Etapa 8 (requiere marginales calibradas).
- **Implementación** propia en numpy, verificada contra enumeración exhaustiva en un ejemplo de 5 filas.

### Hiperparámetro y validación
- λ ∈ {1, 0.5, 0.2, 0.1, 0.05, 0.02} (λ = 1: híbrido puro; λ < 1 compensa que las emisiones de filas vecinas no son independientes).
- **Validación cruzada anidada**, misma estructura que C: para el pliegue externo k y cada pliegue interno j ≠ k, emisiones de la logística ajustada sin {k, j} con C = C_k, prior y transiciones de los pliegues ∉ {k, j}; se decodifica el pliegue j. Criterio: media de la principal (puntaje por pozo) sobre los 4 internos. Empate → λ mayor.
- Ciclo externo: emisiones de la logística sin k (C_k), transiciones de los pliegues ≠ k, λ_k.
- El modelo externo del pliegue 0 (logística `e7d1e4ad`, transiciones de los pliegues 1–4, λ_0) es el candidato a prueba solo si el equipo lo incluye en su lista cerrada.

### Productos
1. Probabilidades fuera de pliegue de la logística (`paralelo/etapa5/proba_logreg_oof.npz`, con sus p(s)), con huella.
2. Predicciones fuera de pliegue del HMM (marginal y Viterbi) sobre los 96 pozos (`paralelo/etapa5/oof_hmm.parquet`), con huella.
3. Conteos y matrices de transición por pliegue y de los pliegues 1–4 (`paralelo/etapa5/transiciones.npz`), con huella.

### Evaluación y contrastes
- `evaluate` sobre las predicciones fuera de pliegue (11 clases evaluables) y sobre el pliegue 0 (9): principal con IC, complementarias, por clase, confusión, por estrato, por pozo y dispersión de las 5 medias por pliegue. Diagnóstico descriptivo: filas dentro de huecos > 8 filas de alguna curva núcleo.
- **Contrastes declarados (dos)**: HMM − logística (principal) y HMM − constante, diferencia pareada pozo a pozo sobre los 96 pozos; repetidos en el pliegue 0.
- Análisis de error aquí: tabla por clase, pozos donde el HMM pierde contra la logística, lectura por estrato contra la logística y el constante del mismo estrato. Para el objetivo 3: lectura geológica de las confusiones, `nearest`, tercil de suite, cuadrantes. Para el objetivo 4: interpretación geológica de la matriz, permanencias, verificación de W con la etiqueta (solo pliegues 1–4, criterio de la sesión 12 sin cambios) y figuras con etiqueta de los 6 representativos en los pliegues 1–4.

### Predicción numérica (antes de correr)

| magnitud | predicción |
|---|---|
| principal, validación cruzada | **−0.87**, rango [−0.91, −0.80] |
| HMM − logística | ≈ +0.05, IC excluye 0; el HMM gana en ≥ 60 de 96 pozos |
| HMM − constante | real |
| principal, pliegue 0 | [−0.82, −0.70] |
| exactitud / F1 macro (validación cruzada) | 0.68–0.71 / 0.21–0.27 |
| exhaustividad de Coal | ≤ 0.237 (capas delgadas absorbidas) |
| λ elegido | ≤ 0.2 en ≥ 3 de 5 pliegues |
| ganancia sobre la logística, interior − borde | en valor absoluto < 0.05 |

Justificación: con puntaje ≈ −(1 − exactitud)·c̄ y c̄ = 0.92/0.326 ≈ 2.8 (objetivo 1), ganar 2 puntos de exactitud da ≈ −0.86. Los errores dominantes de la logística son sistemáticos en intervalos gruesos y la persistencia no los corrige; la ganancia esperada viene de eliminar cambios aislados en los bordes Sandstone/Shale/Limestone. Confianza baja a moderada: no se encontró una cifra publicada de HMM sobre FORCE con pozos ciegos.

### Reglas de lectura
- **Alarma de fuga**: principal > −0.75 en validación cruzada (ganancia > 0.17) o el HMM gana en > 90 de 96 pozos. Se detiene y se busca fuga antes de seguir.
- Diferencia HMM − logística real y negativa: se sospecha primero del orden de clases o de la alineación de filas.
- λ en el borde de la rejilla: se reporta como hallazgo; la rejilla no se amplía.
- Nada de lo observado cambia emisión, seudoconteo, rejilla ni decodificación.

### Controles de aceptación
1. Las clases que salen de las probabilidades externas reentrenadas son idénticas a `oof_logreg.parquet` (`206eeefe`); las probabilidades del pliegue 0 coinciden con el modelo guardado (`e7d1e4ad`); las medias internas con C_k reproducen las tablas de la sesión 18.
2. Con transiciones independientes (todas las filas de la matriz iguales a p(s)) el HMM reproduce exactamente la logística.
3. Transiciones contadas solo dentro de pozo y sub-tramo, distintas entre pliegues, con pozos de conteo disjuntos del pliegue decodificado; filas de la matriz suman 1.
4. Hacia adelante–hacia atrás y Viterbi iguales a la enumeración exhaustiva en 5 filas.
5. Cada fila del pool se predice exactamente una vez.
6. `scan_notebook` limpio después de `# 5.`.

### MLflow (paralelo)
- Experimento `paralelo-etapa5`, corrida `hmm-hibrido` con 5 hijas (λ elegido, tabla interna, transiciones contadas por pliegue).
- Etiquetas comunes + `objetivo = 2`, `oficial = false`, `emisiones_run_id = ca0b99786a404a059e52c69d6f57eb53`, `emisiones_modelo_sha256`, huellas de probabilidades, matrices y predicciones.
- Parámetros: emisión, seudoconteo, rejilla de λ, λ por pliegue, reinicios, decodificación. Métricas `cv_` y `val_` con `mlflow_scalars` y las diferencias declaradas. Artefactos: `oof_hmm.parquet`, `transiciones.npz` (las probabilidades solo por huella).

## Desviación: variante B (prerregistrada el 2026-11-19, aprobada por Juan José, después del ciclo interno de A y antes de evaluar cualquier pliegue decodificado)

**Motivo** (evidencia solo de los pliegues internos, que son de entrenamiento para cada k, y de proporciones sin etiqueta): ningún λ de A supera a la logística en el ciclo interno; λ = 0.02 (borde) gana en los 5 pliegues, con medias internas −1.07 a −1.18 frente a −0.90 a −0.98 de la logística; con λ ≥ 0.05 A es peor que el constante. El diagnóstico (pliegue externo 0, pliegues internos) aísla la causa en la división por el prior: con transiciones independientes A reproduce la logística (−0.9835, código correcto), pero la clase de mayor p/prior por fila, sin cadena, da −1.6338. Dividir por p(s) quita en cada fila la ventaja de Shale que la cadena devuelve solo una vez por capa, y convierte la probabilidad residual de clases raras en evidencia grande (con λ = 1 en el pliegue 0: Shale 0.417 de las predicciones frente a 0.597 del prior; Tuff 0.158 frente a 0.012; Basement 0.058 frente a 0.0001). Con λ = 0.02 el problema persiste en Chalk (0.057) y Tuff (0.052) y la cadena sobresuaviza (8–15 cambios de clase por km frente a ~180 de la etiqueta y 140–250 de la logística).

**Variante B**: emisión e_t(s) = p_LR(s | x_t)^λ, sin dividir por el prior. Todo lo demás idéntico a A: estados, transiciones (`ea0fd552`), probabilidades (`7c4b794c` y las internas), probabilidad inicial, reinicios, decodificación (marginal principal, Viterbi descriptivo), rejilla λ ∈ {1, 0.5, 0.2, 0.1, 0.05, 0.02} sin ampliar, validación cruzada anidada, criterio y regla de empate. Control propio: con transiciones uniformes (1/S entre estados presentes) y probabilidad inicial uniforme, B con λ = 1 reproduce exactamente la logística.

**Estatus**: A sigue siendo el modelo prerregistrado y el resultado oficial del objetivo; se evalúa igual, con sus contrastes declarados. B es exploratoria: sus contrastes (B − logística, B − constante) se reportan marcados "posteriores al prerregistro" y no sustituyen a los de A. No se agregan más variantes.

**Predicción de B (antes de su ciclo interno)**:

| magnitud | predicción |
|---|---|
| λ elegido | entre 0.05 y 0.5 en ≥ 3 de 5 pliegues (no en el borde 0.02) |
| principal, validación cruzada | −0.90, rango [−0.95, −0.85] |
| B − logística | ≈ +0.02; puede no ser real (IC con 0) |
| exhaustividad de Coal | ≤ 0.237 |
| cambios de clase por km | entre los de A (≈ 10) y los de la logística (≈ 190) |

Justificación: con el prior conservado en cada fila, B no infla las clases raras; su efecto se limita a la persistencia, que según lo predicho para A da una ganancia pequeña. Confianza baja.

**Pronóstico actualizado de A** (informativo; la predicción prerregistrada de A no se cambia): con el ciclo interno, A externo ≈ −1.13, rango [−1.20, −1.05]; A − logística ≈ −0.2, real y negativa; la predicción prerregistrada de A fallará.

## Resultados por bloque

Todos los bloques con teoría previa (intuición, ejemplo de 5 datos, esquema).

- **Bloque 1** (arranque y probabilidades de la logística): variables de la 5.1 presentes; huellas `206eeefe` (predicciones) y `e7d1e4ad` (modelo) verificadas antes de usar. 5 modelos externos (C del objetivo 1) y 20 internos (sin {k, j}, C = C_k) en 7.4 min. **Control 1 cumplido**: argmax de las probabilidades externas = `oof_logreg.parquet` en las 1,186,776 filas (0 diferencias); probabilidades del pliegue 0 = modelo guardado (diferencia máxima 0.0); medias internas con C_k = tablas de la sesión 18 (−0.9835, −0.9423, −0.9225, −0.8993, −0.9293); probabilidades sin NaN, filas suman 1; internas cubren exactamente las filas fuera de k. Prior p(s) por pliegue externo: Shale 0.597–0.617, Sandstone 0.138–0.151, Sandstone/Shale 0.118–0.143, Limestone 0.044–0.053, Basement 0.0001 (0 al decodificar el pliegue 4). Producto: `paralelo/etapa5/proba_logreg_oof.npz` (`7c4b794c…`; probabilidades externas, priors, orden de clases). Las internas quedan en memoria (se regeneran con la celda 2 del bloque).
- **Bloque 2** (matrices de transición): sub-tramos contiguos en el orden del pool; 1,186,538 pares = filas − tramos; paso dentro del tramo exactamente 0.152 m (mín. = máx.); pozos de conteo disjuntos del pliegue decodificado; filas de las 5 externas y las 20 internas suman 1; matrices distintas entre pliegues. **Control 3 cumplido.** Matriz de los pliegues 1–4 (descriptiva; lectura geológica en el objetivo 4), p_ii y permanencia media geométrica 0.152/(1 − p_ii): Shale 0.9841 (9.6 m), Sandstone 0.9637 (4.2 m), Sandstone/Shale 0.9489 (3.0 m), Marl 0.9576 (3.6 m), Dolomite 0.8131 (0.8 m), Limestone 0.9235 (2.0 m), Chalk 0.9855 (10.5 m), Halite 0.9954 (32.8 m), Anhydrite 0.9540 (3.3 m), Tuff 0.9763 (6.4 m), Coal 0.8851 (1.3 m), Basement 0.9035 (1.6 m; 102 pares sin salidas, el valor lo fija el seudoconteo). Transiciones sin conteo por fila: 0 (Shale) a 11 (Basement). p_ii estable entre pliegues (Shale 0.9833–0.9841; Dolomite 0.803–0.825; Halite 0.990–0.997). La etiqueta cambia de clase ~184 veces por km (26,652 salidas en ~145 km de los pliegues 1–4). Observaciones sin interpretar: las permanencias de la etiqueta son más cortas que la escala de PELT de la Etapa 3 (consistente con la advertencia de la sesión 13 sobre capas delgadas), y Dolomite y Coal quedan por debajo de la resolución de las curvas (~1.2 m). Producto: `paralelo/etapa5/transiciones.npz` (`ea0fd552…`; conteos por pliegue y matrices externas).
- **Bloque 3** (hacia adelante–hacia atrás y Viterbi): **control 4 cumplido** (marginales y verosimilitud iguales a la enumeración exhaustiva de 3⁵ caminos con un reinicio interno; Viterbi igual al camino de máximo peso); **control 2 cumplido** (con transiciones independientes, argmax = logística en el pliegue 0, diferencia máxima de probabilidad 3.1e-8). Tiempos: 2.8 s (marginales) y 1.7 s (Viterbi) por 100k filas. Diagnóstico sin etiqueta con λ = 1 en el pliegue 0: cambia el 50.4% de las filas frente a la logística; cambios de clase por km 140.5 (logística), 42.1 (HMM), 30.5 (Viterbi).
- **Bloque 4** (λ anidado y decodificación externa de A): λ elegido = 0.02 (borde) en los 5 pliegues. Medias internas (λ = 1 … 0.02): pliegue 0 −1.5911, −1.5785, −1.5425, −1.4870, −1.3848, −1.1832; pliegue 1 −1.6163, −1.5770, −1.4734, −1.3876, −1.2914, −1.1332; pliegue 2 −1.6870, −1.5819, −1.4565, −1.4167, −1.3429, −1.1706; pliegue 3 −1.6190, −1.4516, −1.3599, −1.2981, −1.2208, −1.0688; pliegue 4 −1.4928, −1.4651, −1.4262, −1.3837, −1.2950, −1.1343 (14.4 min en total con la decodificación). **Control 5 cumplido** (cada fila decodificada una vez; Basement no predicho en el pliegue 4). Cambios de clase por km (logística / HMM / Viterbi): 140.5/8.4/1.8, 226.9/14.5/2.0, 188.1/11.1/2.4, 248.9/12.0/1.6, 184.6/10.3/1.8. Productos: `paralelo/etapa5/oof_hmm.parquet` (`32ac4668…`; marginal y Viterbi de A) y `paralelo/etapa5/post_hmm_oof.npz` (`7f6d2e86…`; marginales de A, no prerregistrado, para objetivo 3 y Etapa 8). Diagnóstico interno y proporciones: ver "Desviación: variante B".
- **Bloque 4B** (variante B): control propio cumplido (transiciones e inicio uniformes, λ = 1 → logística exacta; diferencia máxima 3.1e-8). λ elegido = 1 (borde superior) en los 5 pliegues; las medias internas empeoran de forma monótona al bajar λ. Medias internas con λ = 1 frente a la logística: −0.9873 / −0.9835, −0.9488 / −0.9423, −0.9333 / −0.9225, −0.9109 / −0.8993, −0.9424 / −0.9293 (B algo peor en los 5); con λ = 0.02: −1.0834, −1.0122, −1.0496, −1.0425, −1.0587 (6.9 min el ciclo interno). Cada fila decodificada una vez; Basement no predicho en el pliegue 4. Cambios de clase por km (logística / B / Viterbi B): 140.5/26.0/21.3, 226.9/39.6/31.4, 188.1/34.1/25.9, 248.9/39.0/28.9, 184.6/31.5/24.1. Proporciones de clase predichas casi iguales a las de la logística (Shale 0.769 frente a 0.757; sin inflación de clases raras). Productos: `paralelo/etapa5/oof_hmm_b.parquet` (`94bf2cb5…`), `paralelo/etapa5/post_hmm_b_oof.npz` (`3a0ac58b…`).
- **Bloque 5** (evaluación y contrastes): ver tablas y lectura. Sin alarma de fuga en A ni en B. Precisión de implementación: el diagnóstico de huecos usó "alguna curva núcleo (`GR`, `RHOB`, `NPHI`, `DTC`, `RDEP_log10`) ausente tras `interpolate_gaps`", más amplio que lo prerregistrado ("huecos > 8 filas") porque incluye bordes y curvas nunca medidas; es descriptivo y por filas.
- **Bloque 6** (MLflow y cierre): corridas `hmm-a-hibrido` (`1744acdd49cb499596195e7700310231`, `prerregistro = si`) y `hmm-b-posterior` (`31a8d66ba6e443f8b82041d3f8f9b67c`, `prerregistro = posterior`), cada una con 5 hijas (λ y pares contados por pliegue), métricas `cv_`/`val_`, Viterbi, diferencias, `contrastes.json`, `seleccion_lambda.json`, predicciones y transiciones como artefactos; etiquetas con `emisiones_run_id` y huellas de modelo, probabilidades, transiciones, predicciones y marginales. El experimento tiene 19 filas (7 del objetivo 1 + 12). Base copiada a `paralelo/mlflow/`. Se instaló `mlflow` de nuevo (sesión reiniciada) sin reiniciar el kernel. **Cierre**: `scan_notebook` después de `# 5.` → `[]` (**control 6 cumplido**); `evaluate` reproducible; parquets A y B iguales a la memoria; `registro_prueba.json` no existe y `registro_ensayo.json` sigue con 5 entradas; `equipo/` sin cambios (7 archivos). Huellas finales: `proba_logreg_oof.npz` `7c4b794c`, `transiciones.npz` `ea0fd552`, `oof_hmm.parquet` `32ac4668`, `post_hmm_oof.npz` `7f6d2e86`, `oof_hmm_b.parquet` `94bf2cb5`, `post_hmm_b_oof.npz` `3a0ac58b`.

### Tabla comparativa (actualiza la del objetivo 1)

Validación cruzada (96 pozos):

| modelo | score por pozo | IC 95% | score por filas | F1 macro | exactitud balanceada | exactitud |
|---|---|---|---|---|---|---|
| constante (Shale) | −1.2210 | [−1.3316, −1.1124] | −1.1722 | 0.0689 | 0.0909 | 0.6100 |
| logística sin contexto | **−0.9202** | [−1.0223, −0.8294] | −0.9271 | 0.2335 | 0.2151 | 0.6736 |
| HMM A (prerregistrado) | −1.1075 | [−1.2153, −1.0046] | −1.0908 | 0.1788 | 0.2835 | 0.6102 |
| Viterbi A (descriptivo) | −1.3244 | [−1.4440, −1.2000] | −1.3545 | 0.1420 | 0.2769 | 0.5155 |
| HMM B (exploratorio) | −0.9301 | [−1.0305, −0.8378] | −0.9344 | 0.2208 | 0.2030 | 0.6717 |
| Viterbi B (descriptivo) | −0.9329 | [−1.0323, −0.8405] | −0.9372 | 0.2175 | 0.2006 | 0.6709 |

Pliegue 0 (20 pozos; modelos de los pliegues 1–4):

| modelo | score por pozo | IC 95% | score por filas | F1 macro | exactitud balanceada | exactitud |
|---|---|---|---|---|---|---|
| constante | −1.0718 | [−1.2895, −0.8879] | −1.0327 | 0.0882 | 0.1111 | 0.6586 |
| logística | **−0.8201** | [−1.0184, −0.6522] | −0.7397 | 0.2577 | 0.2362 | 0.7407 |
| HMM A | −0.9695 | [−1.1963, −0.7631] | −0.9064 | 0.1772 | 0.2622 | 0.6663 |
| Viterbi A | −1.1509 | [−1.4133, −0.8964] | −1.1514 | 0.1732 | 0.3275 | 0.5741 |
| HMM B | −0.8403 | [−1.0404, −0.6673] | −0.7554 | 0.2457 | 0.2250 | 0.7366 |
| Viterbi B | −0.8458 | [−1.0479, −0.6688] | −0.7595 | 0.2435 | 0.2235 | 0.7357 |

Medias por pliegue (0–4): logística −0.8201/−0.9701/−0.9566/−0.9498/−0.9093; A −0.9695/−1.0697/−1.1583/−1.3089/−1.0386; B −0.8403/−0.9882/−0.9675/−0.9438/−0.9156 (B mejor que la logística solo en el pliegue 3).

Contrastes (diferencia pareada pozo a pozo; gana / pierde / empates):

| conjunto | contraste | diferencia | IC 95% | real | pozos |
|---|---|---|---|---|---|
| validación cruzada | A − logística (declarado) | −0.1874 | [−0.2761, −0.1139] | sí | 15 / 81 / 0 |
| validación cruzada | A − constante (declarado) | +0.1134 | [0.0345, 0.1955] | sí | 68 / 25 / 3 |
| validación cruzada | B − logística (posterior) | −0.0100 | [−0.0160, −0.0043] | sí | 29 / 67 / 0 |
| validación cruzada | B − constante (posterior) | +0.2908 | [0.2152, 0.3746] | sí | 82 / 14 / 0 |
| pliegue 0 | A − logística | −0.1494 | [−0.2414, −0.0648] | sí | 2 / 18 / 0 |
| pliegue 0 | A − constante | +0.1023 | [−0.0080, 0.2045] | no | 14 / 3 / 3 |
| pliegue 0 | B − logística | −0.0202 | [−0.0322, −0.0092] | sí | 4 / 16 / 0 |
| pliegue 0 | B − constante | +0.2315 | [0.1412, 0.3324] | sí | 17 / 3 / 0 |

Por estrato (validación cruzada, puntaje por pozo):

| modelo | interior | borde | sin ventana |
|---|---|---|---|
| constante | −1.2060 | −1.5006 | −1.3827 |
| logística | −0.9026 | −1.1938 | −1.1096 |
| HMM A | −1.0924 | −1.3526 | −1.3053 |
| Viterbi A | −1.3091 | −1.5851 | −1.2544 |
| HMM B | −0.9116 | −1.2051 | −1.1167 |
| Viterbi B | −0.9147 | −1.2079 | −1.1204 |

Por clase (validación cruzada; exhaustividad / F1): Sandstone logística 0.543/0.525, A 0.411/0.450, B 0.532/0.520; Sandstone/Shale 0.071/0.111, 0.018/0.033, 0.058/0.093; Shale 0.928/0.828, 0.871/0.802, 0.933/0.825; Marl 0.007/0.012, 0.132/0.131, 0.005/0.009; Limestone 0.345/0.373, 0.018/0.034, 0.318/0.354; Chalk 0.048/0.075, 0.880/0.260, 0.052/0.084; Anhydrite 0.186/0.282, 0.606/0.167, 0.145/0.237; Tuff 0.000/0.000, 0.169/0.066, 0.000/0.000; Coal 0.237/0.363, 0.012/0.024, 0.190/0.307; Dolomite y Halite 0 en los tres.

Pozos donde más pierden frente a la logística: A — `7/1-2 S` −2.391, `25/11-5` −1.752, `34/10-33` −1.019, `16/10-5` −0.857, `30/6-5` −0.669, `31/2-1` −0.662, `25/7-2` −0.627, `34/11-1` −0.615. B — `32/2-1` −0.113, `25/10-9` −0.066, `31/3-4` −0.066, `34/6-1 S` −0.062, `35/3-7 S` −0.058, `16/2-6` −0.056, `34/5-1 S` −0.053, `15/9-23` −0.050.

Diagnóstico de huecos (36.4% de las filas con alguna curva núcleo ausente tras interpolar; puntaje por filas con hueco / sin hueco): constante −1.1033/−1.2117; logística −1.0094/−0.8800; A −1.1975/−1.0296; Viterbi A −1.5863/−1.2217; B −1.0053/−0.8938; Viterbi B −1.0068/−0.8974.

### Revisión de las predicciones

A (prerregistrada): principal −1.1075 fuera de [−0.91, −0.80] (**falla**; cae dentro del pronóstico informativo [−1.20, −1.05]); A − logística −0.187, gana en 15 (**falla**); A − constante real (**cumple**); pliegue 0 −0.9695 fuera de [−0.82, −0.70] (**falla**); exactitud 0.610 y F1 macro 0.179 (**fallan**); exhaustividad de Coal 0.012 ≤ 0.237 (**cumple**); λ ≤ 0.2 en ≥ 3 pliegues (**cumple**, pero en el borde 0.02 en los 5); interior − borde de la ganancia sobre la logística: −0.190 frente a −0.159, diferencia 0.031 < 0.05 (**cumple**). La predicción fue optimista: supuso que la emisión híbrida conservaba el comportamiento de la logística.

B (posterior): principal −0.9301 dentro de [−0.95, −0.85] (**cumple**); λ en el borde 1, no en [0.05, 0.5] (**falla**); B − logística −0.010, real y negativa, no +0.02 (**falla** el signo); Coal 0.190 ≤ 0.237 (**cumple**); cambios por km 26–40 (**cumple**).

### Lectura

1. **Ninguna versión del HMM supera a la logística sin contexto** bajo la métrica principal; las dos superan al constante en la validación cruzada. Sin alarma de fuga (los dos empeoran, no mejoran). El contexto vertical aportado como persistencia de primer orden sobre la salida de un clasificador lineal no agrega valor aquí.
2. **A (híbrido posterior/prior) falla por la emisión, no por el código**: con transiciones independientes reproduce exactamente la logística, pero la división por el prior lo vuelve un clasificador "balanceado" (exactitud balanceada 0.284 frente a 0.215; Chalk 0.88, Anhydrite 0.61, Tuff 0.17, Marl 0.13) a costa de Shale, Sandstone y Limestone, y la matriz de penalización castiga eso. Principal y exactitud balanceada ordenan distinto: se reporta como hallazgo (protocolo §5). El mismo fenómeno se vio en la Etapa 4 (sorteo con proporciones −1.705; F1 macro mayor que el constante).
3. **B pierde poco pero de forma sistemática** (en los tres estratos, −0.007 a −0.011; en 67 de 96 pozos; en 4 de 5 pliegues). La logística ya cambia de clase a un ritmo comparable al de la etiqueta (140–250 frente a ~184 por km); B lo baja a 26–40 y absorbe capas delgadas reales (Coal 0.237 → 0.190, Limestone 0.345 → 0.318). Los errores dominantes de la logística son sistemáticos en intervalos gruesos y la persistencia no los corrige. Hipótesis no verificada: la decodificación por argmax de marginales con p_ii altos suprime las capas minoritarias más de lo que la etiqueta lo hace.
4. **λ en los bordes en ambos casos** (0.02 en A, 1 en B): la rejilla no se amplía (prerregistro). En B, λ → ∞ tiende a la logística, así que el borde superior indica que menos cadena es mejor.
5. **Estratos**: el HMM no tiene ventana; la diferencia frente a la logística es casi igual en interior, borde y sin ventana (B −0.009/−0.011/−0.007). El borde sigue siendo ~0.29 peor que el interior en todos los modelos: efecto de posición en las etiquetas (objetivo 1).
6. **Huecos**: en filas con alguna curva núcleo ausente (36%) B queda prácticamente igual a la logística (−1.005 frente a −1.009); pierde en las filas completas (−0.894 frente a −0.880).
7. **Viterbi** es peor que las marginales en A y en B (coherente con que la métrica es por fila).
8. **Supuestos violados identificados**: emisiones de filas vecinas no independientes (λ); duración geométrica de las capas; homogeneidad de la cadena entre pozos (conteo agregado). La violación del primero explica directamente el comportamiento de A.

## Implicaciones para objetivos y etapas posteriores

- **Objetivo 3**: análisis de error por clase con las tres filas (logística, A, B); lectura geológica de Halite → Sandstone, Chalk → Sandstone, Anhydrite → Limestone (que ningún modelo corrige); pozos donde A pierde mucho (`7/1-2 S`, `25/11-5`, `34/10-33`) y los 12 donde la logística pierde contra el constante; relación con `nearest`, tercil de suite y cuadrantes 15–17. Marginales disponibles (`post_hmm_oof.npz`, `post_hmm_b_oof.npz`).
- **Objetivo 4**: matriz de transición de los pliegues 1–4 (`transiciones.npz`, `ea0fd552`) interpretada geológicamente; permanencias (Shale 9.6 m, Sandstone 4.2 m, Halite 32.8 m, Dolomite 0.8 m, Coal 1.3 m) frente a la escala de la Etapa 3; la etiqueta cambia ~184 veces por km; verificación de W con la etiqueta (solo pliegues 1–4, criterio de la sesión 12 sin cambios; se espera W menor por capas delgadas) y figuras con etiqueta de los 6 representativos en los pliegues 1–4 (cargar la skill de visualización antes).
- **Etapa 7**: la referencia con contexto a superar sigue siendo la logística (−0.9202 validación cruzada; −0.8201 pliegue 0); el HMM no eleva la barra. La ganancia del contexto se lee por estrato contra la logística y el constante.
- **Etapa 8**: evidencia en contra de un suavizado HMM simple sobre la salida de un clasificador bajo esta métrica; si se propone suavizado estructurado, debe compararse contra la salida cruda con contraste declarado. La regla de costo mínimo con marginales calibradas sigue pendiente.
- **Equipo**: cifras paralelas; pueden servir de contraste para la referencia oficial, no la sustituyen. El modelo de los pliegues 1–4 del HMM (A o B) solo va a prueba si el equipo lo incluye en su lista cerrada; con estos resultados no hay motivo para proponerlo.
- **Repositorio**: agregar `mlflow` a `requirements.txt`; trabajo paralelo (notebook, documentos de los objetivos 1–2) en rama propia.

## Celdas del notebook (sección 5.2, todas nuevas)

1. Bloque 1, celda 1: arranque, verificación de huellas, `proba_12`, `fit_prior`.
2. Bloque 1, celda 2: 5 modelos externos y 20 internos.
3. Bloque 1, celda 3: control 1 y guardado de `proba_logreg_oof.npz`.
4. Bloque 2, celda 1: conteos por pliegue y matrices.
5. Bloque 2, celda 2: control 3, tabla de los pliegues 1–4, guardado de `transiciones.npz`.
6. Bloque 3, celda 1: `emissions`, `segment_starts`, `forward_backward`, `viterbi`.
7. Bloque 3, celda 2: controles 4 y 2, tiempos, diagnóstico sin etiqueta.
8. Bloque 4, celda 1: ciclo interno de λ (A).
9. Bloque 4, celda 2: decodificación externa de A, control 5, guardado.
10. Diagnóstico interno y proporciones.
11. Bloque 4B, celda 1: control de B y ciclo interno de λ.
12. Bloque 4B, celda 2: decodificación externa de B, guardado.
13. Bloque 5, celda 1: evaluaciones.
14. Bloque 5, celda 2: contrastes, alarma, estratos, clases, peores pozos, huecos.
15. `%pip install -q mlflow` (si la sesión se reinició).
16. Bloque 6, celda 1: MLflow.
17. Bloque 6, celda 2: controles de cierre.

**Re-ejecución en una sesión nueva**: correr las cinco primeras celdas de código de la 5.1 y luego la 5.2 en orden (~45 min: bloque 1 ~8 min, bloques 4 y 4B ~14 y ~9 min). **No re-ejecutar la celda de MLflow** (duplicaría corridas). Los archivos `.npz` y `.parquet` se reescriben con el mismo contenido.

## Bibliografía

- Shumway, R. H. & Stoffer, D. S. *Time Series Analysis and Its Applications*, 3.ª ed.: §6.8, Ej. 6.17–6.18 (libro guía).
- Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. *Proc. IEEE* 77(2), 257–286. DOI 10.1109/5.18626 (verificado). Fuente canónica del hacia adelante–hacia atrás y Viterbi en HMM discretos.
- Viterbi, A. J. (1967). Error bounds for convolutional codes and an asymptotically optimum decoding algorithm. *IEEE Trans. Inf. Theory* 13(2), 260–269. DOI 10.1109/TIT.1967.1054010 (verificado).
- Bourlard, H. & Wellekens, C. J. (1990). Links between Markov models and multilayer perceptrons. *IEEE TPAMI* 12(12), 1167–1178. DOI 10.1109/34.62605 (verificado). Fuente del híbrido posterior/prior.
- Eidsvik, J., Mukerji, T. & Switzer, P. (2004). Estimation of geological attributes from a well log: an application of hidden Markov chains. *Mathematical Geology* 36(3), 379–397. DOI 10.1023/B:MATG.0000028443.75501.d9 (verificado; cuartil no verificado). Mar del Norte.
- Lindberg, D. V. & Grana, D. (2015). Petro-elastic log-facies classification using the expectation–maximization algorithm and hidden Markov models. *Mathematical Geosciences*. DOI 10.1007/s11004-015-9604-z (verificado; cuartil no verificado).
- Tian, M., Omre, H. & Xu, H. (2021). Inversion of well logs into lithology classes accounting for spatial dependencies by using hidden markov models and recurrent neural networks. *J. Petrol. Sci. Eng.* 196, 107598. DOI 10.1016/j.petrol.2020.107598 (verificado; cuartil no verificado). HMM frente a GRU y a un clasificador sin contexto, validación cruzada en 3 pozos.
- Feng, R. (2020). Lithofacies classification based on a hybrid system of artificial neural networks and hidden Markov models. *Geophys. J. Int.* 221(3), 1484–1498. **DOI no verificado.**
- Feng, R. et al. (2018). Reservoir lithology classification based on seismic inversion results by Hidden Markov Models. *Mar. Petrol. Geol.* 93, 218–229. DOI 10.1016/j.marpetgeo.2018.03.004 (verificado; sísmica, no registros).
- Krumbein, W. C. & Dacey, M. F. (1969). Markov chains and embedded Markov chains in geology. *Mathematical Geology* 1(1), 79–96. DOI 10.1007/BF02047072 (verificado). Duración geométrica implícita en una cadena con diagonal > 0.
- **No se encontró un HMM sobre FORCE 2020 evaluado por pozos ciegos.**
