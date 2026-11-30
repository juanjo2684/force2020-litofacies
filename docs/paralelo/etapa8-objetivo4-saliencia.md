# Etapa 8, objetivo 4 — Explorar qué curvas pesan más en la decisión del modelo, mediante saliencia o atención (trabajo paralelo)

Estado: **CERRADO** (sesión 33, 2026-11-28/29; bloques 1–8c; control 9 con 16/16 verificaciones en `True`). Prerregistro escrito y aprobado por Juan José (2026-11-28, 20:04) **antes de escribir código y antes de mirar cualquier mapa de saliencia**. Trabajo paralelo, no oficial (reglas de la sesión 18). Productos en `paralelo/etapa8/saliencia/`; MLflow `paralelo-etapa8`, corrida `saliencia` (`4ad070436dd742aa8e097d4ffa7a806b`), `oficial = false`. Nada en `equipo/`; sin `evaluate_test`; sin predicciones sobre la prueba; sin reentrenar ni actualizar pesos (solo pasadas hacia adelante y hacia atrás sobre los `.pt` guardados). **Este objetivo no tomó ninguna decisión que cambie predicciones.** Pendiente fuera de OE4: cierre de la Etapa 8.

## Revisión inicial (sesión 33)

- Hoja de ruta, Etapa 8: productos (1) predicciones finales comparadas con la salida cruda — cumplido (crudas de `cnn_s0`, `ea453cf0`; OE1 y OE3); (2) análisis de error — cumplido (OE2); (3) figuras de interpretabilidad y evaluación de la calibración — calibración cumplida (OE3), **interpretabilidad = este objetivo (cumplido)**. Después: cierre de la Etapa 8 (`cierre_etapa8.json`, controles tipo K, MLflow `cierre-etapa8`).
- Flujo fijado: `cnn_s0` (pesos `4d133cc7`), argmax, T = 1, confianza por capa predicha (`intervalos_pliegue0_cnn_s0.parquet`, `7b86c9a1`).
- Notebook: 348 celdas al inicio; encabezado `## 8.4` en la celda 347, sin código. La 8.2 sigue después de la 8.3 y la 317 sigue presente (ya registrados). Al cierre: 363 celdas (14 nuevas de código en la 8.4; ninguna existente modificada).
- Repositorios clonados el 2026-11-28: equipo sin cambios (`58c34af`; ramas `main` y `etapa4-completa`; sin rama paralela; sin `mlflow` en `requirements.txt`). Curso `EAFIT-IA/si7011-DeepLearning` sin cambios (`6ebcff2`; todas las ramas remotas integradas en `main`). **El curso no trata saliencia, gradientes integrados, oclusión ni Captum.** Lo más cercano: 3.2 mide el campo receptivo con el gradiente de una salida y advierte que el campo receptivo efectivo es menor que el teórico (Luo et al., 2016); 3.5 y 5.5 muestran mapas de atención con la advertencia de que un mapa de atención es una pista, no una explicación (Abnar & Zuidema, 2020). Rúbrica de Aprendizaje Profundo: "interpretabilidad básica".
- Estadística: §4.8 (regresión con rezagos, ec. 4.112; función de respuesta al impulso): el perfil vertical ∂z_t/∂x_{t+h} es su análogo local no lineal. §7.7: en un discriminante lineal la atribución es exacta (coeficiente × (x − x₀)), base del control 4. §4.6 (coherencia): bajo 1.2 m las curvas son independientes (Etapa 3). El libro no trata saliencia.
- Documentos que condicionan el diseño: `etapa8-objetivo2-analisis-error.md` (frontera SsSh/Sh = 40% de la pérdida; sin `PEF` la CNN es 0.18 peor que el constante; `30/3-3` fallo real; Coal separable por `RDEP`, AUC 0.94); `etapa8-objetivo1-suavizado.md` y `etapa7-objetivo4-comparacion.md` (contexto +0.033, 54% a ≤ 8 filas de un contacto, patrón local y no continuidad); `etapa7-objetivo1-arquitecturas.md` (CNN de 8 bloques, máscara por capa, campo receptivo 339, 103,436 parámetros; contrato del `.pt`); `etapa6-objetivo1…4` (canales 0–13 curvas escaladas con 0 = mediana de los pliegues 1–4; 14–27 faltante; 28–41 interpolado; 42 fila real; faltante e interpolado excluyentes; relleno = 0 en los 43 canales, siempre al final; `interpolate_gaps` rellena todo hueco interior ≤ 8 filas; `SGR` 100% faltante en el pliegue 0).

### Inconsistencias registradas
1. **La celda 244 (6.1, MLflow `ventaneo`, "no re-ejecutar") se volvió a ejecutar** en el runtime de la sesión 30 (contador 15, entre la 321 = 14 y la 322 = 17 de la 8.1; la 245 = 16). Su salida guardada muestra `run_id` `8a2b5bbd12134a71b682234e98f705ac`, distinto del registrado (`408174bf…`): probable corrida duplicada en `paralelo-etapa6`. La celda reescribió `indice_recortes.parquet`, `subtramos_pool.parquet`, `representacion.json` y `manifiesto_etapa6.json`. **Bloque 1 (dos veces): las huellas de los productos de la Etapa 6 siguen iguales a `cierre_etapa6.json`** (la reescritura fue idéntica). Queda por verificar el inventario de MLflow en el cierre de la Etapa 8; no se borra nada sin aprobación de Juan José.
2. **La lista de arranque de la bitácora (238–241, 247, 248, 272, 316) no basta para OE4**: `DilatedCNN` solo existe en la celda 273, que depende de `wds` (264, sección 6.4), sube 0.65 GB de entradas a la GPU y fija `cudnn.deterministic`; `make_cnn` (274) depende de `X_tr`. `etapa7-objetivo1-arquitecturas.md` dice "cargar con `make_cnn()`", que no corre sin la 273. Solución aplicada: celda nueva con una copia de la arquitectura (`SalCNN`, mismos módulos), construida desde el `cfg` del `.pt`, con carga estricta y banderas de cuDNN.
3. La bitácora registraba del curso "sin saliencia (solo mapa de atención en 5.5)"; faltaban 3.2 (gradiente → campo receptivo efectivo) y 3.5 (atención del ViT).
4. Contadores mezclados entre runtimes (8.1 y 8.3 repiten 10–19): no prueban el orden de ejecución.
5. `SGR` falta en todo el pliegue 0: su atribución allí es cero por construcción; no se juzga.
6. **(Encontrada en el bloque 8b) El experimento `paralelo-etapa8` guarda sus artefactos en `/content/mlruns/4`**, el disco temporal de Colab (las Etapas 6 y 7 usan `paralelo/mlflow/artefactos/`). Las 29 corridas de OE1–OE3 apuntan ahí: **sus artefactos de MLflow se perdieron** al cerrarse cada sesión. Se conservan etiquetas, parámetros y métricas en `mlflow.db`, y los productos en sus carpetas de Drive con huellas en los `config_*.json`. Para OE4 no se cambió la configuración del experimento: la corrida se registró normalmente y sus 20 artefactos se copiaron a `paralelo/mlflow/artefactos/etapa8/4ad070436dd742aa8e097d4ffa7a806b/` (ruta en `mlflow_run_ids.json`; huellas en `productos_sha256.json` dentro de la corrida). Decisión sobre OE1–OE3: en el cierre de la Etapa 8.

## Decisiones (aprobadas por Juan José el 2026-11-28)

| # | decisión | valor |
|---|---|---|
| G1 | objeto | `cnn_s0` cargado desde su `.pt`; `cnn_s1–s2` para consistencia entre semillas; `cnn_r1_s0` como control estructural del perfil y comparación descriptiva. BiLSTM fuera (no es despliegue). Atención no aplica (la CNN no tiene atención; transformador fuera por D3) |
| G2 | método principal | **gradientes integrados (IG)** sobre los 14 canales de valor (0–13); línea base x₀ = 0 en esos canales (mediana de entrenamiento, el mismo valor que codifica un faltante); indicadores de faltante e interpolado y canal de fila real **fijos** en su valor observado; camino recto, regla del punto medio con m pasos |
| G3 | salidas | log p de la clase decidida ŷ (fija a lo largo del camino) para todo; **log-odds z_Sh − z_SsSh** en la frontera; **z_Coal − z_ŷ** en filas de carbón real (agregado). Descartados: logit crudo (invariancia de la softmax a una constante común), probabilidad (se satura), costo esperado de FORCE (la regla adoptada es argmax) |
| G4 | método secundario | **oclusión "no corrida"**: valor 0, faltante 1, interpolado 0 en **todo el sub-tramo** (nunca ventanas cortas: los huecos interiores < 9 filas no existen en entrenamiento); fila real intacta. Medidas: tasa de cambio del argmax y Δ log p_ŷ (sin etiqueta) y Δ principal (con etiqueta). Evidencia válida solo para curvas con ausencia ≥ 10% de las filas de los pliegues 1–4 (lista fijada en el bloque 1 sin mirar resultados); las demás se reportan como extrapolación |
| G5 | diagnósticos | gradiente simple y gradiente × entrada (= IG con un paso) solo como diagnóstico de saturación; f(x₀) (todas las curvas presentes en la mediana, indicadores reales) como detector de atajo por indicadores |
| G6 | unidad y agregación | curva agrupada con sus indicadores (14 unidades; con IG la atribución cae en el valor). Por fila: atribución con signo A_k y cuota \|A_k\|/Σ_j\|A_j\|. Peso por pozo 1/20; IC por bootstrap de pozos (`resample_index`, B = 2000, semilla 0) como precisión. Cortes sin etiqueta: clase predicha, par de las dos clases más probables, estrato (`interior`/`borde`/`sin_ventana`), distancia al contacto predicho (≤ 8 / > 8 filas), nivel de confianza de la capa (alta/media/baja), estado de `PEF` (válido/ausente, por el indicador). Con etiqueta, solo agregado: clase real y acierto/error |
| G7 | perfil vertical | atribución por desfase h ∈ [−169, 169]; bandas \|h\| ≤ 1, 2–8, 9–25, 26–169; h80 = menor semiancho que contiene el 80% de Σ\|A\|; cerca (≤ 8 filas de un contacto predicho) frente a lejos |
| G8 | ventanas | IG por fila sobre la ventana [t − 169, t + 169] ∩ sub-tramo, relleno al final hasta 339 filas (formato de entrenamiento); equivalencia con el sub-tramo completo verificada (control 2) |
| G9 | pasos m | el menor m de {16, 32, 64, 128} cuyo P99 de \|Σ_k Σ_h A − (f(x) − f(x₀))\| / max(\|f(x) − f(x₀)\|, 0.5) sea < 0.01, fijado con una muestra **sin etiqueta de los pliegues 1–4** (20 filas por pozo, semilla 0) antes de calcular IG en el pliegue 0; si ninguno cumple, 128 y se reporta |
| G10 | muestras (pliegue 0, sin etiqueta) | (a) 200 filas al azar por pozo (semilla 0) = 4,000; (b) frontera: filas cuyas dos clases más probables son {SsSh, Sh}, hasta 100 por pozo (semilla 1), fuera de (a); (c) `30/3-3`: 500 filas al azar (semilla 2), incluidas las suyas de (a). Carbón: filas con etiqueta Coal del pliegue 0, hasta 2,000 (semilla 3), solo tablas agregadas. Oclusión: las 234,596 filas |
| G11 | inferencia | **2 contrastes declarados** (oclusión de `PEF` y de `NPHI`; ver abajo); todo lo demás descriptivo; 0 decisiones con la etiqueta del pliegue 0 |
| G12 | cómputo | GPU T4 de Colab (la reproducción exacta solo se ha logrado en GPU con cuDNN determinista); IG en float32 con control de completitud; equivalencias en float64. Sin AWS |

## Prerregistro

### Datos y frontera
- Arranque: 238, 239, 240, 241, 247, 248, 272, 316; la 243 antes de MLflow. **Nunca** la 242 (prueba), 244/245 (MLflow y cierre de la 6.1), 262–264, 273–277, celdas de MLflow ya ejecutadas ni la 317.
- Entradas: `.pt` de `cnn_s0–s2` (`paralelo/etapa7/`) y `cnn_r1_s0` (`paralelo/etapa7/comparacion/control/`), con huellas de `config.json` / `config_control.json` (`RUNS8`); predicciones guardadas (`RUNS8`); `intervalos_pliegue0_cnn_s0.parquet` (huella en `validacion_confianza.json`); `separabilidad_pliegues1-4.csv` de OE2 (orden físico de curvas; **al final no se usó**).
- Ninguna carga nueva con etiqueta; ninguna celda lee el curado, el consolidado ni el sellado. La etiqueta del pliegue 0 solo entra en: los dos contrastes declarados, Δ principal descriptivo por curva, el corte acierto/error y clase real (agregados) y la muestra de carbón. Todo lo demás se calcula sin etiqueta (control 8).
- Nada de lo observado cambia predicciones, modelo de despliegue, regla de decisión, T, W, α, penalización, arquitecturas ni la lista de curvas.

### Contrastes declarados (pliegue 0, diferencia pareada por pozo)
Para k ∈ {`PEF_log10`, `NPHI`}: R_k = filas del pliegue 0 con la curva observada (faltante = 0). D_w = S_w(ocluida, R_k) − S_w(original, R_k), en pozos con ≥ 8 filas en R_k (se reporta cuántos). Contraste = media de D_w. Real si el IC 95% excluye 0 (protocolo); robusto si además lo excluye el IC de Bonferroni (1 − 0.05/2). Negativo = la curva aporta a la métrica. Lectura de `PEF`: si D(PEF) queda lejos del −0.18 de OE2, esa brecha es sobre todo composición del intervalo, no falta de información.

### Predicciones (antes de correr; confianza baja)

| # | predicción | resultado |
|---|---|---|
| P1 | frontera SsSh/Sh: las dos curvas con mayor cuota media son `NPHI` y `GR` (en cualquier orden) | falla (`GR`, `DTC`) |
| P2 | global: las tres mayores cuotas son `GR`, `NPHI` y `RDEP_log10` (cualquier orden) y suman ≥ 0.50 | falla (`GR`, `DTC`, `RHOB`) |
| P3 | `DRHO` + `SP_scaled` < 0.15 de la cuota global | **cumple** (0.085) |
| P4 | perfil: ≥ 70% de Σ\|A\| en \|h\| ≤ 8; h80 ≤ 25 filas; cerca de contactos predichos la fracción fuera de ±8 supera a la de lejos por ≥ 5 puntos | falla (57%; h80 41) |
| P5 | oclusión de `PEF`: D entre −0.08 y −0.01, real; cambio de argmax en 3–10% de R_PEF | **en parte** (D sí; 10.2%) |
| P6 | oclusión de `NPHI`: D entre −0.10 y −0.02, real, de mayor magnitud que `PEF` | **en parte** (real y mayor; −0.246 fuera de rango) |
| P7 | en filas sin `PEF`, la cuota de `RHOB` + `NPHI` + `GR` sube ≥ 5 puntos frente a filas con `PEF` (cuotas renormalizadas sin `PEF`) | falla (solo sube `GR`) |
| P8 | carbón real predicho como otra clase: atribución media de `RDEP_log10` a z_Coal − z_ŷ positiva en ≥ 60% de esas filas | **cumple** (62.4%) |
| P9 | `30/3-3` está entre los 3 pozos más alejados (distancia L1 entre vectores de cuotas) de la mediana de los otros 19 | falla (15/20) |
| P10 | semillas: Spearman de cuotas por clase predicha s0 frente a s1 y s2, mediana entre clases ≥ 0.7 | cumple como fue escrita; **no informativa** (E7) |
| P11 | cordura: aleatorizar solo la cabeza deja la Spearman por fila (sobre curvas) < 0.5; aleatorización completa < 0.2 | falla (0.83 → 0.72) |
| P12 | f(x₀): coincidencia de argmax con ŷ en filas con ŷ ≠ Shale < 0.3 | **cumple** (0.17) |

### Reglas de lectura y alarmas
- Un control fallido detiene el objetivo hasta encontrar la causa. Si la reproducción (control 1) no es exacta, nada se interpreta.
- **Atajo**: si f(x₀) coincide con ŷ en > 50% de las filas con ŷ ≠ Shale, o `DRHO` + `SP_scaled` > 0.30 de la cuota global, se detiene la lectura geológica y se trata primero como atajo (indicadores, estado del pozo o deriva). **Ninguna alarma se activó.**
- `SGR` no juzgable en el pliegue 0; Halite y Anhydrite tampoco. La oclusión de curvas con ausencia < 10% en entrenamiento es extrapolación.
- La figura de `30/3-3` va sin etiqueta; su lectura está condicionada a que el pozo se señaló como fallo usando la etiqueta (OE2).
- Ningún hallazgo cambia el flujo; lo que motive diseño queda como hipótesis.
- **Reúso del pliegue 0**: OE4 agrega 0 decisiones y 2 afirmaciones inferenciales (27 → 29).

### Controles de aceptación
1. **Reproducción**: huella de cada `.pt` = registro; `classes` = `CODES`; construcción desde `cfg` y `n_in` del `.pt`; carga estricta; parámetros 103,436 (CNN) y 37,900 (CNN1); `predict_val` en GPU con cuDNN determinista: `y_pred` idéntico y máx. \|Δp\| = 0.0 frente a las predicciones guardadas (tolerancia de K3: < 1e-6).
2. **Ventanas**: logit de la fila central de la ventana = logit del sub-tramo completo, float64, < 1e-10, en 500 filas que incluyan bordes y sub-tramos cortos.
3. **Completitud**: regla G9 cumplida; P50 y P99 del error reportados en el pliegue 0.
4. **Lineal analítico**: en un modelo lineal sintético con softmax, IG del log-odds = (w_a − w_b)·(x − x₀) exacto.
5. **Aleatorización en cascada** (cabeza; bloques 8 → 1; proyección): Spearman por fila entre atribuciones original y aleatorizada, reportada por etapa.
6. **CNN1**: atribución exactamente 0 en h ≠ 0.
7. **Oclusión**: entrada ocluida con valor 0, faltante 1, interpolado 0 en la curva y el resto de canales idénticos; curvas ya ausentes en todo el sub-tramo → salida idéntica; ausencia por curva en los pliegues 1–4 reportada.
8. **Frontera**: con la etiqueta del pliegue 0 permutada, todas las tablas sin etiqueta salen idénticas; muestras (a)–(c) sin etiqueta; ninguna figura por pozo con etiqueta del pliegue 0.
9. **Cierre**: `scan_notebook` limpio después de `# 5.`; 5 ensayos sin `registro_prueba.json`; `equipo/` con los 7 archivos; huellas de la Etapa 7 (`cierre_etapa7.json`), OE1 (`config_suavizado.json`), OE3 (`config_calibracion.json`) y OE2 (`config_analisis_error.json`) intactas; entradas intactas; corrida de MLflow una sola vez; sin prueba en memoria.

### Figuras (skill de visualización cargada antes; ver E8)
1. Cuota por curva × clase predicha (`cnn_s0`, sin etiqueta) → **sustituida por E8**.
2. Perfil vertical de \|A\| por desfase, cerca y lejos de contactos predichos, con CNN1 como referencia.
3. Oclusión por curva: cambio de argmax y Δ log p_ŷ, con la ausencia en entrenamiento anotada.
4. `30/3-3` sin etiqueta: curvas, predicción y curva dominante por fila.

### Productos y MLflow
- `paralelo/etapa8/saliencia/`: `config_saliencia.json`, `reproduccion.json`, `ig_muestra.parquet` (atribución por fila y curva, bandas del perfil), `perfil_vertical.csv`, `cuotas.csv`, `frontera.csv`, `carbon.csv`, `oclusion.csv`, `contrastes_oclusion.json`, `cordura.json`, `semillas.csv`, `pozo_30-3-3.csv`, figuras `etapa8_4_*.png`, `mlflow_run_ids.json`; cachés intermedios `cache_ig.npz` (bloque 3) y `cache_oclusion.npz` (bloque 4).
- MLflow `paralelo-etapa8`: una corrida `saliencia` (`tipo = analisis`, `objetivo = 4`, `oficial = false`), métricas `analisis_`, huellas de origen. Una sola vez.

## Enmiendas y desviaciones posteriores al prerregistro

| # | fecha | enmienda | momento | motivo |
|---|---|---|---|---|
| E1 | 2026-11-29 | **Control 3 no cumplido al 1%**: ningún m de la rejilla dio P99 < 0.01 en los pliegues 1–4 (m = 128: P50 1.08e-3, P99 1.34e-2, máx. 2.79e-2). Se aplica el respaldo de G9: **m = 128**. El umbral no se cambia; la completitud se reporta también en el pliegue 0 | antes de mirar mapas del pliegue 0 | el error cae ~1/m: discretización de un camino con quiebres de ReLU, no error de código (controles 2, 4 y 6 exactos; mismas cifras en CPU y en GPU) |
| E4 | 2026-11-29 | la clase objetivo ŷ de IG en el pliegue 0 es la **decisión guardada** (`raw8`); se reporta en cuántas filas difiere el argmax de la ventana | antes de mirar mapas | la decisión desplegada es la guardada |
| — | 2026-11-29 | E2 (modo rápido de cuDNN), E3 (muestras reducidas) y E5 (CPU) **propuestas y descartadas**: con la GPU de vuelta, el modo determinista tarda 0.03–0.04 s por fila con m = 128 y da atribuciones idénticas al rápido (dif. 0.0) | antes de mirar mapas | sesión reiniciada sin GPU; al recuperar la T4 no hizo falta recortar |
| E6 | 2026-11-29 | corte descriptivo de la frontera: **disputada** (\|p_Sh − p_SsSh\| < 0.3) frente a **resuelta**; P1 se evalúa con la definición prerregistrada | antes de mirar atribuciones de frontera (después de ver que la frontera prerregistrada abarca 5,087 de 6,299 filas) | la definición original incluye lutitas muy seguras con SsSh como segunda opción |
| — | 2026-11-29 | **Desviación de diseño (error de Claude)**: no se anticiparon filas cuya ventana no tiene ninguna curva (13 filas, todas de `30/3-3`; atribución nula, cuota 0/0). Se excluyen de las cuotas (5a-bis); tres columnas corregidas | después de ver el bloque 5a | ver errores registrados |
| — | 2026-11-29 | descriptivo posterior: **cuota condicionada a que la curva exista** en la fila | después del bloque 5a | evita castigar curvas por su ausencia |
| E7 | 2026-11-29 | **posterior al resultado del control 5**: diagnóstico de la aleatorización (ρ solo sobre curvas presentes, ρ con signo, parecido con \|entrada\|) y **referencia de red totalmente aleatoria** sobre la muestra (a): cuota en exceso sobre la aleatoria y perfil aleatorio. La pregunta "qué curvas pesan" se lee en adelante con el exceso, el signo y la oclusión, no con la cuota sin signo | después del control 5 | P11 falló: la cuota sin signo es en parte magnitud de entrada y ceros compartidos |
| E8 | 2026-11-29 (**aprobada** por Juan José) | figura 1 = (a) exceso de cuota sobre la red aleatoria, (b) atribución con signo a log p(ŷ), (c) atribución con signo en la frontera disputada, con IC por bootstrap de pozos; figura 2 agrega la red aleatoria y pasa a masa por desfase + masa acumulada (h80); figura 4 marca la curva con **mayor atribución con signo a favor de la decisión** (no la mayor \|A\|) | después del control 5 | la cuota sin signo no pasó la prueba de cordura |
| — | 2026-11-29 | **Desviación de entorno**: se agotaron los créditos de GPU y se perdió la memoria antes del 8a. El arranque y los bloques 1–7 se repitieron en otra cuenta de Google (juanjomorales2684) sobre una **copia mínima de la carpeta verificada por huellas** (sin curado, consolidado ni sellado), con resultados idénticos; 8a–8c se corrieron allí y los productos, la `mlflow.db`, los artefactos y el notebook se devolvieron a la carpeta del custodio con un zip verificado por huellas (44 archivos comprobados en la cuenta principal) | antes del 8a | sin GPU no se podía reconstruir la memoria; el permiso compartido de Drive no se propagó al contenido |

## Plan de bloques (ejecutado)
1. Arquitectura, carga de los `.pt`, reproducción (control 1); verificación de solo lectura de las huellas de la Etapa 6 (inconsistencia 1); ausencia por curva en los pliegues 1–4 (lista de G4).
2. Ventanas e IG: funciones; controles 2, 4 y 6; elección de m en los pliegues 1–4 (control 3). 2b: diagnóstico de velocidad (solo mide; no hace falta re-ejecutarlo).
3. Muestras e IG en el pliegue 0 (`cnn_s0`, `s1`, `s2`, `cnn_r1_s0`); f(x₀); caché.
4. Oclusión por curva y contrastes declarados (control 7).
5. 5a agregación sin etiqueta; 5a-bis filas nulas y cuota condicionada; 5b carbón, clase real, acierto/error y control 8.
6. Cordura: aleatorización en cascada (control 5); 6b diagnóstico; 6c referencia aleatoria (E7).
7. Figuras (E8).
8. 8a productos y `config_saliencia.json`; 8b MLflow `saliencia` y copia de artefactos a Drive (inconsistencia 6); 8c control 9 y cierre de OE4.
9. Cierre de la Etapa 8: pendiente (sesión siguiente).

Celdas de la 8.4 en el notebook (primera línea): `from acceso_datos import file_sha256` (1), `import time` (2), `def time_ig_sal(…)` (2b), `from metricas import NAMES` (3), `from metricas import well_scores, …` (4), `from metricas import mean_ci` (5a), `# filas sin ninguna curva…` (5a-bis), `y0_sal = y_all[val_idx]…` (5b), `vp6_sal = …` (6), `# diagnostico posterior…` (6b), `# E7 (posterior al control 5)…` (6c), `import matplotlib.pyplot as plt` (7), `from metricas import json_safe` (8a), `import shutil, mlflow` (8b, **no re-ejecutar**), `from revision_notebooks import scan_notebook` (8c). Nombres nuevos con sufijo `_sal` / prefijo `SAL_` (verificados automáticamente contra el notebook desde el bloque 2; única excepción deliberada: reasignación temporal de `y_all` en el control 8, restituida).

## Resultados

Todos los bloques con teoría previa (intuición, ejemplo de 5 datos, esquema) y probados antes con datos sintéticos (PyTorch en CPU, copias exactas de `DilatedCNN` y `PointCNN`, `metricas.py` y matriz del repositorio; MLflow 3.18 contra una copia de la `mlflow.db` real), con controles negativos.

### Bloque 1 — carga y reproducción
- **Control 1 cumplido** (GPU, 2026-11-28, 2026-11-29 y de nuevo en la cuenta juanjomorales2684): `cnn_s0`, `cnn_s1`, `cnn_s2` (103,436 parámetros) y `cnn_r1_s0` (37,900): huella = registro, clases = `CODES`, `n_in` = 43, carga estricta, `y_pred` idéntico y **máx. \|Δp\| = 0.0** (`cuda`).
- Etapa 6: huellas = `cierre_etapa6.json`.
- Ausencia en los pliegues 1–4 (%): `GR` 0.0, `RHOB` 14.2, `NPHI` 35.0, `DTC` 6.0, `DRHO` 16.7, `RSHA` 54.1, `RMED` 4.5, `RDEP` 1.1, `RMIC` 84.9, `RXO` 80.4, `PEF` 39.9, `SP` 29.4, `SGR` 93.5, `DTS` 80.4. Oclusión en distribución: `RHOB`, `NPHI`, `DRHO`, `RSHA`, `RMIC`, `RXO`, `PEF`, `SP`, `SGR`, `DTS`; extrapolación: `GR`, `DTC`, `RMED`, `RDEP`.

### Bloque 2 — ventanas, IG y m
- **Controles 2, 4 y 6 cumplidos**: ventana = sub-tramo (máx. 7.1e-15 / 0.0 en 497 filas, 218 con relleno, 116 de sub-tramos cortos); lineal exacto (0.0); CNN1 0 en h ≠ 0.
- **Control 3 no cumplido al 1%** (E1): m = 16 / 32 / 64 / 128 → P99 1.16e-1 / 6.25e-2 / 2.75e-2 / 1.34e-2. **M_SAL = 128**. 2b: determinista = rápido (dif. 0.0), 2.3 frente a 2.2 s.

### Bloque 3 — muestras e IG en el pliegue 0
- Muestras: a 4,000; b 2,000; c 300; unión 6,299; frontera en la unión 5,087; carbón 699 (12 pozos). **E4: 0 filas distintas.**
- Completitud (P50 / P99 / máx.): `s0_logp` 1.2e-3 / 1.28e-2 / 2.96e-2; frontera 1.7e-3 / 2.19e-2 / 4.49e-2; **carbón 3.4e-3 / 8.91e-2 / 1.95e-1**; s1 1.9e-2 (P99); s2 1.8e-2; CNN1 2.2e-2. Tiempo total ~13 min.
- **f(x₀)** (roca mediana con indicadores reales): decide Shale (3,116) o SsSh (884); coincide con ŷ en el **17%** de las filas con ŷ ≠ Shale → **sin alarma de atajo; P12 cumple**. Caché `cache_ig.npz` `97c4f393` (idéntica en la repetición).

### Bloque 4 — oclusión "no corrida" (control 7 cumplido; 11 s)

| curva | en distribución | filas con curva | cambio de argmax | Δ log p | Δ principal |
|---|---|---|---|---|---|
| `GR` | no | 0.998 | 0.238 | −0.374 | −0.228 |
| `RHOB` | sí | 0.920 | 0.179 | −0.177 | −0.118 |
| `NPHI` | sí | 0.742 | 0.194 | −0.234 | −0.192 |
| `DTC` | no | 0.981 | 0.169 | −0.172 | −0.207 |
| `DRHO` | sí | 0.879 | 0.106 | −0.025 | −0.014 |
| `RSHA` | sí | 0.572 | 0.080 | −0.020 | +0.023 |
| `RMED` | no | 0.993 | 0.180 | −0.159 | −0.149 |
| `RDEP` | no | 0.996 | 0.159 | −0.086 | −0.083 |
| `RMIC` | sí | 0.138 | 0.108 | −0.036 | −0.016 |
| `RXO` | sí | 0.378 | 0.125 | −0.170 | −0.050 |
| `PEF` | sí | 0.724 | 0.102 | −0.089 | −0.028 |
| `SP` | sí | 0.655 | 0.086 | −0.035 | +0.021 |
| `DTS` | sí | 0.189 | 0.072 | −0.025 | −0.005 |

- **Contrastes declarados**: **`PEF` D = −0.042 [−0.076, −0.004], real; Bonferroni [−0.081, +0.001], no robusto**; 19 pozos; ocluida gana en 5 / original en 14. **`NPHI` D = −0.246 [−0.345, −0.146], real y robusto** (Bonferroni [−0.358, −0.134]); 20 pozos; 4 / 16. Caché `cache_oclusion.npz` `e0e68e0b` (idéntica en la repetición).

### Bloque 5 — agregación (control 8 cumplido)
- Global (muestra a, cuota sin signo / con signo / si presente): `GR` 0.245 / +0.274 / 0.245; `DTC` 0.156 / +0.238 / 0.159; `RHOB` 0.150 / −0.065 / 0.159; `RDEP` 0.103 / +0.138 / 0.103; `RMED` 0.079 / +0.094; `NPHI` 0.071 / +0.185 / 0.089; `DRHO` 0.064 / +0.029; `PEF` 0.039; `SP`, `RMIC`, `DTS`, `RXO`, `RSHA` ≈ 0.02 (si presentes: `RXO` 0.080, `RMIC` 0.065, `DTS` 0.056). `DRHO` + `SP` = 0.085: sin alarma.
- Frontera (cuota toda / disputada; signo en la disputada, + hacia Shale): `GR` 0.251 / 0.173 (+0.09); `DTC` 0.166 / 0.146; `RDEP` 0.127 / 0.142 (−0.60); `RHOB` 0.118 / 0.158 (+0.66); `RMED` 0.079 / 0.108 (−0.89); `PEF` (−0.24); `NPHI` 0.051.
- Perfil (muestra a): \|h\| ≤ 1 0.334, 2–8 0.235, 9–25 0.121, 26–169 0.310; h80 = 41 filas; cerca de contactos fuera de 8 = 0.474 frente a 0.423 lejos.
- Sin `PEF`: `GR` sube 0.25 → 0.33, `RHOB` y `NPHI` bajan.
- `30/3-3`: L1 en el puesto 15/20; suite atípica (`NPHI` presente 18% frente a 80%; `RSHA`, `RXO`, `SP` ~97%), cuota mayor en `RHOB` (0.18) y `DTC` (0.18), y la oclusión de `DRHO` cambia el 38% de sus filas (global ~11%). 13 filas sin ninguna curva.
- Semillas: ρ mediana por clase s1 0.929, s2 0.898; CNN1 0.912 (no informativa por E7).
- Carbón (699 filas, 44 decididas Coal; destino Ss 49%, Sh 34%): en las decididas otra, f(x₀) = −6.39, Σ S = +3.90, f(x) = −2.49; empujan hacia Coal `RHOB` (+2.33, positiva en 87%) y `RMED` (+2.06, 94%); `RDEP` positiva en 62.4%; `GR` resta (−1.25).
- Acierto frente a error: en errores menos `GR` (0.21 frente a 0.25) y más `RDEP`, `RMED`, `NPHI`, `PEF`.

### Bloque 6 — cordura (control 5: reportado; P11 falla)
- Spearman por fila sobre 13 curvas: cabeza 0.831 … proyección 0.717.
- Diagnóstico (6b, E7): solo curvas presentes (mediana 9 por fila) 0.559 (cabeza) → 0.249 (completa); **con signo −0.37 a −0.54** tras aleatorizar la cabeza (el signo depende de lo aprendido); parecido con \|entrada\|: original 0.455, aleatorias 0.43–0.58; la red aleatoria no decide la clase original (0–19%).
- Referencia aleatoria (6c): perfil original \|h\| ≤ 1 0.334 frente a 0.073 aleatoria; 26–169 0.310 frente a 0.556; h80 41 frente a 65.

### Bloque 7 — figuras (E8)
- `etapa8_4_curvas.png` (`2114ffec`), `etapa8_4_perfil.png` (`4e8a94e7`), `etapa8_4_oclusion.png` (`b6084139`), `etapa8_4_pozo_30-3-3.png` (`f095c8dc`); huellas idénticas en la repetición en otra cuenta. Paleta validada (8 tonos categóricos; gris neutro de referencia siempre punteado y nombrado).
- **Exceso de cuota con IC 95% por pozos** (entrenada − aleatoria): `GR` +0.141 [0.115, 0.166], `DTC` +0.094 [0.072, 0.116], `RHOB` +0.077 [0.059, 0.096]; `RDEP` −0.015 [−0.031, 0.001]; el resto negativo con IC que excluye 0: `RXO` −0.006, `RMIC` −0.015, `NPHI` −0.019, `DTS` −0.022, `RMED` −0.031, `RSHA` −0.039, `PEF` −0.051, `SP` −0.053, `DRHO` −0.062.
- **Frontera disputada** (17 pozos, 1,146 filas; atribución a z_Sh − z_SsSh): IC que excluye 0 solo en `RHOB` +0.664 [0.102, 1.109] (hacia Sh), `RMED` −0.889 [−1.237, −0.598], `RDEP` −0.603 [−1.110, −0.075] y `PEF` −0.240 [−0.536, −0.020] (hacia SsSh); `GR` +0.090 [−0.599, 0.745] y `DTC` +0.083 [−0.459, 0.731] cruzan 0.
- Perfil: masa a ≤ 8 filas ~0.55–0.59 (cerca y lejos) frente a ~0.25 en la red aleatoria; h80 cerca 43, lejos 41, aleatoria 65; los picos en ±32, ±42 y ±64 aparecen también en la red aleatoria (retícula de las dilataciones).
- `30/3-3` (sin etiqueta): decididas Ss 2,996, SsSh 7,476, Sh 10,649 filas (Marl 3, Ls 16, Tuf 19, Coal 4); `NPHI` solo por debajo de ~2,800 m; `DRHO` muy ruidosa entre ~300 y ~1,000 m, donde la decisión la sostiene `DTC`; las filas sin curvas están en el tope del pozo; un tramo de `RHOB` muy baja hacia 750–870 m decidido Ss.

### Bloque 8 — productos, MLflow y cierre
- **8a**: 16 productos nuevos + `config_saliencia.json` (`cbc93387`) con controles, predicciones (estados calculados), enmiendas, huellas de entradas, cachés y figuras. Productos: `carbon.csv` `af668129`, `contrastes_oclusion.json` `93685d3d`, `cordura.json` `690df904`, `cuotas.csv` `520348b2` (formato largo, 11 cortes), `distancia_pozos.csv` `0a41503a`, `etiqueta_agregada.csv` `527d6892`, `frontera.csv` `2db2d208`, `ig_muestra.parquet` `a85359db` (sin carbón), `oclusion.csv` `1694456b`, `perfil_bandas.csv` `dc769c67`, `perfil_vertical.csv` `3f8a8b10`, `pozo_30-3-3.csv` `11c12456`, `reproduccion.json` `d9789681`, `semillas.csv` `0a13297e`, `mlflow_run_ids.json` `a52bb1fa`.
- **8b**: corrida `saliencia` `4ad070436dd742aa8e097d4ffa7a806b` (60 métricas `analisis_`, 14 parámetros, etiquetas con huellas de origen, `ejecucion` = copia verificada en otra cuenta); guardia contra una segunda corrida; artefactos (sin cachés) copiados a `paralelo/mlflow/artefactos/etapa8/4ad070436dd742aa8e097d4ffa7a806b/` (20 archivos); `mlflow.db` copiada a Drive.
- **8c (control 9)**: 16/16 `True` (`scan_notebook`, 14 celdas de la 8.4 guardadas y sin prueba, prueba sin usar con 5 ensayos, `equipo/` con 7 archivos y huellas del manifiesto, Etapa 7, OE1, OE2 y OE3 intactos, entradas intactas, cachés y figuras = config, MLflow una vez, artefactos y base en Drive, sin prueba en memoria). La primera ejecución dio `False` en el conteo de celdas por una celda de código vacía en la 8.4; se borró y se repitió.
- Devolución a la carpeta del custodio: zip con 38 archivos y `huellas.json`, verificado en la laptop y, tras subirlo, en la cuenta principal (44 archivos comprobados, incluidos cachés y figuras ya presentes; ninguno falla). La `mlflow.db` devuelta conserva las 103 corridas previas y agrega solo `saliencia`; el notebook devuelto conserva las 360 celdas previas idénticas y agrega 8a, 8b y 8c.

## Lectura final (descriptiva; ningún hallazgo cambia el flujo)
1. **La prueba de cordura cambió la lectura de "qué curvas pesan"**: la cuota sin signo de IG es en parte magnitud de la entrada y ceros compartidos (una red aleatoria reproduce la mitad del orden). Pasan la prueba: el **signo**, el **exceso sobre la red aleatoria** y la **oclusión**.
2. **Lo que la red aprendió a realzar es la tríada `GR`–`DTC`–`RHOB`** (arcilla, velocidad acústica, densidad), y aprendió a **bajar el peso de `DRHO`, `SP`, `PEF` y `RSHA`** frente a lo que daría la sola entrada: no hay atajo por calidad del pozo ni por deriva.
3. **`NPHI` y `RDEP` pesan por dirección, no por tamaño**: sin exceso, pero con atribución con signo alta y a favor de la decisión (+0.185 y +0.138).
4. **La frontera SsSh/Sh disputada no la decide la tríada**: la deciden la resistividad (`RMED`, `RDEP`) y `PEF` hacia arenisca arcillosa contra la densidad (`RHOB`) hacia lutita; `GR` y `DTC` cambian de signo entre pozos. Interpretación física (fluido en los poros, cementación): hipótesis.
5. **`NPHI`**: declararla no corrida cuesta 0.25; el efecto es sobre todo **el cambio al régimen "sin `NPHI`"** aprendido del indicador. La red depende de qué curvas se corrieron (señal para el monitoreo de la Etapa 9).
6. **`PEF`**: su información explica ~0.04 de la brecha de −0.18 vista en OE2; el resto es composición de los tramos sin `PEF`.
7. **Contexto vertical**: el entrenamiento concentró la atribución cerca de la fila (57% a ≤ 8 filas frente a 25% en la red aleatoria; h80 41 frente a 65). La masa lejana restante es en buena parte la retícula de la arquitectura. Coherente con un aporte de contexto pequeño y local (+0.033).
8. **Carbón**: la red ve la evidencia física (`RHOB` baja, `RMED` alta) pero no alcanza a vencer el sesgo de partida contra la clase rara (−6.4 + 3.9); respalda, sin probarla, la hipótesis α = 0.5 + corrección por prior.
9. **`30/3-3`**: reparto típico pero suite atípica y dependencia de `DRHO`/`RHOB`; hipótesis no verificadas: densidad degradada o derrumbes en el tramo superior (`CALI` no es entrada del modelo).
10. Descriptivo, sin IC: ocluir `SP` y `RSHA` mejora la métrica (+0.02 cada una); hipótesis para discutir con el equipo.

## Errores de Claude registrados
- Bloque 1: cuatro nombres temporales de nivel superior (`run`, `check`, `logits`, `prob`) ya existían en el notebook. Sin consecuencia; desde el bloque 2 los nombres se verifican automáticamente.
- La celda 2b se entregó con `torch.cuda.synchronize()` sin prever una sesión en CPU (falló); se repitió con GPU.
- Bloque 5a: no se anticiparon filas sin ninguna curva en la ventana (cuota 0/0): NaN en la cuota de `30/3-3` y en el perfil de CNN1, y sesgo leve en la mediana de h80 por fila; corregido en 5a-bis.
- **Diseño del control 5**: la Spearman sobre 13 curvas incluía ceros compartidos (curvas ausentes) que inflan la concordancia; detectado al diagnosticar el fallo de P11 (6b).
- P10 se prerregistró sobre cuotas sin signo con ceros compartidos: no distingue concordancia aprendida de concordancia por entrada.
- Celda temporal de diagnóstico del control 9 con la variable `s` de nivel superior (sin consecuencia; celda borrada).
- Conteo esperado de 45 archivos en la verificación de la devolución (eran 44).

## Bibliografía
- Montavon, G., Samek, W. & Müller, K.-R. (2018). Methods for interpreting and understanding deep neural networks. *Digital Signal Processing* 73, 1–15. DOI 10.1016/j.dsp.2017.10.011 (verificado).
- Samek, W., Montavon, G., Lapuschkin, S., Anders, C. J. & Müller, K.-R. (2021). Explaining deep neural networks and beyond: a review of methods and applications. *Proceedings of the IEEE* 109(3), 247–278. DOI 10.1109/JPROC.2021.3060483 (verificado).
- Theissler, A., Spinnato, F., Schlegel, U. & Guidotti, R. (2022). Explainable AI for time series classification: a review, taxonomy and research directions. *IEEE Access* 10, 100700–100724. DOI 10.1109/ACCESS.2022.3207765 (verificado).
- Lin, X. & Yin, S. (2023). Lithology identification based on interpretability integration learning. *Earth Science Informatics* 16, 2211–2222. DOI 10.1007/s12145-023-01024-5 (verificado; pertinencia baja: tabular, sin contexto vertical).
- Fuentes canónicas de congreso (fuera de Q2; no verificadas en esta sesión): Sundararajan, Taly & Yan (2017, ICML), gradientes integrados y completitud; Adebayo et al. (2018, NeurIPS), pruebas de cordura; Zeiler & Fergus (2014, ECCV), oclusión; Luo et al. (2016, NeurIPS), campo receptivo efectivo (citado por el curso, 3.2).
- Shumway & Stoffer, §4.6, §4.8 (ec. 4.112), §7.7.
