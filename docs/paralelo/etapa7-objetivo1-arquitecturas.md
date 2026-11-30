# Etapa 7, objetivo 1 — Implementar y entrenar al menos dos arquitecturas candidatas (trabajo paralelo)

Estado: **CERRADO** (sesión 26, 2026-11-21). Trabajo paralelo, no oficial (reglas de la sesión 18). Productos en `paralelo/etapa7/`; MLflow propio, experimento `paralelo-etapa7`, `oficial = false`. Nada se escribió en `equipo/`; no se usó `evaluate_test` ni se predijeron los pozos de prueba.

## Revisión inicial (sesión 26)

- Hoja de ruta: el objetivo aporta "modelos entrenados y versionados, con sus configuraciones registradas" y la parte del registro de experimentos de esas corridas. Penalización entre clases en la pérdida = objetivo 2; búsqueda de hiperparámetros = objetivo 3; contrastes contra las referencias, ganancia por estrato y filas de `tabla_comparativa.csv` = objetivo 4; suavizado, calibración y regla de costo mínimo = Etapa 8 (aquí, decisión por argmax).
- Repositorios clonados: curso `EAFIT-IA/si7011-DeepLearning` sin cambios (`6ebcff2`, 2026-10-27); equipo `juanjo2684/force2020-litofacies` sin cambios (`58c34af`; ramas `main` y `etapa4-completa`): sin Etapa 6 ni 7 oficiales, sin rama paralela, sin `mlflow` en `requirements.txt`.
- Notebook: sección 7 solo con encabezados; el encabezado de la 7.1 estaba copiado del 6.4 (texto de desbalance).
- BiLSTM en la bitácora: sesión 21 = recomendación ("no decisión"); sesión 23 = condición de equivalencia (si hay recurrente, empaquetada) verificada con pesos aleatorios. No estaba registrada como decisión → D1 abajo.
- Curso: campo receptivo (S03, 3.2); LSTM apilada con dropout entre capas y recorte de gradiente 1.0 (5.2–5.3); empaquetado y máscaras (5.4); bidireccional "lee toda la entrada" (diapositivas S05); Adam/AdamW, lote, warmup (2.2); parada temprana con `patience` y mejor estado (2.3); residuales y normalización por capa (2.4); Optuna y MLflow (2.5); checkpoint con contrato (2.6); transformador con posición absoluta aprendida y costo O(T²) (S06); pérdida inicial ≈ ln C como diagnóstico (S02). **La dilatación no aparece en el curso.** Estadística y Sistemas de Aprendizaje Automático sin material pertinente.

## Decisiones (aprobadas por Juan José el 2026-11-21)

| # | decisión | valor | criterio |
|---|---|---|---|
| D1 | arquitectura recurrente | **LSTM bidireccional empaquetada, predicha sobre el sub-tramo completo** | atiende el hallazgo W = 563 sin usar 563 como parámetro (contexto no limitado a una ventana fija); equivalencia empaquetada verificada en la sesión 23 |
| D2 | segunda arquitectura | **CNN 1-D dilatada con máscara por capa**, r = 339 = W_ref, m = 169 = (r − 1)/2 | equivalencia exacta recortes = sub-tramo completo (sesión 23); r no puede subir a 563 sin rehacer márgenes y sin usar 563 como parámetro (la recomendación de la sesión 21 de r ≥ 563 por dilatación queda superada) |
| D3 | transformador | fuera de este objetivo | sub-tramos de hasta 23,592 filas (atención completa ~2.2 GB por cabeza y capa); el curso solo trae posición absoluta, prohibida por la regla de la sesión 23; la hoja de ruta pide "al menos dos" |
| D4 | lectura de "α único hiperparámetro de la Etapa 7" (sesión 25) | literal: tamaño, optimización y parada quedan fijos aquí; el objetivo 3 solo elige α ∈ {0, 0.5} (más sensibilidades 231/471 reportadas sin reselección) | 20 pozos de validación; búsqueda mínima |
| D5 | umbral de alarma de fuga | **principal en el pliegue 0 > −0.35** | el −0.45 de la sesión 18 era para validación cruzada; el pliegue 0 es ~0.10–0.15 más fácil (constante −1.22 → −1.07; logística −0.92 → −0.82); el mejor de la competencia (−0.47/−0.53, por filas, otros pozos) trasladado al pliegue 0 ≈ −0.37/−0.32 |
| D6 | contrastes pareados | declarados aquí, ejecutados en el objetivo 4 sobre los modelos finales: BiLSTM − logística, CNN − logística, BiLSTM − constante, CNN − constante (pliegue 0, por pozo) | el objetivo 1 reporta `evaluate` descriptivo, sin contrastes |

## Prerregistro (escrito antes de ejecutar código; no se modifica después)

### Datos y frontera
- Se parte de las celdas 1–4 de la 6.1, 1–2 de la 6.2 y 1–3 de la 6.4 (`pool`, `F`, `y_all`, `segs`, `val_segs`, `in_train`, `in_val`, `ref_arr`, `wds`, `weighted_ce`, `K_NORM`). Ninguna celda lee el curado, el consolidado ni el sellado; ninguna carga nueva con etiqueta (las únicas cargas nuevas: `load_split(["fold0"], labels=False)` para conciliar claves y `paralelo/etapa5/oof_logreg.parquet`).
- Entrenamiento solo con `wds[0.0]` (5,563 entradas de los pliegues 1–4, 677 × 43). La etiqueta del pliegue 0 (presente en `y_all` y `pool`) se usa solo en la pérdida de parada temprana y en `evaluate`. Sin pasos hacia adelante sobre la prueba.
- Nombres del notebook que no se reutilizan: `C`, `w`, `tab`, `tr`, `d`, `k`, `short`, `cnt`, `h`, `s`, `e`, `g`, `G`, `X`, `seg`, `lo`, `hi`, `mc`, `wmc`, `wds`, `res`, `loader`, `cnn`, `lstm`, `pred`, `rep`, `DIL`.
- Nada de lo observado mueve W, L, S, m, G_max ni la representación; 563 no entra en ningún parámetro.

### Arquitecturas (fijas)
- **CNN**: proyección 1×1 43→64 (salida × máscara); 8 bloques residuales pre-norma con kernel 3 y dilataciones (1, 2, 4, 8, 16, 32, 64, 42): h ← (h + Dropout(ReLU(Conv(LN(h) × m)))) × m, con normalización por capa por posición (no mezcla filas); cabeza 1×1 64→12. Dropout 0.1. ≈ 103 k parámetros. r = 339.
- **BiLSTM**: `nn.LSTM(43, 64, num_layers=2, bidirectional=True, dropout=0.2, batch_first=True)` con `pack_padded_sequence` (largo real) y cabeza lineal 128→12. ≈ 157 k parámetros.
- Sin normalización por lote; inicialización por defecto de PyTorch.

### Entrenamiento (fijo)
- Pérdida: `weighted_ce` con α = 0 (contrato de la sesión 25: `reduction = "none"`, K constante, nunca `CrossEntropyLoss(weight=...)`).
- AdamW, lr 1e-3, weight_decay 1e-2; lote de 32 entradas barajadas (generador con la semilla); recorte de gradiente a norma 1.0; hasta 60 épocas; tasa constante.
- **Parada temprana**: pérdida del pliegue 0 con un voto por pozo (entropía cruzada sin pesos de clase; peso por fila 1/(20·n_pozo)), paciencia 8, se restaura el mejor estado. La principal del pliegue 0 se registra por época pero no decide.
- Semillas 0, 1, 2. **Candidato = semilla 0, fijado antes de correr**; las semillas 1–2 solo miden variabilidad (no se elige la mejor).
- Checkpoint en Drive en cada época (`paralelo/etapa7/ckpt/`).

### Predicción del pliegue 0
- `eval()`, `no_grad`, los 47 sub-tramos completos con el canal de fila real; decisión por argmax.
- **Regla BiLSTM (sin etiqueta)**: se compara la predicción por sub-tramo completo con la predicción en mosaico (núcleos de 339 con márgenes de 169, como en entrenamiento, cada fila una vez). Si la concordancia de argmax es ≥ 0.98, la oficial es la del sub-tramo completo; si no, la oficial es la de mosaico y la completa queda como sensibilidad.

### Controles de aceptación
1. Frontera: el entrenamiento solo lee entradas de los pliegues 1–4; las filas del pliegue 0 solo en predicción; sin prueba.
2. Pérdida: época con logits nulos = ln 12 (entrenamiento y pliegue 0); pérdida inicial con pesos aleatorios en ln 12 ± 0.15.
3. Equivalencia con el modelo entrenado: CNN recortes = sub-tramo completo con dif. máx. < 1e-10 en float64; BiLSTM empaquetada = secuencia sola con dif. máx. < 1e-6; concordancia de la regla de mosaico reportada.
4. Cada fila del pliegue 0 predicha exactamente una vez; claves (`WELL`, `DEPTH_MD`) y estratos iguales a `load_split(["fold0"], labels=False)` y a `strata`.
5. `evaluate` sobre la misma tabla reproduce −1.0718 (constante) y −0.8201 (logística) desde `oof_logreg.parquet` (`206eeefe`).
6. Recargar el checkpoint da predicciones idénticas; huella sha256 de los pesos registrada.
7. Cierre: `scan_notebook` limpio después de `# 5.`, `registro_ensayo.json` con 5 entradas y sin `registro_prueba.json`, `equipo/` con los mismos 7 archivos, `tabla_comparativa.csv` intacta (`a0c92481`), huellas de la Etapa 6 intactas.

### Predicciones numéricas (antes de correr; confianza baja)

| magnitud | predicción |
|---|---|
| CNN, principal pliegue 0 (semilla 0) | −0.74, rango [−0.86, −0.62] |
| BiLSTM, principal pliegue 0 (semilla 0) | −0.72, rango [−0.85, −0.60] |
| exactitud / F1 macro (pliegue 0) | 0.70–0.78 / 0.25–0.38 |
| dispersión de la principal entre semillas (máx − mín) | ≤ 0.06 |
| mejor época | entre 5 y 30 |
| concordancia sub-tramo completo frente a mosaico (BiLSTM) | ≥ 0.97 |

Justificación: el 60.5% del error de la logística está en el continuo Ss–SsSh–Sh y el 44% a ≤ 8 filas de un contacto, donde el contexto ayuda; el HMM mostró que la persistencia sola no mejora; ganancia esperada modesta frente a la logística (−0.8201).

### Reglas de lectura
- **Alarma de fuga**: principal del pliegue 0 > −0.35 en cualquier corrida → se detiene y se busca fuga antes de seguir.
- Si `borde` o `sin_ventana` salen mejor que `interior` (en las referencias el borde es 0.29 peor), se revisa primero el atajo de posición.
- Halite, Anhydrite y `SGR` no juzgables en el pliegue 0 (límite declarado). La cifra del pliegue 0 tras la parada temprana es algo optimista (declarado).
- Cualquier cambio de arquitectura o de entrenamiento después de ver el pliegue 0 se marca "posterior al prerregistro".

### Productos y MLflow
- `paralelo/etapa7/`: checkpoint `.pt` por corrida con contrato (arquitectura, configuración, canales, huellas de `representacion.json`, `bordes.json`, `desbalance.json`, mejor época, semilla, α) y su sha256; predicciones del pliegue 0 (`WELL`, `DEPTH_MD`, `stratum`, `y_pred`, 12 probabilidades) con huella; `config.json`.
- MLflow `paralelo-etapa7`: una corrida madre por arquitectura con 3 hijas (semillas); tags `oficial = false`, huellas de partición, archivo de trabajo, productos de la Etapa 6, notebook y `pesos_sha256`; parámetros = configuración; métricas por época y `mlflow_scalars(evaluate)`; `evaluate_pliegue0.json` como artefacto.
- Cómputo: GPU T4 de Colab; estimación no verificada < 1.5 h para 6 corridas; sin AWS.

## Desviaciones (registradas después del prerregistro)

| # | desviación | momento | motivo |
|---|---|---|---|
| D7 | cabeza de salida inicializada con pesos × 0.1 y sesgo 0 en las dos arquitecturas (`make_cnn`, `make_bilstm`) | **antes de cualquier entrenamiento y de ver el pliegue 0** (bloque 2) | control 2 fallido con la inicialización por defecto: pérdida inicial de la CNN 3.2497 frente a ln 12 = 2.4849 (desv. de logits 1.15); con la cabeza escalada 2.4893 (desv. 0.112). Diagnóstico del curso (S02): pérdida inicial ≈ ln C. Ejecutada por Juan José tras proponerla; aprobada. |
| — | sensibilidad descriptiva del mosaico de la BiLSTM evaluada con la etiqueta del pliegue 0 | después de aplicar la regla (que eligió "completo") | **no prerregistrada**; no cambia la modalidad elegida; se reporta como lectura del efecto del contexto largo |

## Resultados

### Bloque 1 — arnés de validación (celda 1 de la 7.1)
- GPU Tesla T4.
- Control 4: 234,596 filas del pliegue 0 en 47 sub-tramos; concatenación de sub-tramos = filas del pliegue 0; claves y estratos = `load_split(["fold0"], labels=False)` y `strata`; sin etiqueta en la carga.
- Pesos de validación: 20 pozos, cada uno suma 1/20.
- Control 2 (pliegue 0): logits nulos → 2.484907 = ln 12.
- Control 5: `oof_logreg.parquet` `206eeefe`, claves = `pool`; `evaluate` reproduce constante −1.0718 y logística −0.8201.

### Bloque 2 — bucle de entrenamiento y CNN (celdas 2 y 2b)
- Entradas de entrenamiento en GPU: (5563, 677, 43), 0.65 GB; largos reales 3–677 (el sub-tramo de 3 filas es el más corto de la Etapa 2).
- Campo receptivo medido por gradiente (método del notebook 3.2): 339 filas, de −169 a +169 = 1 + 2·Σ dilataciones.
- Control 3 (CNN, pesos iniciales con normalización aleatoria, float64): dif. máx. 0.0 en las 5,563 entradas. Negativo sin máscara tras la normalización: difieren 345 entradas, todas con relleno (495 con relleno), 0 sin relleno.
- Parámetros CNN: 103,436.
- Control 2 (CNN): falló con la inicialización por defecto (3.2497); cumplido con D7 (2.4893).

### Bloque 3 — BiLSTM (celda 3)
- Parámetros BiLSTM: 156,684.
- Control 3 (pesos iniciales, CPU, float64): empaquetada = secuencia sola, dif. máx. 2.4e-17 en las 495 entradas con relleno; negativo sin empaquetar: 495 de 495.
- Control 2 (BiLSTM, con D7): 2.4835.
- Tiempos medidos: CNN ~11 s por época estimados (4.4 s reales); BiLSTM ~20 s de entrenamiento + 10 s de predicción del pliegue 0 por época (~22 s reales). Sin AWS.

### Bloque 4 — CNN, 3 semillas (celda 4)
- Control 1: todas las entradas empiezan en los pliegues 1–4; ninguna en el pliegue 0.
- cnn_s0: mejor época 3 de 11, principal −0.6366, pesos `4d133cc7`; cnn_s1: 2 de 10, −0.6762, `61f8dc77`; cnn_s2: 3 de 11, −0.6264, `d26d339e`. ~0.8 min por semilla.
- Control 6: recarga desde Drive = predicciones idénticas (dif. 0.0) en las tres.
- Control 3 (CNN entrenada, semilla 0, float64): dif. máx. 0.0.
- Hallazgo: la pérdida de entrenamiento sigue bajando (0.99 → 0.45) mientras la del pliegue 0 sube desde la época 3; la red se especializa en los pozos de entrenamiento muy pronto (coherente con C en el borde inferior de la rejilla de la logística). No se cambia nada (D4); la principal por época oscila ~0.05 dentro de una corrida, como entre semillas.

### Bloque 5 — BiLSTM, 3 semillas, y regla del mosaico (celda 5)
- bilstm_s0: mejor época 6 de 14, principal −0.6921, pesos `7f16185a`; bilstm_s1: 5 de 13, −0.6508, `9ba269a0`; bilstm_s2: 3 de 11, −0.6998, `bb871940`. ~4–5 min por semilla. Control 6: 0.0 en las tres.
- Mosaico: 715 núcleos; todas las filas del pliegue 0 cubiertas, ninguna fuera; márgenes dentro del sub-tramo. Control positivo (CNN: mosaico = completo): 0.0.
- Concordancia completo/mosaico: s0 0.9855 (sub-tramos > 677 filas 0.9853; borde 0.9957, interior 0.9848, sin ventana 1.0; dif. media de probabilidad 0.0021); s1 0.9859; s2 0.9977. **Regla prerregistrada (s0 ≥ 0.98): sub-tramo completo.**

### Bloque 6 — evaluación del pliegue 0 (celda 6)
- Control 4: predicciones guardadas de las 6 corridas con claves = pliegue 0 (234,596 filas).
- Control 3 (BiLSTM entrenada, semilla 0, CPU float64): dif. máx. 2.7e-14.

| modelo | principal [IC 95%] | F1 macro | exact. bal. | exactitud | interior | borde | sin ventana |
|---|---|---|---|---|---|---|---|
| cnn_s0 (candidata) | −0.6366 [−0.730, −0.547] | 0.339 | 0.311 | 0.755 | −0.607 | −0.998 | −0.842 |
| cnn_s1 | −0.6762 [−0.820, −0.556] | 0.291 | 0.270 | 0.757 | −0.647 | −1.080 | −0.899 |
| cnn_s2 | −0.6264 [−0.745, −0.526] | 0.342 | 0.321 | 0.769 | −0.597 | −1.051 | −0.857 |
| bilstm_s0 (candidata) | −0.6921 [−0.836, −0.570] | 0.296 | 0.288 | 0.758 | −0.662 | −1.030 | −0.872 |
| bilstm_s1 | −0.6508 [−0.781, −0.537] | 0.293 | 0.285 | 0.771 | −0.621 | −1.123 | −0.892 |
| bilstm_s2 | −0.6998 [−0.870, −0.570] | 0.284 | 0.280 | 0.752 | −0.673 | −1.140 | −0.871 |
| bilstm_s0, mosaico (sensibilidad) | −0.6999 [−0.838, −0.577] | 0.295 | 0.287 | 0.755 | −0.670 | −1.034 | −0.872 |
| logística | −0.8201 [−1.018, −0.652] | 0.258 | 0.236 | 0.741 | −0.794 | −1.091 | −0.949 |
| constante | −1.0718 [−1.290, −0.888] | 0.088 | 0.111 | 0.659 | −1.056 | −1.267 | −1.550 |

- Alarma (> −0.35): no. Atajo de posición: en ninguna corrida `borde` o `sin_ventana` es mejor que `interior`.
- Semillas: CNN media −0.6464, rango 0.0499; BiLSTM media −0.6809, rango 0.0489.
- Exhaustividad por clase (s0): Sandstone CNN 0.658 / BiLSTM 0.661 / logística 0.518; Sandstone/Shale 0.343 / 0.161 / 0.025; Shale 0.903 / 0.922 / 0.982; Marl 0.158 / 0.180 / 0.000; Limestone 0.540 / 0.669 / 0.341; Chalk 0.041 / 0.000 / 0.000; Tuff 0.087 / 0.002 / 0.000; **Coal 0.063 / 0.000 / 0.259**; Dolomite 0 en todos.

Lectura (descriptiva; los contrastes pareados van en el objetivo 4, D6):
1. Ambas arquitecturas mejoran la principal y el F1 macro de la logística en el pliegue 0 sin alarma de fuga; los IC por pozo se solapan con el de la logística (el contraste pareado decidirá si la diferencia es real).
2. La mejora es mayor en el `interior` (contexto completo; CNN s0 +0.19 sobre la logística) que en el `borde` (+0.09): patrón esperable de un beneficio del contexto, opuesto a un atajo de posición.
3. La ganancia viene del continuo Ss–SsSh–Sh (Sandstone/Shale 0.025 → 0.343 en la CNN), de Limestone y de Marl: justo donde se concentraba el 60.5% del error de la logística.
4. **Coal cae** (0.259 → 0.063 y 0.000): las redes absorben capas delgadas de carbón, el defecto del HMM B que la sesión 20 pidió no repetir; Coal tiene < 1.2 m en el pozo típico (límite de resolución). Insumo para la Etapa 8 (análisis por espesor) y para el objetivo 2 (la matriz castiga poco Coal → Shale).
5. El mosaico de la BiLSTM (−0.6999) queda 0.008 peor que el sub-tramo completo (−0.6921): el contexto largo no perjudica; diferencia dentro del ruido entre semillas.
6. Descriptivamente la CNN supera a la BiLSTM (media de semillas −0.646 frente a −0.681); no se elige arquitectura en este objetivo.

### Bloque 7 — productos, MLflow y cierre (celdas 7a, 7b, 7c)
- 7a: `paralelo/etapa7/config.json` (`7b58a652`: entrenamiento, arquitecturas, modo de predicción, concordancias, candidatas, alarma, huellas de entrada, corridas con huellas, D7), `resumen_pliegue0.csv` (`35f6b346`) y `evaluate_pliegue0_<modelo>.json` (6 corridas, mosaico, logística, constante).
- 7b (**ejecutada una vez; no re-ejecutar**): experimento `paralelo-etapa7`; madres `cnn-dilatada` `538126f092474553833585e43c608475` y `bilstm` `02aae4d2a65d426889ac2b39d6ef04fd` (métricas de la candidata s0, media y rango de semillas; en la BiLSTM, concordancia y mosaico como sensibilidad no prerregistrada); hijas `cnn_s0` `a84490c2351545e383242c4804578012`, `cnn_s1` `21a1050de291498ca193defec9ab409c`, `cnn_s2` `d595c588e8dd4a839817b4e81aa35e56`, `bilstm_s0` `1907f9ef603b4543b9831cad11bf0690`, `bilstm_s1` `a220fa936ed3447b99d9f0f05bc0f5e4`, `bilstm_s2` `815f2a7d846547eaa6b35126264f5928` (métricas por época, `evaluate_pliegue0.json`, `.pt`, predicciones e historia; tags `pesos_sha256` y `pred_sha256`); `paralelo/etapa7/mlflow_run_ids.json`.
- 7c, **control 7 cumplido**: `scan_notebook` limpio; 5 ensayos sin `registro_prueba.json`; `equipo/` con los mismos 7 archivos; `tabla_comparativa.csv` intacta; los 7 productos de la Etapa 6 con las huellas de `cierre_etapa6.json`; huellas de los `.pt` y de las predicciones = las registradas; sin variables de prueba en memoria.

### Revisión de las predicciones

| predicción | resultado | estado |
|---|---|---|
| CNN s0 en [−0.86, −0.62], centro −0.74 | −0.6366 | cumple (borde optimista; más de 0.1 mejor que el centro) |
| BiLSTM s0 en [−0.85, −0.60], centro −0.72 | −0.6921 | cumple |
| exactitud 0.70–0.78 | 0.752–0.771 | cumple |
| F1 macro 0.25–0.38 | 0.284–0.342 | cumple |
| dispersión entre semillas ≤ 0.06 | 0.050 y 0.049 | cumple |
| mejor época entre 5 y 30 | CNN 2–3; BiLSTM 6, 5, 3 | **falla** (4 de 6 fuera) |
| concordancia mosaico ≥ 0.97 | 0.9855 | cumple |

### Productos de la hoja de ruta que aporta este objetivo

| producto (Etapa 7) | aporte del objetivo 1 | estado |
|---|---|---|
| modelos entrenados y versionados, con sus configuraciones registradas | 6 `.pt` con contrato y sha256; `config.json`; corridas de MLflow con parámetros y huellas | cumplido |
| tabla comparativa completa | `resumen_pliegue0.csv` descriptivo; las filas `familia = profundo` de `tabla_comparativa.csv` van en el objetivo 4 | parcial (objetivo 4) |
| registro de experimentos que permita reproducir cualquier resultado | `paralelo-etapa7` (madres e hijas con métricas por época, artefactos y huellas) | cumplido para este objetivo |

## Implicaciones para los objetivos y etapas siguientes

- **Objetivo 2 (penalización en la pérdida)**: mismas arquitecturas, entrenamiento y semillas; cambia solo la pérdida. La matriz castiga poco Coal → Shale: no esperar que recupere el carbón. No combinar con α = 0.5 sin declararlo.
- **Objetivo 3**: solo α ∈ {0, 0.5} (D4) y sensibilidades 231/471 sin reselección; para la CNN, L = 231 → m = 115 exige r ≤ 231 (otra pila de dilataciones); L = 471 → m = 235 admite r = 339; recalcular `row_w` y K por índice. El sobreajuste temprano es hallazgo, no motivo para ampliar la búsqueda.
- **Objetivo 4**: contrastes D6 sobre los modelos finales; filas `familia = profundo` desde MLflow; lectura por estrato, espesor de capa y clase contra la logística y el constante.
- **Etapa 8**: probabilidades del pliegue 0 (12 columnas) guardadas para calibración; Coal absorbido (un suavizado no recupera lo que la red no predice).
- **Equipo**: contraste para la Etapa 7 oficial, sin sustituirla; los modelos paralelos solo llegan a la prueba si el equipo los incluye en su lista cerrada.

## Celdas del notebook (sección 7.1, todas nuevas salvo el encabezado)

0. Encabezado `## 7.1` corregido (única celda existente modificada; notebook entregado completo al cierre).
1. Arnés del pliegue 0 (`ET7_DIR`, `DEV`, `predict_val`, `val_loss`, `fold0_table`); controles 2, 4 y 5. Se puede repetir.
2. Entradas en GPU (`X_tr`, `Y_tr`, `W_tr`, `K_tr`), `DilatedCNN`, `train_risk`, `run_training`, `core_diffs`; campo receptivo; controles 2 y 3. Se puede repetir (su control 2 muestra el fallo con la inicialización por defecto).
2b. `make_cnn` (D7) y control 2. Se puede repetir.
3. `BiLSTMTagger`, `make_bilstm`, `packed_diffs`; controles 2 y 3; tiempos. Se puede repetir.
4. Entrenamiento CNN (3 semillas), `finish_run`, `runs`, `trained`; controles 1, 3 y 6. **Reentrena y reescribe** `.pt` y predicciones: para reutilizar los modelos, cargar los `.pt` con `make_cnn().load_state_dict(torch.load(...)["state_dict"])`.
5. Entrenamiento BiLSTM (3 semillas), mosaico (`predict_val_mosaic`) y regla. **Reentrena**, como la 4.
6. Evaluación completa (`evals`, `summ`), alarma, atajo, por clase; controles 3 y 4. Necesita `runs`, `trained`, `predict_val_mosaic`.
7a. Productos (`config.json`, `resumen_pliegue0.csv`, JSON de `evaluate`). Se puede repetir.
7b. MLflow `paralelo-etapa7` (**ejecutada una vez; no re-ejecutar**).
7c. Cierre (control 7). Se puede repetir.

**Re-ejecución en una sesión nueva**: entorno con GPU; celdas 1–4 de la 6.1 (más la 6 si se usa MLflow), 1–2 de la 6.2, 1–3 de la 6.4 y 1, 2, 2b y 3 de la 7.1; cargar los `.pt` en lugar de correr la 4 y la 5.

## Inconsistencias registradas
1. Encabezado de la 7.1 copiado del 6.4 — **corregido** en el notebook entregado al cierre (única celda modificada).
2. "α único hiperparámetro de la Etapa 7" (sesión 25) frente al objetivo 3 ("búsqueda de hiperparámetros"): lectura literal aprobada (D4).
3. El umbral −0.45 de la sesión 18 era para validación cruzada; recalibrado para el pliegue 0 (D5).
4. El próximo paso de la bitácora ubicaba el contraste pareado y las filas de `tabla_comparativa.csv` en la Etapa 7 sin objetivo: van al objetivo 4 (D6).
5. Recomendación de la sesión 21 (campo receptivo ≥ 563 por dilatación) incompatible con m = 169 y con no usar 563: superada (D2).
6. El control de equivalencia de la CNN de `bordes.json` se hizo con 8 canales sin residuales ni normalización: se repitió con la arquitectura real (bloque 2) y con el modelo entrenado (bloque 4). La normalización por capa deja su sesgo en el relleno: hay que volver a enmascarar después de ella (el negativo lo demuestra).
7. Error de Claude: en la prueba sintética el exceso de pérdida inicial era menor (2.61) y el umbral de ±0.15 no se anticipó como riesgo; se corrigió con D7 antes de entrenar.
8. La parada temprana de la BiLSTM se hizo con la predicción completa; como la regla eligió "completo", no hay inconsistencia entre la época elegida y la modalidad oficial.

## Bibliografía (cuartiles no verificados)
- Schuster, M. & Paliwal, K. K. (1997). Bidirectional recurrent neural networks. *IEEE Trans. Signal Processing* 45(11). DOI 10.1109/78.650093 (verificado, sesión 23).
- Hochreiter, S. & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation* 9(8). DOI 10.1162/neco.1997.9.8.1735 (de memoria, no verificado).
- Graves, A. & Schmidhuber, J. (2005). Framewise phoneme classification with bidirectional LSTM and other neural network architectures. *Neural Networks* 18(5–6), 602–610 (existencia verificada; DOI no verificado). Fuente canónica de BiLSTM con una etiqueta por cuadro (= etiquetado alineado).
- Zhou, X., Zhang, Z. & Zhang, C. (2021). Bi-LSTM deep neural network reservoir classification model… *IEEE Access* 9, 19902–19915. DOI 10.1109/ACCESS.2021.3053289 (visto en DOAJ).
- Automatic lithology identification by applying LSTM to logging data (2020). *IEEE Geoscience and Remote Sensing Letters*. DOI 10.1109/LGRS.2020.3001282 (visto en OpenAlex).
- Xie, D., Liu, Z., Wang, F. & Song, Z. (2024). A Transformer and LSTM-based approach for blind well lithology prediction. *Symmetry* 16(5), 616. DOI 10.3390/sym16050616 (visto en catálogo).
- Imamverdiyev, Y. & Sukhostat, L. (2019). Lithological facies classification using deep convolutional neural network. *JPSE* (registrado en la sesión 22).
- Dilatación: Yu & Koltun (2016, ICLR) y Bai, Kolter & Koltun (2018, arXiv) — fuentes canónicas fuera de Q2, solo como origen del método.
- No se encontró literatura Q2+ verificable de modelos profundos sobre FORCE con pozos ciegos y la métrica de penalización.
