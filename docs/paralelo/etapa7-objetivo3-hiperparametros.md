# Etapa 7, objetivo 3 — Búsqueda de hiperparámetros usando solo el conjunto de validación (trabajo paralelo)

Estado: **CERRADO** (sesión 28, 2026-11-22). Trabajo paralelo, no oficial (reglas de la sesión 18). Productos en `paralelo/etapa7/hiperparametros/`; MLflow `paralelo-etapa7`, `oficial = false`. Nada en `equipo/`; sin `evaluate_test`; sin predicciones sobre la prueba.

**Resumen:**

| elemento | resultado |
|---|---|
| búsqueda (D4) | solo α ∈ {0, 0.5} por arquitectura; brazo α = 0 = corridas del objetivo 1; 6 corridas nuevas con α = 0.5 |
| parada (H3) | CE del pliegue 0 con un voto por pozo × v_y, normalizada; con α = 0 idéntica al objetivo 1 |
| contraste α = 0.5 − α = 0 (media de semillas por pozo) | CNN −0.0089 [−0.059, +0.034], 11/9; BiLSTM −0.0436 [−0.128, +0.053], 6/14; **ninguno real → α = 0 en las dos** |
| candidatas para el objetivo 4 | **`cnn_s0` y `bilstm_s0`** (objetivo 1) |
| mecanismo de α = 0.5 | F1 macro +0.08; Coal 0.14 → 0.76 (CNN) y 0 → 0.48 (BiLSTM); Marl, Tuff y SsSh suben; Shale baja; costo por error baja, tasa de error sube (BiLSTM) |
| sensibilidades W (α = 0, sin reselección) | L231 − L339: CNN +0.0045, BiLSTM +0.0002; L471 − L339: CNN +0.0093, BiLSTM +0.0048; ninguna real; W_ref = 339 se mantiene |
| controles | 1–8 cumplidos; sin alarma ni atajo de posición en las 18 corridas |
| productos | 18 `.pt` con contrato, predicciones, historias, `evaluate_pliegue0_*` (18), `config_hiperparametros.json` (`591cfa09`), `resumen_pliegue0_hiperparametros.csv` (`ea68b89b`), `contraste_alfa.json` (`8d7feecc`), `sensibilidad_W.json` (`651156db`), `mlflow_run_ids.json` (`1ea9b462`); MLflow 6 madres con 3 hijas y `seleccion-alfa` |

## Revisión inicial (sesión 28)

- Hoja de ruta: "ejecutar la búsqueda de hiperparámetros usando solo el conjunto de validación". Con D4 (sesión 26): tamaño, optimización y parada fijos; solo se elige α ∈ {0, 0.5} por arquitectura; sensibilidades L = 231 y 471 reportadas sin reselección. Fuera: contrastes D6 y filas `familia = profundo` de `tabla_comparativa.csv` (objetivo 4); corrección por prior (restar log v), calibración, suavizado y regla de costo mínimo (Etapa 8). Aquí la decisión es argmax de los logits sin corregir (corregir por el prior volvería α = 0.5 casi a α = 0).
- Repositorios clonados el 2026-11-21: curso `EAFIT-IA/si7011-DeepLearning` sin cambios (`6ebcff2`); equipo `juanjo2684/force2020-litofacies` sin cambios (`58c34af`, ramas `main` y `etapa4-completa`): sin Etapas 6–7 oficiales, sin rama paralela, sin `mlflow` en `requirements.txt`.
- Curso de Aprendizaje Profundo: 2.5 (Optuna con TPE y poda, MLflow con corridas anidadas, reentrenar la mejor receta y evaluar la prueba una vez; "el mejor `val_loss` del estudio es optimista: elegimos el mínimo de 20 números con ruido"; diapositivas S02: "the best validation score of a search is optimistic"); 2.3 (parada temprana con paciencia y mejor estado); 2.6 (checkpoint con contrato). **No trata** variabilidad entre semillas (una sola semilla en 2.5), comparación pareada entre configuraciones ni reúso acumulado de un único conjunto de validación. Estadística: AIC/AICc/BIC para órdenes de modelo (no aplica). Sistemas de Aprendizaje Automático: sin material en el proyecto.
- Optuna no se usa: rejilla de dos puntos; la poda decidiría con épocas tempranas del pliegue 0 (más reúso del conjunto).
- Notebook: encabezado `## 7.3` con una celda vacía. `run_training`, `train_risk` y `core_diffs` están atados a `X_tr`/`W_tr`/`train_ds_w` (α = 0, L = 339); `runs`, `trained`, `predict_val_mosaic`, `finish_run`, `MAKERS` no existen en una sesión nueva. Se escribieron versiones con parámetros y nombres nuevos.

### Inconsistencias registradas

1. El prerregistro del objetivo 1 dice parada por "entropía cruzada sin pesos de clase" y D4 deja la parada fija; con α = 0.5, la lectura literal sesga el contraste (castiga la inclinación que α = 0.5 busca). Resuelto con H3 (parar con la pérdida entrenada; con α = 0 coincide exactamente con el objetivo 1, verificado en el control 2).
2. Sesión 26: "L = 471 → m = 235 admite r = 339"; con r = 339 la sensibilidad no movería W en la CNN. Resuelto con H5 (r = L).
3. Regla de la sesión 25 ("mejora no real → 0") sin semillas ni contraste definidos: se adoptó el precedente del objetivo 2 (media de semillas por pozo).
4. No estaba definido con qué α se corren las sensibilidades (H5: el adoptado, α = 0).
5. Funciones de la 7.1 no reutilizables sin sobrescribir el objetivo 1 (ver arriba).
6. Notebook adjunto: celdas 4–7c de la 7.1 con salidas y sin contador; contadores de la 7.2 consecutivos a los de la 7.1 (11–14): coherente con el reinicio documentado.

## Decisiones (aprobadas por Juan José el 2026-11-22)

| # | decisión | valor | criterio |
|---|---|---|---|
| H1 | elección de α | brazo α = 0 = las 6 corridas del objetivo 1 (`cnn_s*`, `bilstm_s*`), sin reentrenar (configuración idéntica); 6 corridas nuevas con α = 0.5 (semillas 0–2). Contraste declarado por arquitectura: α = 0.5 − α = 0 sobre el puntaje por pozo promediado entre las semillas 0–2 (`paired_difference`). Se adopta α = 0.5 solo si la diferencia es real (IC 95% excluye 0) y positiva; si no (o empate) → α = 0. Candidata = semilla 0 del α adoptado. Decisión independiente por arquitectura | sesión 25; precedente del objetivo 2 |
| H2 | qué queda igual | arquitecturas, AdamW 1e-3 / 1e-2, lote 32, recorte 1.0, hasta 60 épocas, paciencia 8, cabeza D7, CE sola (sin penalización), predicción por sub-tramo completo, regla del mosaico; **cambia solo el peso por aparición** = `row_w` × peso por pozo × v_y (`wds[0.5]`) | D4 |
| H3 | parada | pérdida del pliegue 0 = CE con un voto por pozo **ponderada por v_y** (v de los pliegues 1–4), pesos normalizados a suma 1; con α = 0 es exactamente la del objetivo 1. Se registra también la época que habría elegido la CE sin pesos | parar con la pérdida que se entrena (P5 del objetivo 2) |
| H4 | contrato de la pérdida | K_NORM = N/5,563 constante; `reduction = "none"`; nunca `CrossEntropyLoss(weight=...)`; logits nulos = ln 12 en entrenamiento y en validación; pérdida inicial con D7 en ln 12 ± 0.15 | sesión 25 |
| H5 | sensibilidades | después de decidir α; con el α adoptado por cada arquitectura; semillas 0–2; L ∈ {231, 471}, paso L//2 (índices = `indice_recortes.parquet`: 8,204 y 3,995 recortes), m = (L − 1)/2 (115, 235), entrada 2L − 1 (461, 941); `row_w` = 1/cobertura del índice L; K = N/recortes (116.06; 238.34). **CNN con r = L**: dilataciones (1, 2, 4, 8, 16, 32, 32, 20) y (1, 2, 4, 8, 16, 32, 64, 108); mismo ancho, bloques y número de parámetros (103,436). BiLSTM sin cambios; regla del mosaico reaplicada con su L y m. Diferencias L − 339 (media de semillas, pareadas por pozo) **descriptivas, sin regla de decisión**; estos modelos nunca son candidatos | sesión 12 (sin reselección) y sesión 26 |
| H6 | predicción y productos | sub-tramo completo, argmax sin corregir; 12 probabilidades sin corregir; v en el contrato (Etapa 8). `paralelo/etapa7/hiperparametros/` (con `ckpt/`). MLflow `paralelo-etapa7`: madres `cnn-alfa05`, `bilstm-alfa05`, `cnn-W231`, `cnn-W471`, `bilstm-W231`, `bilstm-W471` (3 hijas) y `seleccion-alfa` (`tipo = decision`, con los `run_id` del objetivo 1); tags `oficial = false`, `objetivo = 3`, `alfa`, `L`, `margen`, `candidata` | sesión 26 (cada evaluación del pliegue 0 en MLflow) |
| H7 | cómputo | GPU T4; ~20 min α = 0.5, ~40 min sensibilidades, ~15 min controles; sin AWS | tiempos reales de los objetivos 1–2 |

## Prerregistro (escrito antes de ejecutar código; no se modificó después)

### Datos y frontera
- Se parte de las celdas 1–4 y 6 de la 6.1, 1–2 de la 6.2, 1–3 de la 6.4 y 1, 2, 2b y 3 de la 7.1 (`pool`, `F`, `y_all`, `segs`, `train_segs`, `val_segs`, `in_train`, `in_val`, `ref_arr`, `res`, `wds`, `weighted_ce`, `K_NORM`, `X_tr`, `Y_tr`, `K_tr`, `predict_val`, `val_loss`, `w_val`, `y_val`, `fold0_table`, `make_cnn`, `make_bilstm`, `DilatedCNN`, `BiLSTMTagger`). Ninguna carga nueva con etiqueta; ninguna celda lee el curado, el consolidado ni el sellado.
- `y_all` y `pool` traen la etiqueta del pliegue 0: los pesos se toman de `res`/`wds` (cero fuera de los pliegues 1–4) y los índices nuevos solo de `train_segs`. La etiqueta del pliegue 0 solo entra en la pérdida de parada, en `evaluate` y en los contrastes declarados. Sin pasos hacia adelante sobre la prueba.
- Nombres del notebook que no se reutilizan (además de los de los objetivos 1–2): `ALPHA`, `ALPHAS`, `res`, `wds`, `X_tr`, `Y_tr`, `W_tr`, `K_tr`, `n_tr`, `train_ds_w`, `L`, `M`, `S`, `T_IN`, `C`, `DILATIONS`, `row_w`, `cnt`, `train_crops`, `pi_w`, `runs`, `runs_pen`, `MAKERS`, `val_loss`.
- Nada de lo observado mueve W_ref, G_max, la representación, las arquitecturas, la optimización, la parada ni la rejilla de α. W_ref = 339 se mantiene sea cual sea el resultado de las sensibilidades.

### Controles de aceptación
1. **Frontera**: pesos de entrenamiento (α = 0.5 y cada L) en cero fuera de los pliegues 1–4; entradas solo de los pliegues 1–4 y dentro de un sub-tramo.
2. **Logits nulos**: época de entrenamiento = ln 12 (tolerancia 1e-6) con α = 0.5 y con cada L; pliegue 0 con la pérdida ponderada de H3 = ln 12 (1e-5); con α = 0 la pérdida de parada = `val_loss` del objetivo 1.
3. **Pérdida inicial** con la cabeza D7 (CNN y BiLSTM, semilla 0) en ln 12 ± 0.15, para α = 0.5 y cada L.
4. **Índices**: los de L = 231 y 471 iguales a `indice_recortes.parquet` (`61bd7ebf`); con `row_w` del índice, cada fila de los pliegues 1–4 suma 1 al recorrer las entradas; total ponderado = N.
5. **Campo receptivo** medido por gradiente: 231 y 471, contiguo.
6. **Equivalencia**: CNN recortes = sub-tramo completo < 1e-10 (float64) con pesos aleatorios y con la semilla 0 entrenada de cada L; negativo sin margen difiere. BiLSTM empaquetada = secuencia sola < 1e-6.
7. **Predicción**: cada fila del pliegue 0 una vez, claves = objetivo 1; recargar el `.pt` da predicciones idénticas; mosaico de la BiLSTM con control positivo de la CNN.
8. **Cierre**: `scan_notebook` limpio después de `# 5.`; 5 ensayos sin `registro_prueba.json`; `equipo/` con los mismos 7 archivos; `tabla_comparativa.csv` (`a0c92481`), productos de la Etapa 6 y de los objetivos 1–2 con sus huellas.

### Contrastes declarados
- **Deciden**: α = 0.5 − α = 0, por arquitectura (H1).
- **Descriptivos, sin decisión**: L231 − L339 y L471 − L339, por arquitectura, con el α adoptado (media de semillas por pozo).
- Quedan para el objetivo 4: D6 y, si se designa un modelo de despliegue, CNN − BiLSTM.

### Predicciones (antes de correr; confianza baja; media de semillas, α = 0.5 frente a α = 0)

| magnitud | predicción |
|---|---|
| principal | −0.03, rango [−0.10, +0.03]; probablemente no real → α = 0 en ambas |
| F1 macro | +0.02 a +0.06 |
| exactitud | −0.01 a −0.04 |
| Coal | CNN 0.14 → 0.30–0.50; BiLSTM 0 → 0.05–0.30 |
| Dolomite | 0–0.10 |
| Marl | ~0.08 → 0.15–0.35 |
| Sandstone/Shale | 0.25 → 0.30–0.45 |
| Shale | 0.92 → 0.85–0.90 |
| Sandstone | ± 0.05 |
| mejor época (α = 0.5) | 2–8 |
| concordancia del mosaico (BiLSTM s0, α = 0.5) | ≥ 0.97 |
| sensibilidades L − 339 | dentro de ± 0.03, ninguna real |

Base: con α = 0.5 los logits se desplazan 0.5·ln(π̃_Shale/π̃_c): 0.71 nats hacia Sandstone/Shale y 2.7 hacia Coal; la matriz premia apostar a Shale (HMM A: un clasificador "balanceado" pierde en la principal).

### Reglas de lectura
- **Alarma de fuga**: principal del pliegue 0 > −0.35 en cualquier corrida → se detiene y se busca fuga.
- Si `borde` o `sin_ventana` salen mejor que `interior`, se revisa primero el atajo de posición.
- Halite, Anhydrite y `SGR` no juzgables en el pliegue 0. La cifra del pliegue 0 de la candidata es optimista (parada y α decididos en él); si se adopta α = 0.5 se reporta también la de α = 0. Asimetría a declarar en el objetivo 4: la logística eligió C sin el pliegue 0.
- Un control fallido detiene el objetivo; cualquier cambio después de ver el pliegue 0 se marca "posterior al prerregistro". Un resultado favorable de una sensibilidad se registra como hallazgo y no se adopta.

## Resultados

Todos los bloques con teoría previa (intuición, ejemplo de 5 datos, esquema). Código de los bloques 1–8 probado antes sobre un entorno sintético que ejecuta las celdas reales de la 6.1 a la 7.1 (pool falso de 25 pozos, `metricas.py` y matriz del repositorio; PyTorch y MLflow en CPU; bloques 3 y 6 con 2 épocas); el bloque 9 no (depende de los archivos de Drive; misma lógica que los cierres 7c y 5c).

### Bloque 1 — α = 0.5 y pérdida de parada (celda 1 de la 7.3)
- Entradas α = 0.5: (5563, 677), x, y y k idénticos a α = 0. **Control 1**: ninguna fila con peso fuera de los pliegues 1–4; entradas dentro de los pliegues 1–4; total 952,180 = N.
- **Control 2**: época con logits nulos 2.484907 (entrenamiento, α = 0.5) y en el pliegue 0 con α = 0 y 0.5; la pérdida de parada con α = 0 = `val_loss` del objetivo 1; `ce_k` = `weighted_ce`.
- **Control 3**: pérdida inicial D7 CNN 2.4715, BiLSTM 2.4840.
- v (α = 0.5): Sandstone 1.053, Sandstone/Shale 1.134, Shale 0.555, Marl 2.444, Dolomite 10.547, Limestone 1.844, Chalk 4.095, Halite 5.315, Anhydrite 11.944, Tuff 3.755, Coal 7.987, Basement 0.555 (no elegible). Peso de cada clase en la parada del pliegue 0 con α = 0.5: Shale 0.401, Sandstone 0.165, SsSh 0.145, Limestone 0.123, Marl 0.077, Tuff 0.043, Coal 0.024, Chalk 0.013, Dolomite 0.009, Anhydrite 0.0006, Halite 0.0003 (Halite y Anhydrite casi no pesan: límite declarado).

### Bloque 2 — CNN con α = 0.5 (celda 2)
- cnn_a05_s0: mejor época 5 de 13 (CE sin pesos: 5), principal −0.6434, pesos `fc05b732`; cnn_a05_s1: 4 de 12 (4), −0.6368, `d81e976a`; cnn_a05_s2: 2 de 10 (5), −0.6855, `4848ea5c`. 0.7–1.0 min por semilla; recarga idéntica.
- **Control 6** (CNN entrenada, s0): 0.0. H3 cambió la época solo en s2.

### Bloque 3 — BiLSTM con α = 0.5 y mosaico (celda 3)
- Mosaico: 715 núcleos, todas las filas del pliegue 0, ninguna fuera; control positivo (CNN) 0.0.
- bilstm_a05_s0: 4 de 12 (CE sin pesos: 6), −0.7404, `95172860`; bilstm_a05_s1: 4 de 12 (10), −0.7142, `d44e9209`; bilstm_a05_s2: 3 de 11 (4), −0.7188, `ae2f1e23`. 4.1–4.5 min por semilla.
- Concordancia completo/mosaico: 0.9840 / 0.9839 / 0.9911 → **sub-tramo completo**. **Control 6**: 6.2e-15.

### Bloque 4 — evaluación y contraste que decide α (celda 4)
- **Control 7**: claves del pliegue 0 y huellas de las 12 predicciones (objetivo 1 desde `config.json`, objetivo 3 desde `runs_hp`) coinciden.

| modelo | principal [IC 95%] | F1 macro | exact. bal. | exactitud | tasa de error | costo por error | interior | borde | sin ventana |
|---|---|---|---|---|---|---|---|---|---|
| cnn_s0 | −0.6366 [−0.730, −0.547] | 0.339 | 0.311 | 0.755 | 0.245 | 2.572 | −0.607 | −0.998 | −0.842 |
| cnn_a05_s0 | −0.6434 [−0.764, −0.539] | 0.416 | 0.441 | 0.756 | 0.244 | 2.545 | −0.603 | −1.190 | −1.269 |
| cnn_s1 | −0.6762 | 0.291 | 0.270 | 0.757 | 0.243 | 2.616 | −0.647 | −1.080 | −0.899 |
| cnn_a05_s1 | −0.6368 | 0.392 | 0.414 | 0.760 | 0.240 | 2.580 | −0.595 | −1.147 | −0.881 |
| cnn_s2 | −0.6264 | 0.342 | 0.321 | 0.769 | 0.231 | 2.612 | −0.597 | −1.051 | −0.857 |
| cnn_a05_s2 | −0.6855 | 0.397 | 0.423 | 0.742 | 0.258 | 2.558 | −0.643 | −1.243 | −0.927 |
| bilstm_s0 | −0.6921 [−0.836, −0.570] | 0.296 | 0.288 | 0.758 | 0.243 | 2.630 | −0.662 | −1.030 | −0.872 |
| bilstm_a05_s0 | −0.7404 [−0.901, −0.609] | 0.381 | 0.418 | 0.712 | 0.288 | 2.501 | −0.699 | −1.294 | −0.893 |
| bilstm_s1 | −0.6508 | 0.293 | 0.285 | 0.771 | 0.229 | 2.621 | −0.621 | −1.123 | −0.892 |
| bilstm_a05_s1 | −0.7142 | 0.375 | 0.375 | 0.736 | 0.264 | 2.538 | −0.676 | −1.242 | −0.860 |
| bilstm_s2 | −0.6998 | 0.284 | 0.280 | 0.752 | 0.248 | 2.610 | −0.673 | −1.140 | −0.871 |
| bilstm_a05_s2 | −0.7188 | 0.376 | 0.357 | 0.736 | 0.264 | 2.574 | −0.691 | −1.171 | −0.823 |
| logística | −0.8201 [−1.018, −0.652] | 0.258 | 0.236 | 0.741 | 0.259 | 2.853 | −0.794 | −1.091 | −0.949 |
| constante | −1.0718 [−1.290, −0.888] | 0.088 | 0.111 | 0.659 | 0.341 | 3.025 | −1.056 | −1.267 | −1.550 |

- Alarma (> −0.35): no. Atajo de posición: no.
- **Contraste declarado** (media de semillas por pozo): CNN α0.5 − α0 = −0.0089 [−0.0591, +0.0343], no real, gana 0.5 en 11 / α = 0 en 9; BiLSTM −0.0436 [−0.1283, +0.0533], no real, 6 / 14. Descriptivos s0 − s0: CNN −0.0069 [−0.109, +0.081]; BiLSTM −0.0483 [−0.183, +0.098]. **Regla: α = 0 en las dos arquitecturas; candidatas `cnn_s0` y `bilstm_s0`.**
- Medias de semillas: CNN principal −0.6464 → −0.6552, F1 macro 0.324 → 0.402, exactitud 0.760 → 0.753; BiLSTM −0.6809 → −0.7245, 0.291 → 0.377, 0.760 → 0.728.
- Exhaustividad por clase (media de semillas, α = 0 → α = 0.5): CNN Sandstone 0.680 → 0.614, SsSh 0.248 → 0.313, Shale 0.921 → 0.885, Marl 0.085 → 0.312, Dolomite 0 → 0.027, Limestone 0.576 → 0.719, Chalk 0.014 → 0, Tuff 0.039 → 0.206, **Coal 0.140 → 0.758**; BiLSTM Sandstone 0.649 → 0.627, SsSh 0.251 → 0.404, Shale 0.922 → 0.844, Marl 0.083 → 0.264, Dolomite 0, Limestone 0.654 → 0.639, Chalk 0, Tuff 0.001 → 0.188, **Coal 0 → 0.484**.

### Bloque 5 — datos y controles de las sensibilidades (celda 5)
- Índice persistido `61bd7ebf`. L = 231 (m = 115): (8204, 461, 43), 0.65 GB, K = 116.06, cobertura 1/2/3 en 30,302 / 904,969 / 16,909 filas. L = 471 (m = 235): (3995, 941, 43), 0.65 GB, K = 238.34, cobertura 56,818 / 873,732 / 21,630.
- **Control 4** (índice = persistido; cada fila suma su peso final; total N), **control 1** y **control 2** (2.484907) cumplidos en los dos L.
- **Control 5**: campo receptivo 231 (−115 a +115) y 471 (−235 a +235), contiguos, 103,436 parámetros.
- **Control 6** (pesos aleatorios): CNN 0.0 en los dos L; negativo sin margen difiere en 498 y 492 de 500 (ninguna de ellas sub-tramo completo); BiLSTM 1.7e-17 (509 y 483 entradas con relleno).
- **Control 3**: CNN 2.4892 / 2.4893; BiLSTM 2.4835.

### Bloque 6 — 12 corridas de sensibilidad (celda 6)

| corrida | mejor época | principal | pesos |
|---|---|---|---|
| cnn_L231_s0 / s1 / s2 | 3 / 2 / 1 | −0.6374 / −0.6289 / −0.6592 | `95a75bce` / `e22bc1b8` / `bed6da93` |
| cnn_L471_s0 / s1 / s2 | 2 / 5 / 2 | −0.6344 / −0.6353 / −0.6416 | `b6e3ba96` / `c9e793ce` / `5110e760` |
| bilstm_L231_s0 / s1 / s2 | 3 / 5 / 6 | −0.6628 / −0.6833 / −0.6960 | `4d827490` / `ca3532f6` / `e96a2894` |
| bilstm_L471_s0 / s1 / s2 | 3 / 4 / 8 | −0.6719 / −0.7040 / −0.6524 | `219ea0f5` / `8b5d7712` / `7e8d1462` |

- Recarga idéntica en las 12. **Control 6** (entrenadas, s0): CNN 0.0 en los dos L; BiLSTM 9.3e-15 y 1.6e-14.
- Mosaicos: L = 231 1,035 núcleos, L = 471 520; todas las filas, ninguna fuera; control positivo (CNN) 0.0. Concordancias BiLSTM: L231 0.9963 / 0.9788 / 0.9779; L471 0.9978 / 0.9983 / 0.9822 → **sub-tramo completo** (regla sobre s0).

### Bloque 7 — evaluación descriptiva de las sensibilidades y productos (celda 7)
- **Control 7** (claves y huellas de las 12 predicciones): cumplido. Alarma: no. Atajo de posición: no.
- **Sensibilidades** (media de semillas por pozo frente a L = 339 del objetivo 1; descriptivo, sin decisión): CNN L231 +0.0045 [−0.028, +0.036], 10/10, media −0.6418; CNN L471 +0.0093 [−0.042, +0.054], 13/7, media −0.6371; BiLSTM L231 +0.0002 [−0.033, +0.034], 12/8, media −0.6807; BiLSTM L471 +0.0048 [−0.032, +0.054], 8/12, media −0.6761. **Ninguna real; W_ref = 339 se mantiene.**
- Exhaustividad por clase sin patrón sistemático con L (CNN Sandstone 0.586 / 0.680 / 0.622; Limestone 0.655 / 0.576 / 0.646; Coal ~0.14 en los tres L; BiLSTM L231 recupera algo de Tuff 0.109 y Coal 0.106).
- Productos: 18 `evaluate_pliegue0_<corrida>.json`, `resumen_pliegue0_hiperparametros.csv` (**`ea68b89b`**), `contraste_alfa.json` (**`8d7feecc`**: regla, contrastes, α elegido, candidatas), `sensibilidad_W.json` (**`651156db`**: contrastes descriptivos, dilataciones, K), `config_hiperparametros.json` (**`591cfa09`**: entrenamiento, arquitecturas y dilataciones, v por α, α elegido, candidatas con sus huellas del objetivo 1, modos de predicción y concordancias, alarma, huellas de entrada incluido el índice, corridas).

### Bloque 8 — MLflow (celda 8; ejecutada una vez, no re-ejecutar)
- Experimento `paralelo-etapa7`: madres `cnn-alfa05` `50de4c5fd4404e4fa7b040f9e7383067`, `bilstm-alfa05` `18f7e12e30634328abff5c5b760bccf3`, `cnn-W231` `3255b2132ed14c008df5318f2ef60ba0`, `cnn-W471` `fa8ddfad17894cba9a3062f05784d87c`, `bilstm-W231` `9c9d282185f04ed4bafe84e80166501a`, `bilstm-W471` `657d8067db4e42ce90c0f1f6a0c38617` (3 hijas cada una: métricas por época con `val_ce`, `evaluate_pliegue0.json`, `.pt`, predicciones, historia; tags `pesos_sha256`, `pred_sha256`); decisión `seleccion-alfa` `af04d7ded65d42098309ee98dc97b5eb` (`tipo = decision`, `run_id` de las madres del objetivo 1 y de α = 0.5, contrastes, 4 productos). Hijas: ver `hiperparametros/mlflow_run_ids.json` (**`1ea9b462`**, 25 `run_id`).

### Bloque 9 — cierre (celda 9)
- **Control 8 cumplido**: `scan_notebook` limpio; 5 ensayos sin `registro_prueba.json`; `equipo/` con los mismos 7 archivos; `tabla_comparativa.csv` intacta; Etapa 6 intacta; objetivos 1 y 2 con sus huellas; 18 `.pt` y predicciones del objetivo 3 con sus huellas y sus JSON de `evaluate`; 25 corridas de MLflow; sin variables de prueba en memoria. Huellas de los productos iguales a las del bloque 7.

**Objetivo 3 cerrado**: controles 1–8 cumplidos; α = 0 en las dos arquitecturas; sensibilidades de W sin efecto real.

### Revisión de las predicciones

| predicción | resultado (CNN / BiLSTM) | estado |
|---|---|---|
| principal −0.03 en [−0.10, +0.03], no real | −0.009 / −0.044, no reales | cumple |
| F1 macro +0.02 a +0.06 | +0.078 / +0.086 | **falla** (subió más) |
| exactitud −0.01 a −0.04 | −0.007 / −0.032 | falla en la CNN por poco |
| Coal 0.30–0.50 / 0.05–0.30 | 0.758 / 0.484 | **falla** (subió mucho más) |
| Dolomite 0–0.10 | 0.027 / 0 | cumple |
| Marl 0.15–0.35 | 0.312 / 0.264 | cumple |
| Sandstone/Shale 0.30–0.45 | 0.313 / 0.404 | cumple |
| Shale 0.85–0.90 | 0.885 / 0.844 | falla en la BiLSTM por poco |
| Sandstone ± 0.05 | −0.066 / −0.022 | falla en la CNN |
| mejor época 2–8 | 2–5 / 3–4 | cumple |
| concordancia ≥ 0.97 | 0.984 | cumple |
| sensibilidades dentro de ± 0.03, no reales | 0.000 a +0.009, no reales | cumple |

### Lectura
1. **α = 0.5 no mejora la principal** en ninguna arquitectura; la regla deja α = 0. Se cumplió el mecanismo razonado: las rocas raras suben y lo pagan las abundantes (Shale), y la matriz cobra caro cada Shale mal llamada. El costo por error baja (CNN 2.57 → 2.54; BiLSTM 2.63 → 2.50) pero la tasa de error sube en la BiLSTM (0.24 → 0.29).
2. **La información del carbón está en la red**: con α = 0.5 la CNN recupera 0.76 de Coal (objetivo 1: 0.14) y la BiLSTM 0.48 (antes 0). La red con α = 0 conserva esa señal en sus probabilidades; recuperarla sin perder Shale es tarea de la Etapa 8 (calibración y regla de costo mínimo), no de la pérdida.
3. **Hallazgo no prerregistrado** (descriptivo): el daño de α = 0.5 se concentra en `borde` y `sin_ventana` (CNN s0: −0.998 → −1.190 y −0.842 → −1.269), mientras el interior queda igual (−0.607 → −0.603).
4. **W en [231, 471] no limita a los modelos**: las cuatro sensibilidades quedan entre 0.000 y +0.009, con IC que cruzan 0. El hallazgo de la sesión 21 (W de la etiqueta = 563) no se traduce en pérdida de desempeño en este rango, coherente con que las zonas que escapan a 339 son unidades homogéneas gruesas con error bajo. W_ref = 339 se mantiene (prerregistrado).
5. **Uso acumulado del pliegue 0**: tras los objetivos 1–3, 30 configuraciones entrenadas se evaluaron en él; decisiones tomadas con él: parada (todas), adopción de la penalización (no) y α (0). Como la decisión final fue el valor por defecto en ambas, el sesgo por selección de α es nulo en la práctica; persiste el de la parada temprana. Para el objetivo 4 queda declarada la asimetría: la logística eligió C sin el pliegue 0.

### Productos de la hoja de ruta que aporta este objetivo

| producto (Etapa 7) | aporte del objetivo 3 | estado |
|---|---|---|
| modelos entrenados y versionados, con sus configuraciones registradas | 18 `.pt` con contrato (α, v, L, margen, dilataciones, K) y sha256; `config_hiperparametros.json` con las candidatas | cumplido |
| tabla comparativa completa | `resumen_pliegue0_hiperparametros.csv` descriptivo; las filas `familia = profundo` van en el objetivo 4 (candidatas `cnn_s0`, `bilstm_s0`) | parcial (objetivo 4) |
| registro de experimentos que permita reproducir cualquier resultado | 6 madres con 18 hijas y la decisión `seleccion-alfa` enlazada al objetivo 1 | cumplido para este objetivo |

## Implicaciones para el objetivo 4 y la Etapa 8

- **Objetivo 4**: candidatas `cnn_s0` y `bilstm_s0` (objetivo 1; `config_hiperparametros.json`, clave `candidatas`). Contrastes D6 sobre ellas; declarar allí CNN − BiLSTM si se designa un modelo de despliegue; declarar la asimetría de selección frente a la logística. Los modelos con α = 0.5, con penalización y de sensibilidad pueden figurar como filas descriptivas, sin contraste nuevo ni carácter de candidatos.
- **Etapa 8**: las candidatas tienen α = 0, así que no se resta log v. La regla de costo mínimo sobre probabilidades calibradas es la vía para recuperar Coal y las rocas raras; los modelos con α = 0.5 muestran que la señal existe. El efecto de α = 0.5 en el borde sugiere revisar la calibración por estrato.
- **Equipo**: si la Etapa 7 oficial usa pesos de clase, este resultado sirve de contraste (sube el F1 macro y baja la principal).

## Celdas del notebook (sección 7.3, todas nuevas)

1. `HP_DIR`, `HP_ALARM`, `V_CLS`, `ce_k`, `DATA_A05`, `W_VAL`, `val_loss_hp`, `risk_hp`; controles 1–3. Se puede repetir.
2. `HP_TRAIN_CFG`, `runs_hp`, `trained_hp`, `run_training_hp`, `finish_run_hp`, `contract_a05`; CNN con α = 0.5 (3 semillas); control 6. **Reentrena y reescribe** `.pt` y predicciones.
3. `mosaic_tiles`, `predict_mosaic_hp`, `TILES_339`; BiLSTM con α = 0.5 (3 semillas), regla del mosaico (`agree_hp`, `MODE_HP`); control 6. **Reentrena**, como la 2.
4. `evals_hp`, `hp_summary`, `summ_hp`, `seed_mean_hp`, `contrasts_alpha`, `ALPHA_SEL`, `CANDIDATES`; control 7 y contraste. Necesita `runs_hp` (sus huellas están en `config_hiperparametros.json`, clave `corridas`).
5. `SENS_L`, `SENS_DIL`, `make_cnn_dil`, `DATA_SENS`, `DS_SENS`, `CROPS_SENS`, `core_diffs_hp`, `packed_diffs_hp`; controles 1–6 de las sensibilidades. Se puede repetir (necesita `ALPHA_SEL`).
6. 12 corridas de sensibilidad, mosaicos y controles 6. **Reentrena**; se reanuda saltando las corridas ya presentes en `runs_hp`.
7. Evaluación descriptiva de las sensibilidades y productos (`HP_PRODUCTS`). Se puede repetir.
8. MLflow (**ejecutada una vez; no re-ejecutar**).
9. Cierre (control 8). Se puede repetir.

**Re-ejecución en una sesión nueva**: entorno con GPU; celdas 1–4 y 6 de la 6.1, 1–2 de la 6.2, 1–3 de la 6.4, 1, 2, 2b y 3 de la 7.1 y 1 de la 7.3; para reutilizar los modelos, cargar los `.pt` de `hiperparametros/` con `make_cnn` / `make_cnn_dil(dilataciones)` / `make_bilstm` y `load_state_dict`, y reconstruir `runs_hp` desde `config_hiperparametros.json` en lugar de correr la 2, la 3 y la 6.

## Bibliografía (cuartiles no verificados)
- Dwork, C., Feldman, V., Hardt, M., Pitassi, T., Reingold, O. & Roth, A. (2015). The reusable holdout: Preserving validity in adaptive data analysis. *Science* 349(6248), 636–638 (existencia verificada; DOI 10.1126/science.aaa9375 de memoria, no verificado). El número de reúsos seguros de un conjunto reservado crece aproximadamente con el cuadrado de su tamaño.
- Prechelt, L. (1998). Automatic early stopping using cross validation: quantifying the criteria. *Neural Networks* 11(4), 761–767. DOI 10.1016/S0893-6080(98)00010-0 (verificado en catálogo).
- Varma & Simon (2006) y Cawley & Talbot (2010): ver `protocolo-evaluacion.md` y `etapa4-objetivo2-prueba.md`.
- Saerens et al. (2002): corrección por prior (Etapa 8), ver `etapa6-objetivo4-desbalance.md`.
- Curso SI7011 (`6ebcff2`): 2.3, 2.5, 2.6; diapositivas S02.
- No se encontró literatura Q2+ sobre búsqueda de hiperparámetros con un único conjunto de validación por pozos en litofacies.
