# Etapa 7, objetivo 2 — Incorporar la penalización entre clases dentro de la función de pérdida (trabajo paralelo)

Estado: **CERRADO** (sesión 27, 2026-11-21). Trabajo paralelo, no oficial (reglas de la sesión 18). Productos en `paralelo/etapa7/penalizacion/`; MLflow `paralelo-etapa7`, `oficial = false`. Nada en `equipo/`; sin `evaluate_test`; sin predicciones sobre la prueba.

**Resumen:**

| elemento | resultado |
|---|---|
| pérdida | por fila CE + λ·Σⱼ pⱼ·A[y, j] (costo esperado bajo la softmax con la matriz de FORCE), **λ = 1 fijo**, mismo contrato de la sesión 25 |
| controles de la pérdida | logits nulos = ln 12 + Σ π̃·ā = 5.475697 (exacto); pliegue 0 5.4684; λ = 0 = `weighted_ce`; `gradcheck` y gradiente analítico (4e-19); relleno sin gradiente; pérdidas iniciales 5.482 (CNN) y 5.473 (BiLSTM); lote fijo 3.47 → 0.004 |
| CNN con penalización (s0 / s1 / s2) | −0.6515 / −0.6363 / −0.6275; media −0.6385 (sin penalización −0.6464) |
| BiLSTM con penalización (s0 / s1 / s2) | −0.6090 / −0.6644 / −0.6940; media −0.6558 (sin −0.6809) |
| contraste declarado (media de semillas por pozo) | CNN +0.0079 [−0.037, +0.048], no real (10/10); BiLSTM +0.0251 [−0.006, +0.066], no real (12/8) |
| decisión | **la penalización no se adopta en ninguna arquitectura**; candidatas = `cnn_s0` y `bilstm_s0` del objetivo 1; el objetivo 3 elige α sobre la CE sola |
| mecanismo | el costo por error no baja (2.57–2.63 con y sin; logística 2.85); baja algo la tasa de error |
| productos | 6 `.pt` con contrato, predicciones, historias, `evaluate_pliegue0_*`, `config_penalizacion.json` (`7390b3c3`), `resumen_pliegue0_penalizacion.csv` (`d7beb6a2`), `contraste_con_sin.json` (`401bab4c`), `mlflow_run_ids.json`; MLflow `cnn-dilatada-penalizacion` `a1389a3c…` y `bilstm-penalizacion` `e57e3a94…` |
| controles | 1–7 cumplidos; sin alarma de fuga ni atajo de posición |

## Revisión inicial (sesión 27)

- Hoja de ruta: el objetivo pide incorporar la penalización en la pérdida; la sesión 16 la dejó "opcional, la métrica no cambia". Lectura: la pérdida con penalización se implementa y evalúa siempre; su adopción para el modelo final la decide un contraste declarado (abajo). Fuera de este objetivo: arquitecturas (objetivo 1, cerrado), α ∈ {0, 0.5} y sensibilidades 231/471 (objetivo 3, D4), contrastes D6 y filas `familia = profundo` (objetivo 4), calibración y regla de costo mínimo (Etapa 8).
- Repositorios clonados el 2026-11-21: curso `EAFIT-IA/si7011-DeepLearning` sin cambios (`6ebcff2`); equipo `juanjo2684/force2020-litofacies` sin cambios (`58c34af`): sin Etapas 6–7 oficiales, sin rama paralela, sin `mlflow` en `requirements.txt`.
- Curso de Aprendizaje Profundo: entropía cruzada (S01), pérdida inicial ≈ ln C (S02), "sobreajustar un lote" como diagnóstico (2.4), pesos por clase como opción (2.6), parada temprana (2.3), MLflow (2.5), checkpoint con contrato (2.6). **No trata pérdidas sensibles al costo** (búsqueda en todo el repositorio: sin matriz de costos, costo esperado ni pérdida por pares). Estadística §7.7: C(j|i), error total con costos (7.105), regla de Bayes con costos; la pérdida propuesta es su relajación diferenciable. Sistemas de Aprendizaje Automático: sin material.
- Matriz (verificada contra el repositorio de FORCE): Coal → Shale = 3.25, no es un error barato (el continuo vale 2–2.375); ā_c (media de la fila c, con la diagonal) entre 2.74 (Marl) y 3.49 (Halite).

## Inconsistencias registradas

1. `predict_val_mosaic`, `tiles_ds`, `finish_run`, `MAKERS`, `TRAIN_CFG`, `ALARM`, `runs` y `trained` solo existen en las celdas 4–5 de la 7.1, que reentrenan; la lista de reinicio de la bitácora (1, 2, 2b, 3) no los da. Se redefinió lo necesario en celdas nuevas de la 7.2 (`predict_mosaic_pen`, `finish_run_pen`, `PEN_MAKERS`, `PEN_TRAIN_CFG`, `PEN_ALARM`).
2. `run_training` tiene fijas `weighted_ce` y `val_loss`; `finish_run` escribe `{arch}_s{seed}.pt` en `paralelo/etapa7/`: reutilizarlas sobrescribiría los productos del objetivo 1. Se escribieron funciones nuevas con nombres `*_pen_s*` y carpeta propia (control 7: objetivo 1 intacto).
3. "La matriz castiga poco Coal → Shale" (sesión 26) es imprecisa: 3.25. Se razonó que el término de costo desalentaría predecir Coal; el resultado lo contradijo en la CNN (ver resultados).
4. Hoja de ruta ("incorporar") frente a la sesión 16 ("opcional"): resuelto con la regla de adopción del contraste.
5. El notebook adjunto no traía contadores de ejecución (orden no verificable); las salidas coincidían con lo documentado.

## Decisiones (aprobadas por Juan José el 2026-11-21)

| # | decisión | valor | criterio |
|---|---|---|---|
| P1 | forma de la pérdida | por fila: ℓ = CE + λ·Σⱼ pⱼ·A[y, j], p = softmax; **λ = 1 fijo, declarado, sin búsqueda** | el segundo término es el costo esperado de la métrica bajo la softmax, en sus unidades; λ = 1 no se elige con el pliegue 0 (D4 intacto). Costo esperado solo: gradiente nulo con errores seguros y probabilidades degeneradas. Etiquetas suaves desde la matriz: requieren temperatura (hiperparámetro libre) |
| P2 | arquitecturas y semillas | CNN dilatada y BiLSTM del objetivo 1; semillas 0–2; candidata = semilla 0 | mismas arquitecturas, entrenamiento y semillas; cambia solo la pérdida (sesión 26) |
| P3 | contrato de la pérdida | mismos pesos por aparición (`row_w` × peso por pozo × v, α = 0), `reduction = "none"`, lote = Σ w·ℓ / (B·K), K = N/5,563; y = −100 aporta 0 en los dos términos; nunca `CrossEntropyLoss(weight=...)` | sesión 25 |
| P4 | qué queda igual | arquitecturas, AdamW 1e-3 / 1e-2, lote 32, recorte 1.0, hasta 60 épocas, paciencia 8, α = 0, cabeza × 0.1 y sesgo 0 (D7), predicción por sub-tramo completo | objetivo 1 |
| P5 | parada temprana | la misma pérdida compuesta sobre el pliegue 0, un voto por pozo (peso 1/(20·n_pozo)), sin pesos de clase; se registra también la CE de validación por época; la principal por época se registra y no decide | regla del objetivo 1: parar con la pérdida que se entrena. Consecuencia declarada: criterio más cercano a la métrica → cifra del pliegue 0 algo más optimista |
| P6 | predicción y productos | sub-tramo completo; regla del mosaico de la BiLSTM reaplicada sin etiqueta (concordancia s0 ≥ 0.98 → completo); productos en `paralelo/etapa7/penalizacion/` con nombres `cnn_pen_s*`, `bilstm_pen_s*`; MLflow `paralelo-etapa7`, madres `cnn-dilatada-penalizacion` y `bilstm-penalizacion` con 3 hijas, tags `oficial = false`, `objetivo = 2`, `perdida`, `lambda = 1`, huella de la matriz | sin sobrescribir el objetivo 1 |
| P7 | cómputo | GPU T4; ~20–25 min estimados; sin AWS | el término extra es una matriz 12×12 |

Lectura teórica (derivación de Claude, verificada numéricamente; no de una fuente): con q = p(clase | x) verdadera y cⱼ = Σᵢ qᵢ A[i, j], el minimizador de la pérdida esperada es pⱼ = qⱼ / (μ + cⱼ) con μ tal que Σ p = 1: inclina las probabilidades hacia las rocas de menor costo esperado entre las plausibles y nunca crea masa en clases con qⱼ = 0 (ejemplo: q(Ss, SsSh, Sh) = (0.30, 0.30, 0.40) → p = (0.24, 0.37, 0.39)). **Los resultados no mostraron este mecanismo** (ver abajo): vale para el óptimo con la distribución verdadera, no describe a una red con parada temprana validada en 20 pozos.

## Prerregistro (escrito antes de ejecutar código; no se modificó después)

### Datos y frontera
- Se parte de las celdas 1–4 (y 6) de la 6.1, 1–2 de la 6.2, 1–3 de la 6.4 y 1, 2, 2b, 3 de la 7.1. Ninguna carga nueva con etiqueta; ninguna celda lee el curado, el consolidado ni el sellado. Las predicciones del objetivo 1 se leen de `paralelo/etapa7/pred_pliegue0_*.parquet` y se verifican contra las huellas de `config.json`.
- Parámetros ajustados solo con `X_tr`/`Y_tr`/`W_tr` (5,563 entradas de los pliegues 1–4). La etiqueta del pliegue 0 solo en la pérdida de parada, en `evaluate` y en el contraste declarado. La matriz es fija y externa (`c312481a`). Sin pasos hacia adelante sobre la prueba.
- Nombres del notebook que no se reutilizan (además de los del objetivo 1): `cost`, `pen`, `A`, `runs`, `trained`, `finish_run`, `run_training`, `val_loss`, `ALARM`, `MAKERS`, `TRAIN_CFG`.
- Nada de lo observado mueve W, L, S, m, G_max, α, la representación, las arquitecturas ni λ.

### Controles de aceptación
1. **Pérdida con logits nulos**: época de entrenamiento = ln 12 + Σ_c π̃_c·ā_c ≈ 5.4757 (valor exacto con `pi_w`, tolerancia 1e-6); pliegue 0 = ln 12 + Σ w_val·ā_y; con λ = 0 la pérdida coincide con `weighted_ce` (dif. < 1e-6).
2. **Gradiente**: `torch.autograd.gradcheck` en float64; autograd = fórmula analítica ∂ℓ/∂z_k = p_k − 1[k = y] + λ·p_k·(A[y, k] − Σⱼ pⱼ A[y, j]) (dif. < 1e-10); gradiente nulo en el relleno.
3. **Pérdida inicial** con la cabeza D7 (CNN y BiLSTM, semilla 0) dentro de 5.4757 ± 0.15.
4. **Sobreajustar un lote** (curso 2.4): la pérdida baja a < 10% de su valor inicial en ≤ 300 pasos (CNN).
5. **Frontera**: entradas de entrenamiento solo en los pliegues 1–4; ninguna empieza en el pliegue 0.
6. **Equivalencias con los modelos entrenados** (semilla 0): CNN recortes = sub-tramo completo < 1e-10 (float64); BiLSTM empaquetada = secuencia sola < 1e-6; recarga desde Drive idéntica; cada fila del pliegue 0 predicha una vez con claves = las del objetivo 1.
7. **Cierre**: `scan_notebook` limpio después de `# 5.`; 5 ensayos sin `registro_prueba.json`; `equipo/` con los mismos 7 archivos; `tabla_comparativa.csv` (`a0c92481`), productos de la Etapa 6 y del objetivo 1 con sus huellas.

### Contraste declarado (se ejecuta en este objetivo)
- **Con penalización − sin penalización**, uno por arquitectura, pliegue 0, diferencia pareada por pozo (`paired_difference`) sobre el **puntaje por pozo promediado entre las semillas 0–2** de cada pérdida. La comparación s0 − s0 se reporta solo como descripción.
- **Regla de adopción**: se adopta para una arquitectura solo si la diferencia es real (IC 95% excluye 0) y positiva; en otro caso (incluido empate) queda la pérdida sin penalización. La candidata sigue siendo la semilla 0 de la pérdida adoptada.
- **Objetivo 3**: α se elige sobre la pérdida adoptada; si se adoptara la penalización, la combinación α = 0.5 + penalización quedaba declarada como la única combinación.
- Los contrastes D6 (objetivo 4) no cambian.

### Predicciones (antes de correr; confianza baja)

| magnitud | predicción |
|---|---|
| CNN con penalización, s0 | −0.63, rango [−0.72, −0.55] |
| BiLSTM con penalización, s0 | −0.68, rango [−0.80, −0.58] |
| con − sin, media de semillas | +0.01, rango [−0.03, +0.05]; probablemente no real |
| F1 macro | 0.26–0.35 |
| exhaustividad Sandstone/Shale | sube: CNN 0.38–0.50; BiLSTM 0.20–0.35 |
| exhaustividad Sandstone y Shale | bajan algo |
| exhaustividad Coal | ≤ objetivo 1 |
| mejor época | 2–8 |
| concordancia mosaico (BiLSTM s0) | ≥ 0.97 |

### Reglas de lectura
- **Alarma de fuga**: principal del pliegue 0 > −0.35 → se detiene y se busca fuga.
- Si `borde` o `sin_ventana` salen mejor que `interior`, se revisa primero el atajo de posición.
- Halite, Anhydrite y `SGR` no juzgables en el pliegue 0. La cifra del pliegue 0 tras la parada es optimista (más que en el objetivo 1, P5).
- Un control fallido detiene el objetivo; cualquier cambio después de ver el pliegue 0 se marca "posterior al prerregistro".

## Resultados

Todos los bloques con teoría previa (intuición, ejemplo de 5 datos, esquema). Código del bloque 1 probado antes con datos sintéticos en CPU (PyTorch y copias exactas de las arquitecturas); la lógica del bloque 4 probada con predicciones sintéticas y el `metricas.py` del repositorio; los bloques 2, 3 y 5 no se probaron antes (copias adaptadas de celdas de la 7.1 que ya habían corrido).

### Bloque 1 — pérdida y controles (celda 1 de la 7.2)
- Control 1: época de entrenamiento con logits nulos 5.475697 = valor exacto; pliegue 0 5.4684 = 5.468401; λ = 0 igual a `weighted_ce`.
- Control 2: `gradcheck` `True`; autograd frente a la fórmula analítica 4.3e-19; relleno sin gradiente.
- Control 3: pérdida inicial CNN 5.4823, BiLSTM 5.4733 (± 0.15).
- Control 4: lote fijo 3.4674 → 0.1038 (paso 100) → 0.0040 (paso 300). El valor inicial 3.47 es la pérdida de un solo lote, cuyos pesos no promedian 1 (rango por lote 1.2–6.6, sesión 25).

### Bloque 2 — entrenamiento y CNN (celda 2)
- Control 5: todas las entradas en los pliegues 1–4; ninguna en el pliegue 0.
- cnn_pen_s0: mejor época 6 de 14 (la CE de validación habría elegido la 3), principal −0.6515, pesos `292a0e23`; cnn_pen_s1: 8 de 16 (CE: 2), −0.6363, `a97ee3e1`; cnn_pen_s2: 6 de 14 (CE: 1), −0.6275, `ed3ae4aa`. ~1.0–1.3 min por semilla. Recarga idéntica en las tres.
- Control 6 (CNN entrenada, s0): 0.0.
- Hallazgo: con la pérdida compuesta la CNN para en las épocas 6–8; la CE de validación ya sube desde la 1–3. El término de costo sigue bajando mientras la CE empeora (la red gana confianza mientras pierde calibración).

### Bloque 3 — BiLSTM y mosaico (celda 3)
- bilstm_pen_s0: mejor época 6 de 14 (CE: 6), −0.6090, `2217c7e2`; bilstm_pen_s1: 5 de 13 (CE: 5), −0.6644, `4bfed7f7`; bilstm_pen_s2: 4 de 12 (CE: 2), −0.6940, `ac3ae0be`. ~4.4–6.7 min por semilla (las primeras épocas de s0 tardaron 45–54 s, luego ~22 s). Recarga idéntica.
- Mosaico: 715 núcleos, todas las filas del pliegue 0 cubiertas, ninguna fuera; control positivo con la CNN 0.0.
- Concordancia completo/mosaico: s0 0.9917 (borde 0.9953, interior 0.9915, sin ventana 1.0), s1 0.9913, s2 0.9967. **Regla (s0 ≥ 0.98): sub-tramo completo.**
- Control 6 (BiLSTM entrenada, s0): 8.9e-15.

### Bloque 4 — evaluación y contraste declarado (celda 4)
- Control 6: claves del pliegue 0 idénticas en las 12 predicciones; huellas de las predicciones del objetivo 1 (`config.json`) y del objetivo 2 (`runs_pen`) coincidentes.

| modelo | principal [IC 95%] | F1 macro | exactitud | tasa de error | costo por error | interior | borde | sin ventana |
|---|---|---|---|---|---|---|---|---|
| cnn_s0 | −0.6366 [−0.730, −0.547] | 0.339 | 0.755 | 0.245 | 2.572 | −0.607 | −0.998 | −0.842 |
| cnn_pen_s0 | −0.6515 [−0.769, −0.550] | 0.360 | 0.770 | 0.231 | 2.598 | −0.613 | −1.115 | −0.858 |
| cnn_s1 | −0.6762 | 0.291 | 0.757 | 0.243 | 2.616 | −0.647 | −1.080 | −0.899 |
| cnn_pen_s1 | −0.6363 | 0.372 | 0.769 | 0.231 | 2.600 | −0.602 | −1.066 | −0.914 |
| cnn_s2 | −0.6264 | 0.342 | 0.769 | 0.231 | 2.612 | −0.597 | −1.051 | −0.857 |
| cnn_pen_s2 | −0.6275 | 0.397 | 0.776 | 0.224 | 2.618 | −0.606 | −0.973 | −0.875 |
| bilstm_s0 | −0.6921 [−0.836, −0.570] | 0.296 | 0.758 | 0.243 | 2.630 | −0.662 | −1.030 | −0.872 |
| bilstm_pen_s0 | −0.6090 [−0.714, −0.515] | 0.306 | 0.775 | 0.225 | 2.628 | −0.573 | −1.007 | −0.850 |
| bilstm_s1 | −0.6508 | 0.293 | 0.771 | 0.229 | 2.621 | −0.621 | −1.123 | −0.892 |
| bilstm_pen_s1 | −0.6644 | 0.300 | 0.765 | 0.235 | 2.604 | −0.637 | −1.118 | −0.905 |
| bilstm_s2 | −0.6998 | 0.284 | 0.752 | 0.248 | 2.610 | −0.673 | −1.140 | −0.871 |
| bilstm_pen_s2 | −0.6940 | 0.269 | 0.760 | 0.241 | 2.629 | −0.663 | −1.125 | −1.060 |
| logística | −0.8201 [−1.018, −0.652] | 0.258 | 0.741 | 0.259 | 2.853 | −0.794 | −1.091 | −0.949 |
| constante | −1.0718 [−1.290, −0.888] | 0.088 | 0.659 | 0.341 | 3.025 | −1.056 | −1.267 | −1.550 |

(puntaje por filas = −tasa de error × costo por error)

- Alarma (> −0.35): no. Atajo de posición: en ninguna corrida `borde` o `sin_ventana` es mejor que `interior`.
- **Contraste declarado** (media de semillas por pozo): CNN +0.0079 [−0.0366, +0.0476], no real, gana con 10 / sin 10; BiLSTM +0.0251 [−0.0055, +0.0658], no real, 12 / 8. **Regla de adopción: no se adopta en ninguna arquitectura.**
- Descriptivo (no decide): CNN s0 − s0 −0.0149 [−0.087, +0.057]; BiLSTM s0 − s0 +0.0831 [+0.012, +0.179], "real", 13 / 7. Ilustra por qué se prerregistró la media de semillas: la s0 de la BiLSTM fue la peor semilla del objetivo 1 y la mejor del objetivo 2.
- Exhaustividad por clase (s0 sin → con; media de semillas sin → con):

| clase | CNN s0 | CNN media | BiLSTM s0 | BiLSTM media | logística |
|---|---|---|---|---|---|
| Sandstone | 0.658 → 0.714 | 0.680 → 0.702 | 0.661 → 0.645 | 0.649 → 0.623 | 0.518 |
| Sandstone/Shale | 0.343 → 0.209 | 0.248 → 0.215 | 0.161 → 0.295 | 0.251 → 0.258 | 0.025 |
| Shale | 0.903 → 0.928 | 0.921 → 0.930 | 0.922 → 0.935 | 0.922 → 0.939 | 0.982 |
| Marl | 0.158 → 0.123 | 0.085 → 0.138 | 0.180 → 0.131 | 0.083 → 0.067 | 0.000 |
| Limestone | 0.540 → 0.586 | 0.576 → 0.612 | 0.669 → 0.680 | 0.654 → 0.631 | 0.341 |
| Chalk | 0.041 → 0.000 | 0.014 → 0.000 | 0.000 → 0.000 | 0.000 → 0.016 | 0.000 |
| Tuff | 0.087 → 0.167 | 0.039 → 0.142 | 0.002 → 0.000 | 0.001 → 0.000 | 0.000 |
| Coal | 0.063 → 0.212 | 0.140 → 0.352 | 0.000 → 0.000 | 0.000 → 0.000 | 0.259 |
| Dolomite | 0 | 0 | 0 | 0 | 0 |

Lectura:
1. **Sin ganancia real**: +0.008 (CNN) y +0.025 (BiLSTM) en la media de semillas, dentro del ruido entre semillas (~0.05). La penalización no entra al modelo final.
2. **El mecanismo esperado no aparece**: el costo por error no cambia (2.57–2.63 con y sin; 2.85 la logística); lo que baja es la tasa de error (exactitud media de la CNN 0.760 → 0.771). La penalización no desplazó los errores hacia rocas vecinas.
3. **Confusión declarada en la CNN**: la pérdida compuesta hizo parar en las épocas 6–8 frente a 2–3 (la CE habría elegido 1–3); con este diseño no se separa el efecto del término de costo del de entrenar más épocas. En la BiLSTM las épocas casi coinciden (la CE habría elegido igual en s0 y s1).
4. **Coal mejora en la CNN** (media 0.140 → 0.352) y Tuff también, contra lo razonado en la revisión inicial; sin explicación verificada (la candidata es el entrenamiento más largo). La BiLSTM sigue absorbiendo el carbón (0).
5. Para usar la matriz de costos queda la regla de costo mínimo sobre probabilidades calibradas (Etapa 8), aplicada a los modelos con CE.

### Revisión de las predicciones

| predicción | resultado | estado |
|---|---|---|
| CNN s0 en [−0.72, −0.55] | −0.6515 | cumple |
| BiLSTM s0 en [−0.80, −0.58] | −0.6090 | cumple (lado optimista) |
| con − sin +0.01, probablemente no real | +0.008 y +0.025, no reales | cumple |
| F1 macro 0.26–0.35 | CNN 0.360–0.397; BiLSTM 0.269–0.306 | **falla en la CNN** |
| Sandstone/Shale sube | CNN baja (0.248 → 0.215); BiLSTM ~igual (0.251 → 0.258) | **falla** |
| Sandstone y Shale bajan | Shale sube en ambas | **falla** |
| Coal ≤ objetivo 1 | CNN 0.140 → 0.352 | **falla en la CNN** |
| mejor época 2–8 | 4–8 | cumple |
| concordancia ≥ 0.97 | 0.9917 | cumple |

Fallan las predicciones del mecanismo, basadas en la derivación del óptimo con la distribución verdadera.

### Bloque 5 — productos, MLflow y cierre (celdas 5a, 5b, 5c)
- 5a: `paralelo/etapa7/penalizacion/config_penalizacion.json` (**`7390b3c3`**: entrenamiento, pérdida, λ, arquitecturas, huella de la matriz, modo de predicción, concordancias, adopción, corridas con huellas), `resumen_pliegue0_penalizacion.csv` (**`d7beb6a2`**), `contraste_con_sin.json` (**`401bab4c`**: regla, contrastes y adopción) y `evaluate_pliegue0_<modelo>.json` de las 6 corridas.
- 5b (**ejecutada una vez; no re-ejecutar**): experimento `paralelo-etapa7`; madres `cnn-dilatada-penalizacion` `a1389a3c77334077bc4fbe80376323cb` y `bilstm-penalizacion` `e57e3a94bd1d40fe914332bfb059c639` (métricas de la s0, media y rango de semillas, contraste, tag `adoptada = false`); hijas `cnn_pen_s0` `6137aee0aa7145088596cb0b71c265a3`, `cnn_pen_s1` `778c55155d8a4893a9562d02c87a915f`, `cnn_pen_s2` `0bfdac177d2547c991879d8097938b93`, `bilstm_pen_s0` `ddbc21a330c343f080bafabd135ac3ce`, `bilstm_pen_s1` `dea18a1fb12e4abb9afd4f302aaeffe3`, `bilstm_pen_s2` `88fd01e30762472da134f15cbbd55386` (métricas por época con `val_ce`, `evaluate_pliegue0.json`, `.pt`, predicciones e historia; tags `pesos_sha256` y `pred_sha256`); `penalizacion/mlflow_run_ids.json`.
- 5c, **control 7 cumplido**: `scan_notebook` limpio; 5 ensayos sin `registro_prueba.json`; `equipo/` con los mismos 7 archivos; `tabla_comparativa.csv` intacta; Etapa 6 intacta; `.pt` y predicciones del objetivo 1 con sus huellas; productos del objetivo 2 con sus huellas; sin variables de prueba en memoria.

**Objetivo 2 cerrado**: controles 1–7 cumplidos; contraste ejecutado; penalización no adoptada.

### Productos de la hoja de ruta que aporta este objetivo

| producto (Etapa 7) | aporte del objetivo 2 | estado |
|---|---|---|
| modelos entrenados y versionados, con sus configuraciones registradas | 6 `.pt` con contrato (pérdida, λ, huella de la matriz) y sha256; `config_penalizacion.json` | cumplido |
| tabla comparativa completa | `resumen_pliegue0_penalizacion.csv` descriptivo; las filas de `tabla_comparativa.csv` van en el objetivo 4 (solo para los modelos adoptados) | parcial (objetivo 4) |
| registro de experimentos que permita reproducir cualquier resultado | `paralelo-etapa7` (madres e hijas con métricas por época, contraste, artefactos y huellas) | cumplido para este objetivo |

## Implicaciones para los objetivos y etapas siguientes

- **Objetivo 3**: α ∈ {0, 0.5} sobre la CE sola (pérdida del objetivo 1), en las dos arquitecturas; la combinación α = 0.5 + penalización no se corre. Candidatas: `cnn_s0` y `bilstm_s0`.
- **Objetivo 4**: contrastes D6 sobre los modelos finales del objetivo 1 (o 3); los modelos con penalización pueden aparecer en la tabla como fila descriptiva, sin contraste nuevo.
- **Etapa 8**: la matriz de costos entra por la regla de costo mínimo sobre probabilidades calibradas de los modelos con CE (las del objetivo 1 están guardadas con 12 columnas). Las probabilidades de los modelos con penalización están inclinadas: no usarlas para la regla de costo mínimo sin calibrar. El carbón absorbido sigue siendo el defecto principal de la BiLSTM.
- **Informe**: resultado negativo con mecanismo medido (costo por error constante) y confusión declarada (parada más tarde en la CNN); fuera del alcance separar ambos efectos (exigiría una variante no prerregistrada).
- **Equipo**: si la Etapa 7 oficial prueba la matriz en la pérdida, este resultado sirve de contraste (no aporta en el pliegue 0 con estas arquitecturas).

## Celdas del notebook (sección 7.2, todas nuevas)

1. `PEN_T`, `LAMBDA_COST`, `pen_rows`, `pen_ce`, `val_loss_pen`, `epoch_loss`; controles 1–4. Se puede repetir.
2. `PEN_DIR`, `PEN_ALARM`, `PEN_TRAIN_CFG`, `PEN_MAKERS`, `PEN_SHA`, `run_training_pen`, `finish_run_pen`, `runs_pen`, `trained_pen`; control 5; entrenamiento CNN (3 semillas); control 6. **Reentrena y reescribe** `.pt` y predicciones.
3. Entrenamiento BiLSTM (3 semillas), mosaico (`pen_tiles`, `predict_mosaic_pen`), regla (`PEN_LSTM_MODE`), control 6. **Reentrena**, como la 2.
4. Evaluación (`evals_pen`, `summ_pen`), alarma, atajo, contraste (`contrasts_pen`, `adopt_pen`), por clase. Necesita `runs_pen` (sus huellas también están en `config_penalizacion.json`, clave `corridas`).
5a. Productos (se puede repetir). 5b. MLflow (**ejecutada una vez; no re-ejecutar**). 5c. Cierre (control 7; se puede repetir).

**Re-ejecución en una sesión nueva**: entorno con GPU; celdas 1–4 (y 6) de la 6.1, 1–2 de la 6.2, 1–3 de la 6.4, 1, 2, 2b y 3 de la 7.1 y 1 de la 7.2; para reutilizar los modelos, cargar los `.pt` de `penalizacion/` con `make_cnn`/`make_bilstm` y `load_state_dict` y reconstruir `runs_pen` desde `config_penalizacion.json` en lugar de correr la 2 y la 3.

## Bibliografía (cuartiles no verificados)
- Ho, Y. & Wookey, S. (2020). The real-world-weight cross-entropy loss function: modeling the costs of mislabeling. *IEEE Access* 8, 4806–4813. DOI 10.1109/ACCESS.2019.2962617 (verificado).
- Khan, S. H., Hayat, M., Bennamoun, M., Sohel, F. A. & Togneri, R. (2018). Cost-sensitive learning of deep feature representations from imbalanced data. *IEEE TNNLS* 29(8), 3573–3587. DOI 10.1109/TNNLS.2017.2732482 (verificado).
- Zhou, Z.-H. & Liu, X.-Y. (2006). Training cost-sensitive neural networks with methods addressing the class imbalance problem. *IEEE TKDE* 18(1), 63–77 (existencia verificada; DOI 10.1109/TKDE.2006.17 de memoria, no verificado). Concluye que el aprendizaje sensible al costo multiclase es más difícil que el binario: coherente con el resultado.
- Galdran, A., Dolz, J., Chakor, H., Lombaert, H. & Ben Ayed, I. (2020). Cost-sensitive regularization for diabetic retinopathy grading from eye fundus images. MICCAI 2020, LNCS 12265, 665–674. DOI 10.1007/978-3-030-59722-1_64 (verificado; congreso, fuera de Q2: origen de la forma CE + término de costo).
- Shumway & Stoffer, §7.7. Curso SI7011 (`6ebcff2`): S01, S02, 2.3–2.6.
- No se encontró literatura Q2+ que use la matriz de FORCE dentro de la pérdida.
