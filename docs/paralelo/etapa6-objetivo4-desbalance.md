# Etapa 6 — Objetivo específico 4: estrategia frente al desbalance de clases (CERRADO, 2026-11-21) y cierre de la Etapa 6 paralela

Sesión 25, 2026-11-21, con Claude. Sección 6.4 del notebook del custodio. **Trabajo paralelo, no oficial**: la Etapa 6 oficial la desarrolla el equipo. Reglas de la sesión 18: nada en `equipo/`, todo en `paralelo/etapa6/`, sin `evaluate_test` ni en ensayo, sin predicciones sobre los pozos de prueba, MLflow propio (`paralelo-etapa6`) con `oficial = false`, rama propia en el repositorio.

**Resumen:**

| elemento | resultado |
|---|---|
| mecanismo | ponderación de la pérdida; sin muestreo |
| peso por pozo | igualación completa: (N/P)/n_p, N = 952,180, P = 76; n_p de 2,040 a 25,131 filas (razón 12.3); tamaño efectivo 0.62 de N |
| peso por clase | v_c ∝ π̃_c^(−α), π̃ = proporción por pozo promediada (pliegues 1–4); α = 0 por defecto, α ∈ {0, 0.5} para la Etapa 7; Basement no elegible (peso de Shale) |
| α = 0.5 | razón de pesos 21.5 (Anhydrite 11.9, Dolomite 10.5, Coal 8.0, Halite 5.3, Shale 0.55); tamaño efectivo 0.35 de N |
| contrato de la pérdida | `reduction = "none"`; lote = Σ w·CE / (B·K), K = N/5,563; no `CrossEntropyLoss(weight=...)`; época con logits nulos = ln 12 exacto |
| productos | `paralelo/etapa6/desbalance.json` (`2594dff2`); MLflow `paralelo-etapa6` / `desbalance` `b42771c454b84aa995d5fcbbcda3da27` |
| controles | los 7 cumplidos; las 5 predicciones cumplidas |
| cierre de la Etapa 6 | K1–K3 (15 controles) cumplidos; `paralelo/etapa6/cierre_etapa6.json` (`ba5a13db`); MLflow `cierre-etapa6` `7b8c1d95f7db4c928cccfdb60e5ad7d4` |

## Estado de partida (revisión de la sesión 25)

- Notebook: 262 celdas; 6.1 (238–245), 6.2 (247–252) y 6.3 (254–260) completas con salidas iguales a sus documentos; encabezado `## 6.4` (261) sin celdas de código. Contador 13 ausente en la 6.2 (celda de MLflow insertada después; sin consecuencia).
- Repositorio del equipo (clonado el 2026-11-21): `main` = `58c34af`, ramas `main` y `etapa4-completa`; sin Etapa 6 oficial, sin rama paralela, sin `mlflow` en `requirements.txt`. Curso de Aprendizaje Profundo sin cambios (`6ebcff2`).
- Curso de Aprendizaje Profundo: 2.6 y 3.6 (con desbalance la exactitud engaña; F1 macro), 2.6 (pesos por clase en `CrossEntropyLoss` como uno de los experimentos opcionales, sin desarrollar), S02 (pérdida inicial ≈ ln C). No trata muestreo ponderado (`WeightedRandomSampler`), focal loss, número efectivo ni corrección por prior; calibración "Not covered" (plan de S06).
- Estadística §7.7: regla de Bayes (7.106–7.107), posterior ∝ π_i·p_i(x); costos C(j|i) sobre P(j|i) (7.105). Un peso de clase w_c en la pérdida equivale a entrenar con prior w_c·π_c: es el mecanismo que convirtió al HMM A (división por el prior) en un clasificador "balanceado" castigado por la matriz.
- Sistemas de Aprendizaje Automático: sin material en el proyecto.

### Inconsistencias registradas

1. El protocolo (§3, §9) dice "pesos de clase ajustados dentro de cada pliegue"; en aprendizaje profundo hay un solo ajuste (pliegues 1–4). Misma precisión que la inconsistencia 4 del objetivo 1.
2. "Peso final = (1/cobertura) × pozo × clase" (sesiones 22–24) no dice sobre qué distribución se calcula el peso de clase. Se precisa: sobre la distribución ya ponderada por pozo (π̃), para que los dos pesos no interactúen.
3. La sesión 16 registró que el curso de Aprendizaje Profundo "no trata pérdida ponderada"; el notebook 2.6 sí menciona los pesos por clase como opción (sin desarrollarla).
4. Los pozos por clase dependen de la población: Etapa 1 (118 pozos, cualquier fila: Halite 4, Anhydrite 10, Chalk 15), partición (≥ 8 filas: 4, 9, 14), validación cruzada (96 pozos) y pliegues 1–4 (Halite 2, Anhydrite 7, Chalk 10, Basement 1, Dolomite 29, Coal 39, Tuff 44, Marl 58; confirmado en el bloque 2). Solo valen los de los pliegues 1–4.
5. `y_all` y `pool[LITH]` contienen la etiqueta del pliegue 0 (el pool se cargó con etiqueta en la 6.1): todo cálculo de clase se enmascara con `in_train` (control 1).
6. La bitácora (sesión 23) dice que "la suma por pozo de `row_w` es su número de filas de entrenamiento". Es cierto para el peso **acumulado** al recorrer las entradas (cada fila suma 1, control 3 del objetivo 2), no para el arreglo `row_w` sumado por filas: **verificado en el bloque 1, ese cociente va de 0.502 a 0.685**. El peso por pozo usa el número de filas de entrenamiento del pozo (= peso acumulado).
7. Pendiente de la sesión 18 resuelto: el artículo de PMC (PMC10703903) es *Scientific Reports* 13:21622 (2023), DOI 10.1038/s41598-023-49080-7 (verificado).
8. Nombres del notebook que no se reutilizan: `C` (42 canales), `w`, `tab`, `tr`, `d`, `k`, `short`, `cnt`, `s`, `e`, `g`, `G`, `h`, `share`, `top`, `acc`.

## Decisiones (aprobadas por Juan José el 2026-11-21)

| # | decisión | valor | criterio |
|---|---|---|---|
| 1 | mecanismo | ponderación de la pérdida; sin muestreo (ni de recortes, ni de pozos, ni de clases) | con etiquetado alineado un recorte mezcla clases (muestreo por clase mal definido); muestrear pozos con reemplazo repite los pocos recortes de los pozos cortos; el peso entra exacto por `WeightedMarginCrops` sin código nuevo de `Dataset` |
| 2 | peso por pozo | igualación completa, fija: well_w(p) = (N/P)/n_p, n_p = filas de entrenamiento del pozo p, N = 952,180, P = 76 | la métrica principal pesa cada pozo igual (estimando: pozo nuevo); media por fila = 1 |
| 3 | peso por clase | v_c ∝ π̃_c^(−α), π̃_c = (1/P)·Σ_p n_pc/n_p con la etiqueta de los pliegues 1–4; normalizado para Σ_c π̃_c·v_c = 1; α = 0 por defecto | π̃ es la distribución que ve la pérdida tras el peso por pozo; α = 1 descartado (HMM A); número efectivo descartado (β a ajustar; no ataca la falta de pozos) |
| 4 | clases con < 2 pozos de entrenamiento (Basement) | se quedan en la pérdida con el peso de la clase elegible más frecuente (nunca se sobreponderan); clase elegible = ≥ 8 filas (`MIN_ROWS`) en ≥ 2 pozos (`MIN_WELLS`) | ningún peso crea pozos; Basement no evaluable |
| 5 | hiperparámetro para la Etapa 7 | solo α ∈ {0, 0.5}, elegido en el pliegue 0 por la métrica principal; empate o mejora no real → 0; F1 macro siempre reportado. Halite y Anhydrite no se pueden juzgar en el pliegue 0 (límite declarado) | evidencia previa en contra de pesos fuertes; búsqueda mínima con 20 pozos |
| 6 | contrato de la pérdida | pérdida por fila con `reduction = "none"`; peso final por aparición = `row_w` × well_w × v_y; pérdida del lote = Σ w·ℓ / (B·K), K = N/5,563 ≈ 171.16 (constante); **no** `CrossEntropyLoss(weight=...)` (renormaliza por lote); con α = 0.5, restar log v_c a los logits antes de calibrar (Etapa 8; Saerens et al., 2002) | la media en una época es exactamente el riesgo ponderado |

**Queda para la Etapa 7**: penalización entre clases dentro de la pérdida (si se combina con α = 0.5, declararlo); elección de α en el pliegue 0; tamaño de lote y tasa de aprendizaje ante el ruido de la ponderación. **Etapa 8**: calibración y regla de costo mínimo (con la corrección por prior si α > 0).

## Prerregistro (escrito antes de ejecutar código; no se modificó después)

### Datos y frontera
- Se parte de las celdas 1–4 de la 6.1 y 1–2 de la 6.2 (`pool`, `in_train`, `in_val`, `y_all`, `row_w`, `train_crops`, `segs`, `WeightedMarginCrops`). Ninguna carga nueva con etiqueta; ninguna celda lee el curado, el consolidado ni el sellado.
- Peso por pozo: sin etiqueta, solo filas de los pliegues 1–4. Peso por clase: solo la etiqueta de los pliegues 1–4 (`y_all[in_train]`). La etiqueta del pliegue 0 no informa nada; la prueba no se carga.
- Nada de lo observado mueve W, L, S, m, G_max, la rejilla de α ni las fórmulas.

### Controles de aceptación
1. **Frontera**: pesos finales en 0 fuera de los pliegues 1–4; recalculados con la etiqueta del pliegue 0 reemplazada (permutada y constante), idénticos.
2. **Pozo**: con α = 0, peso acumulado por pozo = N/P en los 76 pozos (tolerancia relativa 1e-9); media por fila de entrenamiento = 1; n_p = filas de entrenamiento del pozo.
3. **Clase**: participación ponderada por clase = π̃_c·v_c (α = 0: π̃; α = 0.5: ∝ π̃^0.5 sobre las elegibles); Σ_c π̃_c·v_c = 1; Basement (y cualquier clase no elegible) con el peso de la clase más frecuente.
4. **Recorrido real**: recorriendo las 5,563 entradas de `WeightedMarginCrops` con el peso final, las sumas por pozo y por clase reproducen las de los controles 2 y 3 (tolerancia relativa 1e-6) y el total es N.
5. **Pérdida inicial**: con logits nulos, la pérdida de una época con la normalización de la decisión 6 = ln 12 (tolerancia 1e-6), para α = 0 y 0.5.
6. **Forma**: x, y y k de las entradas idénticos a los de `WeightedMarginCrops` con `row_w`; solo cambia w.
7. **Cierre**: `scan_notebook` limpio después de `# 5.`; `registro_ensayo.json` con 5 entradas, sin `registro_prueba.json`; `equipo/` con los mismos 7 archivos; huellas `61bd7ebf`, `bff2c775`, `3cf52a35`, `551de5e8`, `b8bbd53f` y `a0c92481` intactas.

### Diagnósticos (sin decisión)
- D1. Filas de entrenamiento por pozo (mínimo, mediana, máximo; 5 más cortos); razón máximo/mínimo del peso por pozo.
- D2. Tamaño efectivo de Kish por filas, (Σw)²/Σw², con cada esquema (α = 0 y 0.5), como fracción de N.
- D3. Por clase: filas, pozos con ≥ 8 filas, π̃ por filas y por pozo, v_c (α = 0, 0.5), participación de la pérdida y tamaño efectivo por clase.
- D4. Concentración: fracción del peso de cada clase que aporta su pozo principal.
- D5. Decisión de un modelo que solo conoce el prior (sin curvas), dentro de los pliegues 1–4 (en muestra): argmax del prior efectivo y clase de costo mínimo con la matriz, para α = 0 y 0.5.

### Predicciones (confianza moderada)
- P1. D2 con α = 0: tamaño efectivo entre 0.45 y 0.80 de N (= media armónica / media aritmética de n_p).
- P2. D1: razón máximo/mínimo del peso por pozo entre 5 y 30.
- P3. D3: π̃_Shale entre 0.50 y 0.70; la menor π̃ entre las elegibles < 0.003 (Anhydrite o Dolomite).
- P4. Con α = 0.5, razón máximo/mínimo de v entre las clases elegibles entre 10 y 40.
- P5. D5: Shale es la decisión del modelo solo-prior en los cuatro casos (argmax y costo mínimo, α = 0 y 0.5).

### Reglas de lectura
- Un control fallido detiene el objetivo hasta encontrar la causa; un fallo del control 1 se trata como fuga.
- Los diagnósticos no cambian fórmulas, rejilla ni defecto; lo que sugieran se registra para la Etapa 7.

## Resultados por bloque (objetivo 4)

Todos los bloques con teoría previa (intuición, ejemplo de 5 datos, esquema). Código de los bloques 1–3, de la celda 4a y de K1b/K1d probado antes con datos sintéticos (el bloque 3 con PyTorch y las clases `MarginCrops`/`WeightedMarginCrops` copiadas del notebook); las celdas de MLflow y el resto del cierre no (dependen de Drive y de los artefactos reales).

### Bloque 1 — peso por pozo (celda 1 de la 6.4)
- **Control 2 cumplido**: 952,180 filas, 76 pozos; cada pozo suma N/P; media por fila 1; ceros fuera de los pliegues 1–4; peso acumulado por pozo = filas de entrenamiento.
- Inconsistencia 6 confirmada: suma del arreglo `row_w` / filas entre 0.502 y 0.685.
- D1: filas por pozo 2,040 / 12,662 / 25,131 (mín. / mediana / máx.); razón 12.3 (**P2 cumplida**). Más cortos: `7/1-2 S` 2,040, `34/3-1 A` 2,251, `25/11-15` 2,284, `35/11-13` 2,430, `16/10-2` 2,437.
- D2 (α = 0): Kish 0.6193 de N = media armónica / media aritmética (**P1 cumplida**).

### Bloque 2 — π̃ y peso por clase (celda 2)
- **Control 1 cumplido**: con la etiqueta del pliegue 0 permutada o constante, pesos idénticos; ceros fuera de los pliegues 1–4.
- **Control 3 cumplido** (α = 0 y 0.5): participación = π̃·v; Σ π̃·v = 1; total N; única clase no elegible: Basement (con el v de Shale).
- D2: Kish 0.6193 (α = 0) frente a **0.3527** (α = 0.5).
- D3/D4 (pliegues 1–4):

| clase | filas | pozos | π̃ filas | π̃ pozo | v (α = 0.5) | participación (α = 0.5) | filas efectivas | pozo principal |
|---|---|---|---|---|---|---|---|---|
| Sandstone | 141,917 | 76 | 0.1490 | 0.1614 | 1.053 | 0.170 | 75,688 | 0.055 |
| Sandstone/Shale | 134,563 | 76 | 0.1413 | 0.1393 | 1.134 | 0.158 | 76,379 | 0.064 |
| Shale | 569,431 | 76 | 0.5980 | 0.5812 | 0.555 | 0.323 | 383,925 | 0.021 |
| Marl | 24,668 | 58 | 0.0259 | 0.0300 | 2.444 | 0.073 | 14,516 | 0.079 |
| Dolomite | 1,805 | 29 | 0.0019 | 0.0016 | 10.547 | 0.017 | 1,426 | 0.117 |
| Limestone | 44,447 | 73 | 0.0467 | 0.0526 | 1.844 | 0.097 | 24,497 | 0.126 |
| Chalk | 10,711 | 10 | 0.0112 | 0.0107 | 4.095 | 0.044 | 7,673 | 0.206 |
| Halite | 8,193 | 2 | 0.0086 | 0.0063 | 5.315 | 0.034 | 8,022 | 0.597 |
| Anhydrite | 1,315 | 7 | 0.0014 | 0.0013 | 11.944 | 0.015 | 1,252 | 0.360 |
| Tuff | 11,851 | 44 | 0.0124 | 0.0127 | 3.755 | 0.048 | 10,343 | 0.108 |
| Coal | 3,176 | 39 | 0.0033 | 0.0028 | 7.987 | 0.022 | 1,977 | 0.102 |
| Basement | 103 | 1 | 0.0001 | 0.0001 | 0.555 (no elegible) | 0.0001 | 103 | 1.000 |

- **P3 cumplida** (π̃_Shale 0.581; menor elegible Anhydrite 0.0013). **P4 cumplida** (razón de v 21.5). **P5 cumplida** (Shale en los cuatro casos; costo mínimo esperado 1.260 con α = 0 y 2.078 con α = 0.5 bajo su prior desplazado).
- Lectura: α = 0.5 casi divide a la mitad el tamaño efectivo; el peso de Halite descansa en un solo pozo (60%) y el de Anhydrite en su pozo principal (36%): subir el peso no crea pozos.

### Bloque 3 — recorrido real, pérdida inicial y forma (celda 3)
- **Control 4 cumplido** (α = 0 y 0.5): al recorrer las 5,563 entradas, cada fila vuelve a su peso final, cada pozo a N/P (α = 0) y cada clase a π̃·v·N; total N; ceros fuera de los pliegues 1–4.
- **Control 5 cumplido**: pérdida de una época con logits nulos = 2.484907 = ln 12 con ambos α (`weighted_ce`, K = N/5,563).
- **Control 6 cumplido**: x, y y k idénticos a `wmc` en las 5,563 entradas.
- Diagnóstico: pérdida por lote (logits nulos, lotes de 64 sin barajar) entre 1.223 y 6.634 (α = 0) y entre 0.806 y 7.356 (α = 0.5): ruido que introduce la ponderación; con lotes barajados será menor. Insumo para la Etapa 7, no decisión.

### Bloque 4 — producto, MLflow y cierre del objetivo (celdas 4a–4c)
- `paralelo/etapa6/desbalance.json` (**`2594dff2`**): regla completa (mecanismo, fórmulas, α, regla de elección, contrato de la pérdida y K, corrección de la Etapa 8), huellas de entrada (`indice_recortes.parquet`, `representacion.json`, `bordes.json`, `normalizacion.json`), N, P, filas por pozo, tabla por clase (redondeada a 6 decimales), controles y diagnósticos (los controles y el rango de pérdida por lote se escribieron a partir de las salidas registradas). Los pesos por fila no se persisten: se reconstruyen del índice y la etiqueta de los pliegues 1–4 (verificado en K1d).
- MLflow: experimento `paralelo-etapa6`, corrida `desbalance` **`b42771c454b84aa995d5fcbbcda3da27`** (`tipo = datos`, `oficial = false`; métricas `datos_`; artefacto `desbalance.json`). **No re-ejecutar la celda 4b.**
- **Control 7 cumplido**: `scan_notebook` después de `# 5.` → `[]`; 5 ensayos, sin `registro_prueba.json`; `equipo/` con los mismos 7 archivos; huellas `61bd7ebf`, `bff2c775`, `3cf52a35`, `551de5e8`, `b8bbd53f`, `2594dff2` y `a0c92481` intactas.

**Objetivo 4 cerrado**: los 7 controles cumplidos; las 5 predicciones cumplidas.

## Cierre de la Etapa 6 paralela (bloque 5)

### Prerregistro (escrito antes de ejecutar)

Requisitos: celdas 1–4 de la 6.1, 1–2 de la 6.2, 1 y 4 de la 6.3 (`rep`, `transform`, `med_r`, `scale_r`) y 1–4a de la 6.4. Prueba solo con `labels=False`, sin predicciones, borrada al terminar.

- **K1. Pipeline reproducible**: (a) `transform(load_split(pliegues 0–4, labels=False), representacion.json)` = `F` bit a bit, mismo orden de filas; (b) el índice L = 339 de `indice_recortes.parquet` = `train_crops` y sus claves físicas (`WELL`, `depth_start`); (c) `bordes.json` = M, T_IN, L, S; (d) pesos finales reconstruidos desde `desbalance.json` = memoria para α = 0 y 0.5 (tolerancia relativa 1e-5, por el redondeo del JSON).
- **K2. Ausencia de fuga**: pozos de entrenamiento (76), validación (20) y prueba (22) disjuntos; entradas (núcleo + margen) dentro de los pliegues 1–4 y de un sub-tramo; escala reproducida solo con los pliegues 1–4; pesos en cero fuera de los pliegues 1–4; cada fila del pliegue 0 en exactamente una unidad de predicción; `scan_notebook` limpio; 5 ensayos sin `registro_prueba.json`; `equipo/` con los mismos 7 archivos.
- **K3. Conjuntos listos**: entrenamiento 5,563 entradas de 677 × 43 con pesos (float32); validación 47 sub-tramos, 234,596 filas; prueba: `transform` sin etiqueta da 242,918 × 42, finito, 22 pozos; sin predicciones.
- Regla de lectura: un control en `False` impide declarar cerrada la etapa.

### Resultados (celdas 5a y 5b)

Los 15 controles en `True`: K1a, K1b, K1c, K1d; K2 pozos disjuntos, entradas en pliegues 1–4 y sub-tramo, escala solo pliegues 1–4, pesos solo pliegues 1–4, pliegue 0 una vez, `scan_notebook`, prueba sin usar, `equipo/`; K3 entrenamiento, validación, prueba (estructura).

- `paralelo/etapa6/cierre_etapa6.json` (**`ba5a13db`**): controles, huellas de los 7 productos (`indice_recortes.parquet` `61bd7ebf`, `subtramos_pool.parquet` `bff2c775`, `representacion.json` `3cf52a35`, `manifiesto_etapa6.json`, `bordes.json` `551de5e8`, `normalizacion.json` `b8bbd53f`, `desbalance.json` `2594dff2`), `run_id` de las 4 corridas de MLflow de la etapa, forma de los tres conjuntos, huellas de partición y archivo de trabajo.
- MLflow: `paralelo-etapa6` / `cierre-etapa6` **`7b8c1d95f7db4c928cccfdb60e5ad7d4`**. **No re-ejecutar la celda 5b.**

### Productos de la hoja de ruta (Etapa 6), verificados

| producto | evidencia | estado |
|---|---|---|
| pipeline de datos reproducible del dataset curado a los tensores | `transform` + `representacion.json` + `indice_recortes.parquet` + `bordes.json` + `normalizacion.json` + `desbalance.json`; K1 reconstruye `F`, índice, entradas y pesos desde los archivos | **generado y verificado** (comienza en el dato curado; desde el LAS crudo falta la Etapa 2 como función, ver Etapa 9) |
| verificación explícita de ausencia de fuga entre particiones | controles de los objetivos 1–4 y K2 consolidado | **generado y verificado** |
| entrenamiento, validación y prueba listos para entrenar | `WeightedMarginCrops` (5,563 × 677 × 43 + pesos), `Segments` (47 sub-tramos del pliegue 0), prueba solo estructura con `transform` | **generado y verificado** (prueba sin etiqueta ni predicciones) |

**Etapa 6 completa en el trabajo paralelo.**

## Implicaciones para la Etapa 7 (y siguientes)

- Pérdida: `weighted_ce` con `reduction = "none"`, pesos de `WeightedMarginCrops(row_w = row_w × peso final)`, normalización por K constante; nunca `CrossEntropyLoss(weight=...)`. Chequeo de pérdida inicial: ln 12 con logits nulos.
- α ∈ {0, 0.5} en el pliegue 0 por la métrica principal; empate → 0; F1 macro reportado; Halite y Anhydrite no juzgables en el pliegue 0. Si se incorpora la penalización entre clases en la pérdida, no combinar con α = 0.5 sin declararlo.
- Ruido por lote: la ponderación ensancha la pérdida por lote (1.2–6.6 sin barajar con α = 0); barajar, lotes más grandes o tasa de aprendizaje menor.
- α = 0.5 reduce el tamaño efectivo a 0.35 de N; el peso de Halite descansa en un pozo (60%).
- Etapa 8: si α = 0.5, restar log v_c a los logits antes de calibrar y antes de la regla de costo mínimo.
- Equipo: el diseño paralelo (peso por pozo coherente con la métrica, contrato de la pérdida) puede servir de contraste para la Etapa 6 oficial, sin sustituirla.

## Celdas del notebook (sección 6.4, todas nuevas)

1. Peso por pozo (`well_of`, `n_tr_well`, `N_TR`, `P_TR`, `well_w`, `kish`); control 2, D1, D2.
2. `class_weights`, `final_weights`, `res`; controles 1 y 3; D2–D5 (`d3`, `pi_w`, `eligible`, `v0`, `v5`).
3. `K_NORM`, `weighted_ce`, `wds`; controles 4–6 (recorre dos veces las 5,563 entradas).
4a. `desbalance.json` (puede re-ejecutarse).
4b. MLflow `desbalance` (**ejecutada una vez; no re-ejecutar**).
4c. Cierre del objetivo (control 7).
5a. Cierre de la Etapa 6 (K1–K3) y `cierre_etapa6.json` (puede re-ejecutarse; requiere las celdas 1 y 4 de la 6.3).
5b. MLflow `cierre-etapa6` (**ejecutada una vez; no re-ejecutar**).

**Re-ejecución en una sesión nueva**: celdas 1–4 de la 6.1, 1–2 de la 6.2 y 1–2 de la 6.4 bastan para tener los pesos (`res`); la 3 de la 6.4 define `weighted_ce`, `K_NORM` y `wds` (un par de minutos por los recorridos de control); 4b y 5b nunca; 4a, 4c y 5a se pueden repetir (5a con las celdas 1 y 4 de la 6.3).

## Bibliografía

- Buda, M., Maki, A. & Mazurowski, M. A. (2018). A systematic study of the class imbalance problem in convolutional neural networks. *Neural Networks* 106, 249–259. DOI 10.1016/j.neunet.2018.07.011 (DOI verificado; Q1 de memoria). Recomiendan compensar los priors en la decisión cuando importa el total de aciertos.
- Johnson, J. M. & Khoshgoftaar, T. M. (2019). Survey on deep learning with class imbalance. *Journal of Big Data* 6, 27. DOI 10.1186/s40537-019-0192-5 (DOI verificado; cuartil no verificado).
- Saerens, M., Latinne, P. & Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: a simple procedure. *Neural Computation* 14(1), 21–41. DOI 10.1162/089976602753284446 (DOI verificado; fuente canónica de la corrección por prior; cuartil no verificado).
- *Scientific Reports* 13:21622 (2023), DOI 10.1038/s41598-023-49080-7: desbalance de litología con 5 pozos (verificado; pertinencia baja).
- Shumway & Stoffer, §7.7 (ec. 7.105–7.107). Curso SI7011 (`6ebcff2`): notebooks 2.6 y 3.6, diapositivas S02.
- No se encontró literatura Q2+ verificable sobre desbalance de litofacies con pozos ciegos y aprendizaje profundo.
