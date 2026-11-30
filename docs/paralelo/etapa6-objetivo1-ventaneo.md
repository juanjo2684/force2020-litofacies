# Etapa 6 — Objetivo específico 1: ventaneo en tensores sin cruzar pozo ni sub-tramo (CERRADO, 2026-11-21)

Sesión 22, 2026-11-21, con Claude. Sección 6.1 del notebook del custodio. **Trabajo paralelo, no oficial**: la Etapa 6 oficial la desarrolla el equipo; Juan José la desarrolla en paralelo sin intervenir en lo del equipo. Reglas de la sesión 18 (`etapa5-objetivo1-regresion-logistica.md`): nada en `equipo/`, todo en `paralelo/etapa6/`, sin `evaluate_test` ni en ensayo, sin predicciones sobre los pozos de prueba, MLflow propio con `oficial = false`, rama propia en el repositorio.

**Resumen:**

| elemento | resultado |
|---|---|
| tarea | etiquetado alineado (una salida por fila); entrenamiento con recortes, predicción por sub-tramo completo |
| recortes (pliegues 1–4) | L = 339, paso 169: **5,563** (34 cortos, 3,935 filas); sensibilidad L = 231 (paso 115): 8,204; L = 471 (paso 235): 3,995 |
| unidades de predicción | pliegue 0: 47 sub-tramos (8 a 23,592 filas), cada fila una vez; prueba (sin etiqueta, solo estructura): 58 sub-tramos, 242,918 filas |
| canales | 42 (14 curvas escaladas + 14 faltante + 14 interpolado), float32; arreglo plano del pool 0.199 GB |
| escala | mediana y 1.4826·MAD de las 11 curvas globales con todas las filas de los pliegues 1–4 |
| memoria / tiempo | al vuelo; una época (87 lotes de 64) en 0.3 s; sin AWS |
| productos | `paralelo/etapa6/`: `indice_recortes.parquet` (`61bd7ebf`), `subtramos_pool.parquet` (`bff2c775`), `representacion.json` (`3cf52a35`), `manifiesto_etapa6.json`; MLflow `paralelo-etapa6` / `ventaneo` `408174bf2cf94d828c78c1e9ca21e5ed` |
| controles | los 9 cumplidos |
| predicciones | 3 de 4 cumplidas; recortes fallan por poco (5,563 frente a [5,600, 6,100]) |

## Estado de partida (revisión de la sesión 22)

- Notebook: 239 celdas; secciones 1–5 como en la sesión 21; encabezados `# 6.` y `## 6.1` con una celda de código vacía (238). `interpolate_gaps` y `RobustPrep` existen solo en la 5.1 (celdas 185–186; la 185 crea además `pool["thin"]`): la 6.1 arranca sola y las redefine.
- Repositorio del equipo (clonado el 2026-11-21): `main` = `58c34af`, ramas `main` y `etapa4-completa`; **nada de la Etapa 6 oficial, sin rama paralela, sin `mlflow` en `requirements.txt`**.
- Curso de Aprendizaje Profundo sin cambios (`6ebcff2`, 2026-10-27). 5.1: estadísticos solo de entrenamiento; ventanas que no cruzan un corte ni un hueco de la serie (hueco = marcas de tiempo ausentes, equivalente a nuestro salto de sub-tramo, no a un hueco de curva); `Dataset` que corta cada ventana al vuelo desde su índice de inicio (paso 1, muchos a uno). S05: tabla de tareas con "aligned many-to-many" (una salida por paso), nombrada pero no practicada; bidireccional "lee la entrada completa". S03: campo receptivo r_l = r_{l−1} + (K_l − 1)·Π s_i. Estadística y Sistemas de Aprendizaje Automático: nada sobre ventaneo.
- Colab reiniciado al empezar: la 6.1 se ejecutó sola, sin correr celdas de las secciones 4 o 5.

### Inconsistencias registradas

1. `etapa3-objetivo3-ventana-W.md` deja como opción "excluir o tratar aparte" los 54 sub-tramos más cortos que W; el protocolo (posterior) exige evaluar todas las filas. Prevalece el protocolo.
2. La Etapa 3 decidió entregar al modelo una máscara de valores interpolados por curva; la 5.1 la calcula (`filled`) pero la logística no la recibe. No documentado como desviación. En aprendizaje profundo se incluye.
3. La dependencia de la sesión 16 ("descarte de ventanas que cruzan huecos", curso 5.1) se lee como saltos de sub-tramo; leída como huecos de curva contradiría la obligación de predecir todas las filas.
4. El protocolo (§9) dice "ajustados dentro de cada pliegue"; para aprendizaje profundo el esquema es único (entrenamiento = pliegues 1–4, validación = pliegue 0), de modo que hay un solo ajuste.

## Decisiones (aprobadas por Juan José el 2026-11-21)

| decisión | valor | criterio |
|---|---|---|
| tarea | etiquetado alineado (una salida por fila), no ventana centrada con etiqueta central | predecir cada fila sin recalcular 339 veces la misma información; sub-tramos cortos y bordes predichos sin ventana completa |
| recortes de entrenamiento | L = W_ref = 339 filas, paso S = 169 (medio solape); último recorte anclado al final del sub-tramo; sub-tramos con n ≤ L = un recorte de n filas (relleno y pérdida enmascarada: objetivo 2) | cada fila de entrenamiento en ≥ 1 recorte |
| predicción | el sub-tramo completo en una pasada; cada fila predicha exactamente una vez | contexto no limitado a una ventana fija (hallazgo de W = 563) |
| canales | 42 = 14 curvas + 14 indicadores de faltante + 14 indicadores de valor interpolado | mismas curvas que la logística; sin `FORMATION`/`GROUP`; huecos > G_max por máscara, no por corte |
| orden | (1) representación de la Etapa 2 (ya en el archivo de trabajo) → (2) `interpolate_gaps` (G_max = 8, dentro del sub-tramo) y máscaras → (3) escala robusta de las 11 curvas globales ajustada con **todas** las filas de los pliegues 1–4 → (4) recorte ±10 → (5) relleno 0 → (6) ventaneo (solo índices) | el único paso con parámetros entre pozos es (3) |
| W | W_ref = 339 = largo de recorte, campo receptivo objetivo de la CNN y estratos; 231 y 471 = largos de sensibilidad, solo en validación, sin reselección; **563 no entra como valor de ningún parámetro** | compuerta de W |
| memoria | arreglo plano + índice, recortes generados al vuelo; sin AWS | ventana centrada con paso 1 en memoria: 36–54 GB; plano: 0.11–0.16 GB (pliegues 1–4) |
| prueba | solo control de estructura, `load_split(["test"], labels=False)`; sin etiqueta, sin predicciones, sin ajustar nada | producto "prueba en formato listo" sin tocar su etiqueta |

Precisión frente a la logística: allí la escala se ajustó con las filas submuestreadas (1 de cada 10); aquí con todas las filas de los pliegues 1–4 (no hay razón de costo para submuestrear). Diferencia ≤ 0.003 en las medianas; sin efecto práctico.

## Prerregistro (antes de ejecutar código; no se modificó después)

### Datos y frontera
- Pool con `load_split` (pliegues 0–4), ordenado por `WELL`, `DEPTH_MD`; tramo = pozo + `depth_segment`. Prueba solo con `labels=False` en el bloque 3. Ninguna celda lee el curado, el consolidado ni el sellado.
- La etiqueta del pliegue 0 solo se alinea con sus filas; no se inspecciona ni informa ninguna decisión. Estadísticos solo con pliegues 1–4.
- Nada de lo observado mueve W, G_max, L, S ni la lista de curvas.

### Controles de aceptación
1. Cada recorte cae en un solo pozo y sub-tramo, con paso 0.152 m (tolerancia 1e-4) entre todas sus filas.
2. Cobertura: toda fila de los pliegues 1–4 en ≥ 1 recorte de entrenamiento y ninguna fila de otro conjunto en ellos; en modo predicción, toda fila del pliegue 0 y de la prueba (sin etiqueta) exactamente una vez; totales iguales a `load_split`.
3. Pozos de entrenamiento y de validación disjuntos; cada índice construido solo con los pozos de su conjunto.
4. Escala ajustada solo con filas de los pliegues 1–4; transformar un pozo solo = transformarlo en lote.
5. `interpolate_gaps` rellena 3,944 celdas en el pool (14 curvas) sin cambiar ningún dato original.
6. El índice reproduce `strata` de `equipo/metricas.py` fila a fila; en el pool: interior 1,115,017, borde 66,924, sin ventana 4,835.
7. Un recorte armado con el índice es igual a las filas del arreglo plano y sus etiquetas están alineadas (ejemplo de 5 datos y muestra aleatoria con semilla 0).
8. Sin NaN ni infinitos; valores en [−10, 10]; máscaras binarias.
9. `scan_notebook` limpio después de `# 5.`; `registro_ensayo.json` con 5 entradas, sin `registro_prueba.json`; `equipo/` sin cambios.

### Predicciones (antes de correr; confianza moderada)
- Recortes de entrenamiento (pliegues 1–4, L = 339): entre 5,600 y 6,100 (≈ 952,180 / 169 más uno anclado por sub-tramo).
- Cobertura por fila en entrenamiento: mínimo 1, máximo ≤ 4.
- Sub-tramos más cortos que 339 en los pliegues 1–4: menos de los 54 del total de 118 pozos; sus filas, menos de 4,835.
- Arreglo plano de 42 canales en float32: ≈ 0.20 GB para el pool.

### Reglas de lectura
- Cualquier control fallido detiene el objetivo hasta encontrar la causa.
- Un recorte que cruce pozo o sub-tramo es fuga: se detiene y se revisa el índice antes de seguir.

## Resultados por bloque

Todos los bloques con teoría previa (intuición, ejemplo de 5 datos, esquema).

### Bloque 1 — arranque e índice de recortes (celdas 1–2)

- Pool: 96 pozos, 1,186,776 filas, 238 sub-tramos (pozo + `depth_segment`), ningún pozo sin conjunto; 20/19/19/19/19 pozos por pliegue. Sub-tramos contiguos en el orden `WELL`, `DEPTH_MD`.
- Pliegues 1–4: 191 sub-tramos, **5,563 recortes** de L = 339 con paso 169; 34 sub-tramos más cortos que 339 (3,935 filas), un recorte corto cada uno.
- **Control 1 cumplido**: ningún recorte con par interno que cambie de sub-tramo o con paso distinto de 0.152 m.
- **Control 2 (entrenamiento) cumplido**: toda fila de los pliegues 1–4 en 1 a 3 recortes (43,528 / 891,218 / 17,434 filas con 1 / 2 / 3); ninguna fila del pliegue 0 en ellos.
- **Control 6 cumplido**: el índice reproduce `strata` fila a fila (interior 1,115,017, borde 66,924, sin ventana 4,835).
- Predicciones: recortes **fallan por poco** (5,563 frente a [5,600, 6,100]; la estimación no descontó L por sub-tramo: Σ((n − 339)/169 + 1) ≈ 5,442 más los anclados); cobertura ≤ 4 y sub-tramos cortos (34, 3,935 filas < 4,835) cumplen.
- Observación: las filas cercanas a los extremos de cada sub-tramo aparecen en un solo recorte (las demás en 2–3): los bordes pesan algo menos en el entrenamiento. No es fuga; insumo del objetivo 2.

### Bloque 2 — representación (celda 3)

- **Control 5 cumplido**: `interpolate_gaps` (tramo = pozo + sub-tramo) rellena 3,944 celdas en el pool, ningún dato original cambiado (igual que la 5.1).
- **Control 4 cumplido**: la escala sale idéntica si se borran todas las filas fuera de los pliegues 1–4; escalas > 0; un pozo del pliegue 0 transformado solo = en lote.
- Estadísticos (todas las filas de los pliegues 1–4; entre paréntesis, 1 de cada 10 filas como la logística): GR mediana 66.280 / escala 30.750 (66.260 / 30.777); RHOB 2.331 / 0.282; NPHI 0.321 / 0.127; DTC 107.607 / 37.058 (107.633 / 37.072); DRHO 0.002 / 0.021 (0.022); RSHA_log10 0.153 / 0.395; RMED_log10 0.163 / 0.323; RDEP_log10 0.161 / 0.323 (igual a lo verificado en la sesión 20); RMIC_log10 0.286 / 0.508; RXO_log10 0.227 / 0.492; PEF_log10 0.637 / 0.159.
- **Control 8 cumplido**: arreglo plano (1,186,776 × 42) float32, 0.199 GB (predicción cumplida), todo finito, valores en [−10, 10], máscaras binarias. Faltante por curva igual a la sesión 18 (`GR` 0.1%, `PEF_log10` 37.5%, `SGR_scaled` 94.8%, …).

### Bloque 3 — generador al vuelo y modo predicción (celdas 4–5)

- `Crops` (entrenamiento: x de 339 × 42, y de 339; relleno x = 0, y = −100 = `ignore_index` por defecto de `CrossEntropyLoss`) y `Segments` (predicción: sub-tramo completo más su fila de inicio). Clases como índices 0–11 en el orden de `CODES` (`metricas.to_index`), el mismo de la matriz de penalización.
- **Control 7 cumplido**: 234 recortes (200 al azar con semilla 0 + los 34 cortos) idénticos al arreglo plano; etiquetas devueltas a sus códigos FORCE exactos; relleno correcto.
- **Control 2 (predicción) cumplido**: las 234,596 filas del pliegue 0 cubiertas exactamente una vez por 47 sub-tramos (mínimo 8, máximo 23,592 filas = 3.6 km); ninguna fila de otro conjunto.
- **Control 3 cumplido**: 76 pozos de entrenamiento y 20 de validación disjuntos; recortes solo de los pliegues 1–4 y unidades de predicción solo del pliegue 0.
- Tiempo: una época (87 lotes de 64, forma (64, 339, 42) y (64, 339)) en 0.3 s: el generador no es cuello de botella.
- **Prueba (solo estructura)**: `load_split(["test"], labels=False)` sin columna de etiqueta; 22 pozos, 242,918 filas, 58 sub-tramos; pares inválidos = fronteras entre sub-tramos exactamente; cada fila una vez; con la escala de los pliegues 1–4: todo finito, máximo 10.0, 42 columnas. Borrada de memoria al terminar. Control cruzado: 238 + 58 = 296 sub-tramos, el total de la Etapa 2.

### Bloque 4 — productos, MLflow y cierre (celdas 6–8)

- Índices de sensibilidad (paso = L // 2; controles 1 y 2 repetidos, `True` en los tres): L = 231 → 8,204 recortes (30 cortos); L = 339 → 5,563 (34); L = 471 → 3,995 (39); cobertura máxima 3 en los tres.
- Productos en `paralelo/etapa6/`: `indice_recortes.parquet` (`61bd7ebf`; L, paso, posición, largo, `WELL`, `depth_segment`, `depth_start`), `subtramos_pool.parquet` (`bff2c775`; unidades de predicción con profundidad de inicio), `representacion.json` (`3cf52a35`; curvas, 42 canales en orden, mediana y escala de los pliegues 1–4, G_max, recorte, relleno, orden de filas, clases, huellas de partición y archivo de trabajo), `manifiesto_etapa6.json` (huellas de los tres y resumen de la prueba sin etiqueta). Los tensores no se persisten.
- MLflow: experimento `paralelo-etapa6` (artefactos en `paralelo/mlflow/artefactos/etapa6`), corrida `ventaneo` `408174bf2cf94d828c78c1e9ca21e5ed` (`tipo = datos`, `oficial = false`, huellas de partición, trabajo y notebook, `version_modulos = 58c34af`); métricas `datos_` sin `cv_`/`val_`; base copiada a `paralelo/mlflow/mlflow.db`. No re-ejecutar la celda 7.
- **Control 9 cumplido**: `scan_notebook` después de `# 5.` (cubre 5 y 6) → `[]`; `registro_ensayo.json` con 5 entradas, sin `registro_prueba.json`; `equipo/` con los mismos 7 archivos; `tabla_comparativa.csv` intacta (`a0c92481`).

### Revisión de las predicciones

| predicción | resultado | estado |
|---|---|---|
| recortes 5,600–6,100 | 5,563 | falla por poco (estimación sin descontar L por sub-tramo) |
| cobertura mín. 1, máx. ≤ 4 | 1 y 3 | cumple |
| sub-tramos cortos < 54, filas < 4,835 | 34 y 3,935 | cumple |
| plano ≈ 0.20 GB | 0.199 GB | cumple |

## Productos de la hoja de ruta que aporta este objetivo

| producto (Etapa 6) | aporte del objetivo 1 | estado |
|---|---|---|
| pipeline reproducible del dataset curado a los tensores | celdas 1–4 de la 6.1 + `representacion.json` + índice con claves físicas | ventaneo y representación listos; bordes, normalización formal y desbalance en los objetivos 2–4 |
| verificación explícita de ausencia de fuga entre particiones | controles 1–4 y 9 | cumplido para el ventaneo |
| entrenamiento, validación y prueba listos para entrenar | `Crops` (pliegues 1–4), `Segments` (pliegue 0), prueba solo estructura | entrenamiento y validación listos; prueba sin etiqueta, sin uso |

## Implicaciones para los objetivos y etapas siguientes

- **Objetivo 2 (bordes)**: (i) una fila de relleno (x = 0) parece una fila real con todas las curvas en la mediana y ninguna marcada como faltante; decidir cómo marcarla (p. ej. faltante = 1 en el relleno o un canal de relleno); (ii) las filas cercanas a los extremos del sub-tramo pesan menos en el entrenamiento (1 recorte frente a 2–3); (iii) en predicción, el modelo recibe el sub-tramo completo: para una red convolucional el relleno de borde en entrenamiento y en predicción debe ser el mismo; para una recurrente bidireccional, el relleno al final del recorte afecta la dirección hacia atrás (enmascarar o empaquetar). Los 34 sub-tramos cortos se entrenan relleno incluido.
- **Objetivo 3 (normalización)**: la escala ya está ajustada solo con los pliegues 1–4 y persistida; falta formalizar la verificación con la regla de la Etapa 2 (11 globales; 3 por pozo ya escaladas; recorte ±10).
- **Objetivo 4 (desbalance)**: los recortes con paso 169 dan a cada pozo un peso proporcional a su largo; la métrica principal pesa cada pozo igual: decidir allí la ponderación por pozo y por clase (pesos solo con los pliegues 1–4).
- **Etapa 7**: el sub-tramo más largo de validación tiene 23,592 filas (una pasada viable); recurrente bidireccional entrenada con recortes de 339 y aplicada a sub-tramos largos tiene diferencia de largo entre entrenamiento y predicción (verificar en el pliegue 0 o predecir por recortes solapados); las sensibilidades 231 y 471 están indexadas, solo para validación.

## Celdas del notebook (sección 6.1, todas nuevas)

1. Arranque autónomo (Drive, módulos del equipo, `pool` con `set` y `seg`).
2. `segment_table`, `crop_index`; controles 1, 2 (entrenamiento) y 6.
3. `interpolate_gaps`, `fit_scale`, `build_features`; controles 4, 5 y 8.
4. `Crops`, `Segments`; controles 7, 2 (predicción) y 3; tiempo de una época.
5. Prueba solo estructura, sin etiqueta (se borra al final).
6. `%pip install -q mlflow`.
7. Productos y MLflow (**no re-ejecutar**: duplicaría la corrida).
8. Cierre (control 9).

**Re-ejecución en una sesión nueva**: celdas 1–4 en orden (bastan para los objetivos 2–4); la 5 es opcional; la 6 solo si se va a usar MLflow; la 7 no; la 8 sí, guardando antes el notebook.

## Bibliografía
- Che, Z., Purushotham, S., Cho, K., Sontag, D. & Liu, Y. (2018). Recurrent neural networks for multivariate time series with missing values. *Scientific Reports* 8, 6085. DOI 10.1038/s41598-018-24271-9 (DOI verificado; cuartil no verificado). Máscara de faltantes como entrada del modelo.
- Imamverdiyev, Y. & Sukhostat, L. (2019). Lithological facies classification using deep convolutional neural network. *Journal of Petroleum Science and Engineering* 174, 216–228. DOI 10.1016/j.petrol.2018.11.023 (DOI verificado; cuartil no verificado).
- Curso SI7011, repositorio `EAFIT-IA/si7011-DeepLearning` (`6ebcff2`): notebook 5.1, diapositivas S03 y S05.
- No se encontró literatura Q2+ verificable sobre ventaneo que respete límites de pozo en FORCE 2020.
