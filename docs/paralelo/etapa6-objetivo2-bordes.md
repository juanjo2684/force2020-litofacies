# Etapa 6 — Objetivo específico 2: tratamiento de los bordes superior e inferior (CERRADO, 2026-11-21)

Sesión 23, 2026-11-21, con Claude. Sección 6.2 del notebook del custodio. **Trabajo paralelo, no oficial**: la Etapa 6 oficial la desarrolla el equipo. Reglas de la sesión 18: nada en `equipo/`, todo en `paralelo/etapa6/`, sin `evaluate_test` ni en ensayo, sin predicciones sobre los pozos de prueba, MLflow propio (`paralelo-etapa6`) con `oficial = false`, rama propia en el repositorio.

**Resumen:**

| elemento | resultado |
|---|---|
| marca del relleno | canal 43 "fila real" (1 real, 0 relleno); relleno = 0 en los 43 canales, y = −100, siempre al final de la entrada |
| tipo de relleno | solo ceros (sin reflejo ni repetición: no se inventan valores de curva) |
| margen de contexto | m = 169 filas reales a cada lado del núcleo (dentro del sub-tramo, sin puntuar); entrada de 677 filas; índice del objetivo 1 sin cambios (5,563 núcleos de 339) |
| relleno resultante | 85,622 filas (2.27% de las entradas), en 495 de 5,563 entradas, solo junto a bordes reales |
| peso por fila | 1/cobertura (43,528 filas con 1; 891,218 con 1/2; 17,434 con 1/3); suma exacta 1 por fila de los pliegues 1–4 |
| equivalencia entrenamiento–predicción | CNN con máscara por capa: máx. dif. 5.6e-17; LSTM bidireccional empaquetada: 1.8e-15; controles negativos con poder |
| todas las filas | pliegue 0: 234,596 filas predichas una vez (interior 219,838, borde 13,858, sin ventana 900), sin leer su etiqueta |
| productos | `paralelo/etapa6/bordes.json` (`551de5e8`); MLflow `paralelo-etapa6` / `bordes` `8c0a48d3b20647d4ae23b61e8d2009ac` |
| controles | los 8 cumplidos |
| predicciones | 3 de 5 cumplidas (P1 y P2 fallan por subestimar las entradas con relleno) |

## Estado de partida (revisión de la sesión 23)

- Notebook: 247 celdas; 6.1 completa (celdas de código 238–245, contadores 1–8, salidas iguales a `etapa6-objetivo1-ventaneo.md`); encabezado `## 6.2` (celda 246) sin celdas de código.
- Repositorio del equipo: `main` = `58c34af`, sin Etapa 6 oficial, sin rama paralela, sin `mlflow` en `requirements.txt`.
- Curso de Aprendizaje Profundo sin cambios (`6ebcff2`). S03: el relleno con ceros conserva el tamaño y no cambia el campo receptivo; la equivarianza es exacta solo lejos del borde. S05 y notebook 5.4: relleno hasta el largo mayor del lote con máscara; el modelo debe ignorar el relleno (promedio enmascarado, `masked_fill(-1e9)` antes del máximo en la CNN, `pack_padded_sequence` en la LSTM); "error silencioso: promediar el relleno". S05: la bidireccional lee la entrada completa. Notebook 5.5: GRU unidireccional sin empaquetar, toma el último paso real (válido solo por ser unidireccional). S06: máscara de relleno en la atención.
- Estadística (cap. 2): `filter(sides = 2)` deja los extremos sin definir; el suavizador de núcleo (ec. 2.49) renormaliza los pesos sobre las observaciones existentes. Ninguno inventa valores en los extremos. Sistemas de Aprendizaje Automático: sin material.

### Inconsistencias registradas

1. La hoja de ruta habla de bordes "de cada pozo"; la unidad operativa es el sub-tramo (Etapa 2, objetivo 3): en los pliegues 1–4, 191 sub-tramos y 382 bordes reales, de los cuales 152 son bordes de pozo.
2. El objetivo 1 fija W_ref = 339 como campo receptivo objetivo de la CNN y recortes de exactamente 339 filas sin margen: con esa combinación solo la fila central de cada recorte entrena con contexto completo, mientras que en predicción por sub-tramo completo lo tienen todas las filas interiores. Resuelto con el margen de contexto (decisión 3; el control negativo "sin margen" difiere en 5,529 de 5,563 entradas).
3. `etapa3-objetivo3-ventana-W.md` dejaba "paridad de W; relleno en bordes" pendientes de material de Aprendizaje Profundo: cubiertos por S03 y S05; 339 es impar (h = 169 simétrico).
4. La zona de borde de 5.7% es de los 118 pozos; en el pool de 96 pozos es 5.64% (66,924 filas). Poblaciones distintas, no error.

## Decisiones (aprobadas por Juan José el 2026-11-21)

| # | decisión | valor | criterio |
|---|---|---|---|
| 1 | marca del relleno | canal 43 "fila real" (1 real, 0 relleno); fila de relleno = 0 en los 43 canales, y = −100; indicadores de faltante en 0 en el relleno | el relleno implícito de `Conv1d` solo produce ceros: con el canal, relleno explícito e implícito coinciden; "faltante = 1" no podría reproducirse en el implícito |
| 2 | tipo de relleno | solo ceros | reflejo (contacto falso en espejo) y repetición (capa homogénea falsa) inventan valores de curva: prohibido por la Etapa 2 |
| 3 | margen de contexto | m = 169 filas reales a cada lado del núcleo, solo dentro del sub-tramo, sin puntuar; entrada de T = 339 + 2·169 = 677 filas; filas reales al inicio, relleno al final | con r = 339 cada fila del núcleo ve lo mismo que en predicción; el relleno aparece en entrenamiento solo en bordes reales. El índice del objetivo 1 (5,563 núcleos) no cambia |
| 4 | peso de las filas | peso por fila = 1/cobertura (cobertura = n.º de núcleos que la contienen), sin etiqueta, solo con el índice de los pliegues 1–4 | cada fila de entrenamiento suma 1 (como el desagrupamiento de sondajes); los pesos por pozo y clase del objetivo 4 se multiplican con estos |
| 5 | equivalencia entrenamiento–predicción | CNN: cada capa multiplica su salida por la máscara de fila real y m ≥ (r − 1)/2; recurrente bidireccional: `pack_padded_sequence` con el largo real; transformador: máscara de relleno en la atención (sin control en este objetivo) | igualdad exacta en la CNN; en la recurrente, el relleno no entra en la dirección hacia atrás |
| 6 | sub-tramos < W | un recorte completo con relleno al final; ninguno se excluye | protocolo: todas las filas; único caso en que entrenamiento y predicción coinciden para cualquier arquitectura (verificado: los 34 cortos = su sub-tramo completo) |
| 7 | todas las filas predichas | tabla de predicción del pliegue 0 con un modelo de pesos aleatorios, sin leer la etiqueta del pliegue 0 ni calcular métricas; sin paso hacia adelante sobre la prueba | obligación del protocolo (§5) |
| 8 | estratos | con r = 339 y m = 169: `interior` = campo receptivo completo dentro del sub-tramo; `borde` = ve relleno; `sin_ventana` = ninguna fila con contexto completo | los estratos se leen como contexto completo/incompleto (verificado fila a fila) |

**Queda para la Etapa 7 (depende de la arquitectura)**: m exacto según el campo receptivo (CNN: (r − 1)/2; recurrente: calentamiento); sensibilidades L = 231 → m = 115 y L = 471 → m = 235, sin reselección; diferencia recortes–sub-tramo completo en la recurrente bidireccional (verificar en el pliegue 0); transformador sin codificación posicional absoluta contada desde el inicio del recorte; capas de normalización por lote sin incluir el relleno; pérdida ponderada con `reduction = "none"` y los pesos de la entrada.

## Prerregistro (escrito antes de ejecutar código; no se modificó después)

### Datos y frontera
- Se parte de las celdas 1–4 de la 6.1 (`pool`, `segs`, `train_crops`, `F`, `y_all`). Ninguna celda lee el curado, el consolidado ni el sellado; ninguna carga nueva con etiqueta.
- Pesos solo del índice de los pliegues 1–4, sin etiqueta. La etiqueta del pliegue 0 no se lee en ningún control. Los pozos de prueba no reciben paso hacia adelante.
- Los modelos de los controles 4 y 5 tienen pesos aleatorios (semilla 0), en float64 y en modo evaluación; no se entrenan y su salida no se compara con ninguna etiqueta.
- Nada de lo observado mueve W, L, S, m ni G_max; 563 no entra en ningún parámetro.

### Controles de aceptación
1. Cada entrada (núcleo + margen) cae en un solo pozo y sub-tramo, con paso 0.152 m (tolerancia 1e-4), solo con filas de los pliegues 1–4; margen superior e inferior entre 0 y m.
2. En las 5,563 entradas: filas reales idénticas a `F`; canal de fila real = 1 en filas reales y 0 en el relleno; relleno = 0 en los 43 canales; etiqueta del núcleo igual a `y_all` y −100 fuera del núcleo (margen y relleno); núcleo completo dentro del bloque real.
3. Pesos 1/cobertura: suma por fila = 1 (tolerancia 1e-6) en las 952,180 filas de los pliegues 1–4; 0 fuera de ellas; conteos 43,528 / 891,218 / 17,434 con peso 1, 1/2 y 1/3.
4. CNN dilatada con máscara (kernel 3, dilataciones 1, 2, 4, 8, 16, 32, 64, 42 → r = 339; pesos aleatorios, float64): salida sobre el núcleo de las 5,563 entradas = salida sobre el sub-tramo completo, máx. |dif| < 1e-10. Controles negativos (deben fallar): sin margen (m = 0) difiere; sin multiplicar por la máscara difiere.
5. LSTM bidireccional aleatoria (float64): lote empaquetado = cada secuencia sola, máx. |dif| < 1e-10 en filas reales; los 34 recortes cortos = su sub-tramo completo. Control negativo: sin empaquetar, difiere.
6. Tabla de predicción del pliegue 0 (CNN del control 4): 234,596 filas, cada una una vez, `WELL` y `DEPTH_MD` iguales a `load_split` en el mismo orden, sin NaN, conteos por estrato iguales a `strata`.
7. `interior` coincide fila a fila con "ventana de ±169 filas completa dentro del sub-tramo"; se reporta la participación de cada estrato en el peso de entrenamiento sin y con 1/cobertura.
8. `scan_notebook` limpio después de `# 5.`; `registro_ensayo.json` con 5 entradas y sin `registro_prueba.json`; `equipo/` con los mismos 7 archivos; huellas del objetivo 1 (`61bd7ebf`, `bff2c775`, `3cf52a35`) y de `tabla_comparativa.csv` (`a0c92481`) intactas.

### Predicciones (confianza moderada)
- P1. Filas de relleno en las 5,563 entradas de 677 filas: entre 72,000 y 85,000 (≈ 1.9–2.3% de 3,766,151).
- P2. Entradas con algún relleno: entre 348 y 450.
- P3. Sin ponderar, la participación del estrato `borde` en la cobertura total es entre 0.5 y 0.8 veces su participación en filas; con 1/cobertura, igual a su participación en filas (por construcción).
- P4. Control 4: máx. |dif| < 1e-10; el negativo sin margen difiere en casi todas las entradas; el negativo sin máscara difiere en los 34 cortos y en ninguna entrada sin relleno.
- P5. Control 5: máx. |dif| < 1e-10; sin empaquetar difiere en los 34 cortos.

### Reglas de lectura
- Cualquier control fallido detiene el objetivo hasta encontrar la causa. Un fallo de equivalencia indica un error de mecanismo, no un parámetro a ajustar.
- Un control negativo que no falla invalida su control positivo (no tiene poder) y se revisa antes de seguir.
- Una entrada que cruce pozo, sub-tramo o conjunto es fuga: se detiene y se revisa el índice.

## Resultados por bloque

Todos los bloques con teoría previa (intuición, ejemplo de 5 datos, esquema). Lógica de los bloques 1 y 2 probada antes con datos sintéticos; la de los bloques 3 y 4 no (PyTorch no instalable en el entorno de Claude).

### Bloque 1 — `MarginCrops` (celda 1 de la 6.2)

- **Control 1 cumplido**: ninguna entrada (núcleo + margen) cruza sub-tramo ni cambia el paso; todas sus filas son de los pliegues 1–4; márgenes entre 0 y 169.
- **Control 2 cumplido**: 5,563 entradas de 677 filas; filas reales idénticas a `F`; canal 43 = 1 en reales y 0 en relleno; relleno en 0; núcleo con su etiqueta y −100 en margen y relleno.
- 85,622 filas de relleno (2.27%) en 495 entradas; 34 entradas cortas.
- **P1 y P2 fallan** (85,622 > 85,000; 495 > 450). Causa: se supusieron 2 entradas con relleno por sub-tramo largo (primera y anclada al final) y son 3: el último recorte regular termina siempre a menos de 169 filas del fondo (si no, cabría otro), así que su margen inferior queda incompleto. 157 × 3 + 34 = 505, menos los ajustes exactos = 495. El relleno sigue apareciendo solo junto a bordes reales.

### Bloque 2 — pesos 1/cobertura y estratos (celda 2)

- **Control 3 cumplido**: recorriendo las 5,563 entradas con la indexación que usará el entrenamiento (inicio del bloque real + posición), la suma de pesos es 1 en cada una de las 952,180 filas de los pliegues 1–4 y 0 fuera; 43,528 / 891,218 / 17,434 filas con peso 1, 1/2 y 1/3. `WeightedMarginCrops` devuelve (x, y, w, k).
- **Control 7 cumplido**: `interior` = "ventana de ±169 completa dentro del sub-tramo", fila a fila.
- Participación por estrato (pliegues 1–4): filas — borde 0.0557, interior 0.9401, sin ventana 0.0041; cobertura sin pesos — 0.0354 / 0.9625 / 0.0021 (razón 0.636 / 1.024 / 0.507). **P3 cumplida** (borde 0.636 ∈ [0.5, 0.8]). Con 1/cobertura, la participación es igual a la de filas (garantizado por el control 3).
- **Corrección de Claude**: la columna `peso` impresa (0.0936 / 0.8984 / 0.0080) sumó el peso de *una* aparición (1/cobertura) y no el total por fila (cobertura × 1/cobertura = 1); no mide la participación ponderada. No se re-ejecutó: el control 3 ya establece el resultado.

### Bloque 3 — equivalencias con modelos de pesos aleatorios (celda 3)

- **Control 4 cumplido**: CNN dilatada con máscara por capa (r = 339, 8 canales ocultos, float64): máx. |dif| = 5.6e-17 entre el núcleo de las 5,563 entradas y el sub-tramo completo.
- Negativo sin margen: difiere en 5,529 de 5,563; las 34 que no difieren son los cortos, que ya contienen todo su sub-tramo. Negativo sin máscara: difiere en 345 entradas, incluidas las 34 cortas, y en 0 entradas sin relleno; las otras 150 entradas con relleno son primeros recortes cuyo relleno empieza a más de 169 filas del núcleo (fuera del campo receptivo). Ambos negativos tienen poder. **P4 cumplida.**
- **Control 5 cumplido**: LSTM bidireccional (8 unidades, float64), 495 entradas con relleno: empaquetada = cada secuencia sola, máx. |dif| = 1.8e-15; los 34 cortos = su sub-tramo completo. Negativo sin empaquetar: difiere en 495 de 495 (incluidos los 34 cortos). **P5 cumplida.**

### Bloque 4 — todas las filas, productos, MLflow y cierre (celdas 4–6)

- **Control 6 cumplido**: con la CNN del control 4, las 234,596 filas del pliegue 0 predichas exactamente una vez por sub-tramo completo (ninguna fila de otro conjunto); claves `WELL` y `DEPTH_MD` idénticas a `load_split(["fold0"], labels=False)` en el mismo orden (sin columna de etiqueta); estratos = `strata` (interior 219,838, borde 13,858, sin ventana 900); sin NaN. No se calculó ninguna métrica.
- Producto: `paralelo/etapa6/bordes.json` (`551de5e8`): margen, largo de entrada, núcleo, paso, canal de fila real, relleno, regla de pesos, regla de máscara por capa y de empaquetado, resultados de los controles 4 y 5, conteos. Los pesos no se persisten: se recalculan del índice del objetivo 1 (control 3). `manifiesto_etapa6.json` no se modificó.
- MLflow: experimento `paralelo-etapa6`, corrida `bordes` **`8c0a48d3b20647d4ae23b61e8d2009ac`** (`tipo = datos`, `oficial = false`, huellas de partición, trabajo y notebook, `version_modulos = 58c34af`; métricas `datos_` sin `cv_`/`val_`; artefacto `bordes.json`; base copiada a `paralelo/mlflow/mlflow.db`). La celda se insertó y ejecutó después de la primera corrida de la celda de cierre; la celda de cierre se volvió a ejecutar después, con el mismo resultado. **No re-ejecutar la celda 5.**
- **Control 8 cumplido**: `scan_notebook` después de `# 5.` → `[]`; `registro_ensayo.json` con 5 entradas, sin `registro_prueba.json`; `equipo/` con los mismos 7 archivos; huellas `61bd7ebf`, `bff2c775`, `3cf52a35` y `a0c92481` intactas.

### Revisión de las predicciones

| predicción | resultado | estado |
|---|---|---|
| P1 relleno 72,000–85,000 filas | 85,622 (2.27%) | falla por poco (3 entradas con relleno por sub-tramo largo, no 2) |
| P2 entradas con relleno 348–450 | 495 | falla (misma causa) |
| P3 razón del borde 0.5–0.8 | 0.636 | cumple |
| P4 equivalencia CNN y negativos | 5.6e-17; 5,529; 345 (34 cortas, 0 sin relleno) | cumple |
| P5 equivalencia LSTM y negativo | 1.8e-15; 495 de 495 | cumple |

## Productos de la hoja de ruta que aporta este objetivo

| producto (Etapa 6) | aporte del objetivo 2 | estado |
|---|---|---|
| pipeline reproducible del dataset curado a los tensores | `MarginCrops` / `WeightedMarginCrops` (canal de fila real, margen, relleno, pesos) + `bordes.json` | listo para entrenamiento y validación |
| verificación explícita de ausencia de fuga | controles 1 (margen sin cruzar pozo, sub-tramo ni conjunto) y 8 | cumplido |
| conjuntos listos para entrenar | entradas de 677 × 43 con largo real y pesos; predicción por sub-tramo completo con todas las filas | entrenamiento y validación listos; prueba sin uso |

## Implicaciones

- **Objetivo 3 (normalización)**: el canal de fila real no se escala (es binario, como las máscaras); verificar que la escala persistida (`representacion.json`) no se aplica a los canales 15–43.
- **Objetivo 4 (desbalance)**: los pesos de pozo y de clase se multiplican con `row_w` (1/cobertura); la suma por pozo de `row_w` es su número de filas de entrenamiento, así que la ponderación por pozo debe dividir por esa suma, no por el número de recortes. Pesos solo con los pliegues 1–4.
- **Etapa 7**: (1) toda CNN multiplica la salida de cada capa por el canal 43 y tiene campo receptivo ≤ 2m + 1 = 339, o se amplía m con su r (sin reselección de W); (2) recurrente: `pack_padded_sequence` con `k` y verificación en el pliegue 0 de la diferencia recorte–sub-tramo completo; (3) transformador: máscara de relleno y sin posición absoluta contada desde el inicio de la entrada; (4) normalización por lote sin el relleno (o normalización por capa); (5) pérdida con `reduction = "none"` y pesos `w`; (6) la ganancia del contexto se lee por estrato, que ahora significa contexto completo/incompleto, contra el constante y la logística del mismo estrato.
- **Riesgo de atajo por posición (registrado)**: el relleno con ceros permite a la red saber que está junto a un borde (Kayhan & van Gemert, 2020). Con el margen, eso solo ocurre en bordes reales, igual que en predicción. No se entrega ningún canal de profundidad ni de distancia al borde; si en la Etapa 7 el estrato `borde` mejora mucho más que el interior frente a las referencias, revisar primero este atajo.

## Celdas del notebook (sección 6.2, todas nuevas)

1. `M`, `T_IN`, `MarginCrops`; controles 1 y 2.
2. `row_w`, `WeightedMarginCrops`; controles 3 y 7.
3. `MaskedCNN`, `with_real`, `full_outputs`, `crop_diffs`; controles 4 y 5 (varios minutos en CPU).
4. Predicción del pliegue 0 y `bordes.json`; control 6.
5. MLflow (**ejecutada una vez; no re-ejecutar**).
6. Cierre (control 8).

**Re-ejecución en una sesión nueva**: celdas 1–4 de la 6.1 y luego 1–2 de la 6.2 (bastan para los objetivos 3 y 4); la 3 solo si se quieren repetir las equivalencias; la 4 necesita la 3 y reescribe `bordes.json` con el mismo contenido (igualdad de huella no verificada); la 5 nunca; la 6 sí, guardando antes el notebook.

## Bibliografía
- Schuster, M. & Paliwal, K. K. (1997). Bidirectional recurrent neural networks. *IEEE Transactions on Signal Processing* 45(11), 2673–2681. DOI 10.1109/78.650093 (DOI verificado; cuartil no verificado).
- Kayhan, O. S. & van Gemert, J. C. (2020). On translation invariance in CNNs: convolutional layers can exploit absolute spatial location. CVPR 2020. DOI 10.1109/CVPR42600.2020.01428 (DOI verificado; conferencia, fuera del criterio Q2; fuente canónica de que el relleno con ceros codifica posición).
- Shumway & Stoffer, cap. 2 (ec. 2.49; `filter(sides = 2)` en los ejemplos del curso).
- Curso SI7011 (`6ebcff2`): S03 (relleno, campo receptivo), S05 y notebooks 5.4–5.5 (relleno con máscara, empaquetado, bidireccional), S06 (máscara de relleno).
- No se hizo búsqueda específica de literatura Q2+ sobre relleno en modelos secuenciales de registros de pozo.
