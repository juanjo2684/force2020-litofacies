# Evaluación única de la prueba — prerregistro (sesión 35, 2026-11-30)

Estado: **EJECUTADA** (2026-11-30, 09:05; una sola vez, sin alarmas). Prerregistro aprobado por Juan José el 2026-11-30 a las 08:28, escrito antes de correr ningún código de la evaluación. La lista cerrada la aprobó Juan José el 2026-11-30 a las 08:25. Desde la adopción oficial del 2026-11-30 (bitácora, "Adopción oficial del trabajo paralelo"), la lista la declara el custodio. Reglas de fondo: `protocolo-evaluacion.md` §4 y §6, y `etapa4-objetivo2-prueba.md`. Después de la aprobación del prerregistro, nada de este documento cambia; cualquier enmienda se registra al final con fecha, momento y motivo.

## 1. Qué se evalúa y qué no se decide

- **Conjunto**: los 22 pozos de prueba (242,918 filas), separados en la Etapa 4. Sus etiquetas solo las lee `evaluate_test` desde el archivo sellado (`1904defd…`), en la cuenta principal.
- **Modelo de despliegue**: `cnn_s0`, designado por validación en la Etapa 8 (`designacion_despliegue.json` `16ae1ddf…`; argmax, T = 1, sin suavizado). **La prueba no elige ni cambia nada**: ni modelo, ni regla de decisión, ni T, ni suavizado, ni umbrales de confianza.
- **Estimando**: desempeño en un pozo nuevo del área (protocolo §1). Métrica principal: puntaje de penalización de FORCE promediado por pozo; complementarias y estratos como en el protocolo §5.

## 2. Lista cerrada (aprobada; no cambia)

Todos entrenados con los pliegues 1–4 (76 pozos), sin reentrenar ni modificar nada.

| columna en las predicciones | modelo | origen y huella | pliegue 0 |
|---|---|---|---|
| `constante` | clase más frecuente de los pliegues 1–4 (Shale, 65000 según el protocolo; se confirma contando con `load_split` sobre los pliegues 1–4) | sin parámetros | −1.0718 [−1.29, −0.89] |
| `logistica` | regresión logística sin contexto, C = 0.01 | `paralelo/etapa5/logreg_pliegues1-4.joblib` `e7d1e4ad…`; preprocesamiento (escala robusta global con los pliegues 1–4, recorte ±10, relleno 0 + indicadores de faltante) recalculado con las funciones de la 5.1 | −0.8201 [−1.02, −0.65] |
| `cnn_s0` | **despliegue**: CNN 1-D dilatada, campo receptivo 339 | `paralelo/etapa7/cnn_s0.pt` `4d133cc7…` | −0.6366 [−0.73, −0.55] |
| `bilstm_s0` | BiLSTM, inferencia por sub-tramo completo (regla de la Etapa 7) | `bilstm_s0.pt` `7f16185a…` | −0.6921 [−0.84, −0.57] |
| `cnn_r1_s0` | misma CNN con kernel 1 (sin contexto vertical; control) | `cnn_r1_s0.pt` `2cab079c…` | −0.6822 [−0.81, −0.57] |

Verificado el 2026-11-30 con el conector de Drive (solo lectura): los cinco orígenes existen, y las huellas de los `.pt` son las de `cierre_etapa7.json`. La reproducción exacta del joblib sobre el pliegue 0 ya quedó registrada en la sección 5 (celdas de las sesiones 18–19, diferencia máxima 0.0). Se repite como control en C3.

## 3. Contrastes declarados

Diferencia pareada pozo a pozo con `paired_difference` (bootstrap por pozos, B = 2000, semilla 0, IC 95% por percentiles). **Real** si el IC 95% excluye 0. **Robusto** si además lo excluye el IC de Bonferroni con k = 3 (nivel 1 − 0.05/3 ≈ 98.33%, mismos remuestreos).

1. `cnn_s0 − logistica`: lo que aporta el modelo de despliegue sobre la referencia por fila.
2. `cnn_s0 − constante`: el piso trivial (protocolo §6: todo modelo real debe superarlo con diferencia real).
3. `cnn_s0 − cnn_r1_s0`: lo que aporta el contexto vertical, con la misma arquitectura y el mismo entrenamiento.

Todo lo demás es **descriptivo** y no lleva veredicto: los IC por modelo, `bilstm_s0`, las complementarias, los estratos, las clases, la brecha frente al pliegue 0 y la confianza por capa. Los contrastes se calculan desde `por_pozo` de `registro_prueba.json`, sin volver a leer la etiqueta.

## 4. Predicciones antes de correr

Razonamiento: el pliegue 0 resultó más fácil que el pool (constante −1.07 frente a −1.22 en la validación cruzada de 96 pozos; logística −0.82 frente a −0.92). La prueba fue estratificada con el mismo algoritmo que los pliegues, así que su dificultad debería parecerse más al promedio del pool que al pliegue 0. Además contiene `Halite` (1 pozo, no evaluable por clase), `Anhydrite` y `Chalk`, que el pliegue 0 no tiene. A eso se suman el optimismo de la parada temprana (0.018, Etapa 7) y la designación por validación.

| # | predicción | rango |
|---|---|---|
| P1 | constante | −1.35 a −1.05 (punto −1.20) |
| P2 | logística | −1.05 a −0.80 (punto −0.92) |
| P3 | cnn_s0 | −0.85 a −0.62 (punto −0.72) |
| P4 | bilstm_s0 | −0.90 a −0.65 (punto −0.77) |
| P5 | cnn_r1_s0 | −0.88 a −0.65 (punto −0.76) |
| P6 | `cnn_s0 − logistica` | +0.08 a +0.30; real; gana en ≥ 14 de 22 pozos |
| P7 | `cnn_s0 − constante` | +0.30 a +0.60; real y robusto; gana en ≥ 19 de 22 |
| P8 | `cnn_s0 − cnn_r1_s0` | −0.02 a +0.10; **no real** (en el pliegue 0, s0: +0.046 [−0.016, 0.112]) |
| P9 | brecha de `cnn_s0` (prueba − pliegue 0) | −0.20 a 0.00 (punto −0.08); la de la logística entre −0.20 y 0.00 |
| P10 | F1 macro de `cnn_s0` (9 clases evaluables) | 0.24 a 0.38; mayor que la logística |
| P11 | orden de los puntajes | cnn_s0 ≥ cnn_r1_s0 y bilstm_s0 > logística > constante (cnn_r1_s0 y bilstm_s0 pueden invertirse) |
| P12 | confianza por capa de `cnn_s0` (sin etiqueta) | proporción del espesor en nivel bajo mayor que en el pliegue 0 (24%) |

**Alarma de resultado sospechosamente bueno** (se detiene y se busca fuga antes de interpretar nada): `cnn_s0` en la prueba mejor que −0.55 (límite superior de su IC del pliegue 0), cualquier modelo mejor que en el pliegue 0 por más de 0.10, o `cnn_s0 − constante` mayor que +0.80. Revisión en ese caso: huellas de las predicciones, ausencia de etiqueta en la cuenta alterna y en las entradas, partición `c55dc4d0`, y que el archivo de trabajo tenga la etiqueta en NaN en los 22 pozos.

## 5. Re-evaluación (protocolo §4)

- **Error en el código de evaluación** (descubierto después de `evaluate_test`): se recalcula sobre **las mismas** predicciones (misma huella) con `reentry=True` y el motivo escrito. Queda como segunda entrada en `registro_prueba.json`; ambas se reportan.
- **Error de datos o de predicción** (por ejemplo, predicciones de un modelo distinto al declarado o un transform mal aplicado): se rehacen las predicciones de la misma lista, sin cambios de diseño, se reportan ambas evaluaciones y el resultado queda marcado "prueba ya vista".
- **Nunca** se re-evalúa por un resultado decepcionante, ni se agrega, quita o sustituye un modelo, ni se cambia la regla de decisión después de ver la prueba.
- Un control que falla **antes** de `evaluate_test` (huellas, reproducción del pliegue 0, filas) no es re-evaluación: se detiene, se busca la causa y se corrige antes del único uso.

## 6. Plan de ejecución y de las dos cuentas

### C1 — cuenta alterna (juanjomorales2684), GPU
- Allí **nunca** se usan el sellado, el curado ni el consolidado. Las curvas de los pozos de prueba salen de `load_split(["test"], labels=False)` sobre el archivo de trabajo, que ya trae la etiqueta en NaN en esos pozos.
- **Copia mínima a verificar** (existe desde la sesión 33 y no se ha verificado desde entonces; lo que falte o no coincida se rehace desde la cuenta principal con huellas):
  - `equipo/`: `acceso_datos.py`, `metricas.py`, `revision_notebooks.py`, `penalty_matrix.npy` (`c312481a…`), `etapa4_particion.csv` (`c55dc4d0…`), `etapa4_pool_trabajo.parquet` (`45a0ed6f…`), `manifiesto_equipo.json`.
  - Etapa 6: `representacion.json` y los demás archivos que lee la arquitectura en la celda 273 (`bordes.json`, `desbalance.json`), con las huellas de `cierre_etapa6.json`.
  - Pesos: `cnn_s0.pt` `4d133cc7…`, `bilstm_s0.pt` `7f16185a…`, `cnn_r1_s0.pt` `2cab079c…`.
  - Predicciones guardadas del pliegue 0 de las tres redes (para el control): `pred_pliegue0_cnn_s0.parquet` `ea453cf0…` y las de `bilstm_s0` y `cnn_r1_s0`, con las huellas de `config_suavizado.json` → `entradas_pred_sha256`.
- **Determinismo**: `cudnn.deterministic = True`, `cudnn.benchmark = False`, como en la 273. Se registra el tipo de GPU.
- **Control previo (se detiene si falla)**: con las mismas funciones, las tres redes reproducen sus predicciones guardadas del pliegue 0 con `y_pred` idéntico y máx. |Δp| = 0.0. Precedente: en la sesión 33 se logró la reproducción exacta en otra cuenta y otra T4. Si la GPU asignada no es una T4 y la reproducción no es exacta, se detiene y se decide con Juan José; no se relaja la tolerancia por cuenta propia.
- **Predicción de la prueba**: misma representación y mismo `transform` (estadísticos de los pliegues 1–4 en `representacion.json`); todas las filas de los 22 pozos.
  - Controles: 242,918 filas, 22 pozos = los de la partición, claves (`WELL`, `DEPTH_MD`) únicas, probabilidades finitas que suman 1 (< 1e-5) y argmax = `y_pred`.
- **Productos** (en `paralelo/etapa9/prueba/` de la cuenta alterna): `pred_prueba_cnn_s0.parquet`, `pred_prueba_bilstm_s0.parquet`, `pred_prueba_cnn_r1_s0.parquet` (`WELL`, `DEPTH_MD`, las 12 `p_<código>`, `y_pred`; sin etiqueta) y `huellas.json` (sha256 de los tres parquet y de cada entrada usada, resultado del control, GPU, versiones de torch y CUDA).

### C2 — traslado
- Van de la principal a la alterna solo los archivos de la lista de C1 que falten o no coincidan. Vuelven de la alterna a la principal **solo** los 3 parquet y `huellas.json`.
- Al llegar se verifican las 3 huellas contra `huellas.json` y contra las impresas en la salida de C1 (pegada en el chat). Cualquier diferencia detiene el trabajo.

### C3 — cuenta principal, CPU
1. Arranque mínimo (monta Drive, rutas, `equipo/`) y verificación de las huellas de C2.
2. **Constante**: clase más frecuente de los pliegues 1–4 con `load_split(["fold1".."fold4"])` (debe ser 65000); predicción = esa clase en todas las filas de la prueba.
3. **Logística**: preprocesamiento con las funciones de la 5.1 ajustadas con los pliegues 1–4; control previo: el joblib (`e7d1e4ad…`) reproduce exactamente sus predicciones guardadas del pliegue 0. Si falla, se detiene. Luego predice la prueba (`labels=False`).
4. **Ensayo** con `evaluate_test(..., dry_run=True)` sobre el pliegue 0 con la misma tabla de cinco columnas armada desde las predicciones guardadas. Debe reproducir los puntajes del pliegue 0 de la tabla de la sección 2 (tolerancia 1e-9). Agrega la entrada 6 a `registro_ensayo.json`.
5. **Tabla única** `pred_prueba_lista.parquet`: `WELL`, `DEPTH_MD` y las cinco columnas `y_pred` de la sección 2, con huella fijada antes de llamar a `evaluate_test`.
6. **`evaluate_test` en modo real, una sola vez**, con la lista completa (`dry_run=False`, `metric_fn = evaluate`, `code_version` = commit de la rama más sha256 del notebook). Escribe `registro_prueba.json` (se niega si ya existe).
7. Contrastes de la sección 3 desde `por_pozo`, tabla de resultados, verificación de las predicciones P1–P12 y de la alarma.
8. Confianza por capa de `cnn_s0` sobre la prueba, sin etiqueta: capas de `y_pred` constante y nivel alto/medio/bajo con los umbrales de la Etapa 8 (0.80 / 0.60).
9. MLflow: experimento `etapa9`, corrida `evaluacion-prueba` (una vez, con guardia), `uso_prueba = true`, huellas de las predicciones, del sellado y de `registro_prueba.json`. Artefactos en Drive. Misma verificación posterior que `adopcion-oficial`.

### C4 — después
Queda prohibido cualquier otro uso de la etiqueta de prueba. Re-analizar las predicciones y las métricas ya registradas sí está permitido (protocolo §4): análisis de error de la prueba sobre `registro_prueba.json` y sobre las predicciones con huella.

## 7. Límites declarados

- La lista incluye solo modelos del custodio, por decisión del equipo. Después de este uso, ningún modelo nuevo puede ir a la prueba sin un segundo uso.
- 17 de los 22 pozos de prueba estuvieron en el entrenamiento de la competencia FORCE (protocolo §4). No se usó nada publicado, pero el resultado no es comparable con el tablero de la competencia.
- Las correcciones manuales de `SP` de la Etapa 2 se aplicaron a los 118 pozos antes de la partición; un pozo nuevo real no las tendría (diferencia entre entrenamiento y servicio, Etapa 6).
- Con 22 pozos, el IC de un modelo mide ~0.4. La herramienta de comparación es la diferencia pareada.

## Enmiendas y desviaciones

| # | fecha | enmienda | momento | motivo |
|---|---|---|---|---|
| D1 | 2026-11-30 08:33 | la copia mínima de la sesión 33 ya no existía en la cuenta alterna; se rehízo desde la cuenta principal con un zip de los 19 archivos (`copia_alterna_c9.zip` `fce53525…`, 274.1 MB), verificado por huella antes y después de descomprimir | antes de C1 | información nueva (la copia no estaba) |
| E1 | 2026-11-30 09:09 | la confianza por capa en la prueba se recalculó cortando las capas también en los límites de sub-tramo; el control contra la Etapa 8 pasó de `False` (5,222 capas frente a 5,240) a `True` | después de `evaluate_test`, antes de interpretar; solo afecta a la tabla de confianza y a P12 (sin etiqueta) | **error de Claude**: la primera definición cortaba solo al cambiar de pozo |

## Resultados

### Ejecución (todos los controles en `True`)
- **C1** (cuenta alterna, Tesla T4, torch 2.14.1, cuDNN determinista): copia mínima con 19/19 huellas y sin sellado, curado ni consolidado. Reproducción exacta del pliegue 0 en las tres redes (`y_pred` idéntico, máx. |Δp| = 0.0; 234,596 filas, 20 pozos, 47 sub-tramos). Prueba: 242,918 filas, 22 pozos, 58 sub-tramos; 7/7 controles por red. Predicciones: `pred_prueba_cnn_s0.parquet` `ff9f8477…`, `pred_prueba_bilstm_s0.parquet` `fd0471bb…`, `pred_prueba_cnn_r1_s0.parquet` `60bdbcdd…`; `huellas.json` `b0157626…`.
- **C2**: las 4 huellas coinciden al llegar a la cuenta principal (traslado manual por el navegador).
- **C3**: constante = 65000 (moda de los pliegues 1–4); la logística (joblib `e7d1e4ad`, C = 0.01) reproduce exactamente sus predicciones del pliegue 0; `pred_prueba_logistica.parquet` `0b772a77…`, `pred_prueba_constante.parquet` `489f83e8…`. Tabla única `pred_prueba_lista.parquet` `39396beb…`. Ensayo en el pliegue 0 (entrada 6 de `registro_ensayo.json`): los cinco puntajes iguales a los registrados (< 1e-9).
- **Uso único**: `evaluate_test(dry_run=False)` a las 09:05 → `registro_prueba.json` `28a2c732…` (1 entrada, 242,918 filas, 22 pozos, huella de predicciones = tabla). Alarmas: ninguna. `resultados_prueba.json` `8f23e604…`. MLflow `etapa9` / `evaluacion-prueba` `218a2a0209164728bc3a4da6e3402685` (`uso_prueba = true`, 91 métricas, 4 artefactos en Drive); base `9c747974…` (107 corridas).

### Puntajes (prueba, 22 pozos)

| modelo | prueba | IC 95% | pliegue 0 | brecha | F1 macro | exactitud | borde | interior | sin ventana |
|---|---|---|---|---|---|---|---|---|---|
| constante | −1.1924 | [−1.42, −0.98] | −1.0718 | −0.121 | 0.086 | 0.629 | −1.589 | −1.168 | −2.150 |
| logística | −0.8567 | [−1.01, −0.72] | −0.8201 | −0.037 | 0.254 | 0.722 | −1.266 | −0.829 | −1.302 |
| **cnn_s0** | **−0.8069** | [−1.03, −0.62] | −0.6366 | −0.170 | **0.356** | 0.716 | −1.187 | −0.783 | −1.013 |
| bilstm_s0 | −0.8429 | [−1.05, −0.67] | −0.6921 | −0.151 | 0.264 | 0.709 | −1.091 | −0.827 | −1.158 |
| cnn_r1_s0 | −0.8073 | [−1.00, −0.65] | −0.6822 | −0.125 | 0.295 | 0.719 | −1.093 | −0.789 | −0.912 |

### Contrastes declarados

| contraste | diferencia | IC 95% | real | IC Bonferroni | robusto | gana a–b |
|---|---|---|---|---|---|---|
| cnn_s0 − logística | +0.050 | [−0.134, 0.190] | **no** | [−0.188, 0.220] | no | 16–6 |
| cnn_s0 − constante | +0.386 | [0.255, 0.524] | sí | [0.230, 0.570] | **sí** | 20–2 |
| cnn_s0 − cnn_r1_s0 | +0.0004 | [−0.153, 0.120] | **no** | [−0.191, 0.146] | no | 15–7 |

### Predicciones
Cumplen P1–P5, P7–P12 (11 de 12). **Falla P6**: la ventaja de `cnn_s0` sobre la logística (+0.050) quedó por debajo del rango (+0.08 a +0.30) y no es real. P12 (después de E1): proporción de filas en confianza baja 23.7% en la prueba frente a 21.9% en el pliegue 0 (alta 55.4% / 52.0%; 5,703 capas).

### Lectura (verificado frente a supuesto)
- **Verificado**: en pozos no vistos, `cnn_s0` supera con claridad al piso trivial, pero **no se distingue de la logística en la métrica principal**; gana en 16 de 22 pozos, y unos pocos pozos donde pierde por mucho anulan la media. En lo descriptivo, la red recupera mejor las clases minoritarias (F1 macro 0.356 frente a 0.254) y es mejor en el borde y en los sub-tramos cortos; en el interior, las dos quedan parecidas.
- **Verificado**: el contexto vertical no aporta en la prueba (`cnn_s0` ≈ `cnn_r1_s0`, +0.0004). Es coherente con el pliegue 0 en `s0` (+0.046, no real).
- **Supuesto, a examinar**: las tres redes pierden entre 0.13 y 0.17 frente al pliegue 0 y la logística solo 0.04. La explicación más probable es el optimismo del pliegue 0 para las redes (parada temprana, contrastes y designación sobre los mismos 20 pozos; 29 reusos acumulados), frente a la validación cruzada anidada de la logística. Implicación para el informe: la ventaja de +0.18 del pliegue 0 estaba inflada.
- **Sin cambios por la prueba**: `cnn_s0` sigue siendo el modelo de despliegue (designado por validación; la prueba no elige). No se reentrena ni se ajusta nada con este resultado.

### Desde aquí (C4)
Queda prohibido cualquier otro uso de la etiqueta de prueba. El análisis posterior (por pozo, por clase y por estrato) se hace solo desde `registro_prueba.json` y `resultados_prueba.json`.
