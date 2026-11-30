# Cierre de la Etapa 8 — Interpretabilidad, incertidumbre y análisis de error (trabajo paralelo)

Estado: **CERRADO** (sesión 34, 2026-11-29; bloques 0–5; **54 controles K1–K4 en `True`**; verificación posterior de MLflow 7/7). Prerregistro (decisiones Z1–Z9 y controles) aprobado por Juan José el 2026-11-29 a las 18:33, antes de escribir código. Trabajo paralelo, no oficial (reglas de la sesión 18). Productos en `paralelo/etapa8/cierre/` (`cierre_etapa8.json` `74a84861`); MLflow `paralelo-etapa8` / `cierre-etapa8` `8ea683c34a3b4f1cb9964c4a44b9e9b8`, `oficial = false`. Nada en `equipo/`; sin `evaluate_test`; sin predicciones; sin reentrenar ni correr modelos; sin GPU; **ninguna carga con etiqueta**. **Etapa 8 completa en el trabajo paralelo.**

## Revisión inicial (sesión 34)

Fuentes: hoja de ruta (Etapa 8), bitácora (raíz del proyecto), documentos de OE1–OE4, `etapa6-objetivo4-desbalance.md` y `etapa7-objetivo4-comparacion.md` (plantillas de cierre), notebook, `mlflow.db`, configs y cierres de Drive (descargados con el conector, solo lectura), repositorios clonados y material del proyecto.

### Verificado
- Notebook: no venía adjunto; se usó el de Drive (`Proyecto_Integrador_II.ipynb`, sha256 `985cb656…`, 363 celdas, modificado 2026-11-29 17:49). La 8.4 termina en 8a–8c con control 9 en `True`.
- Huellas registradas = archivos en Drive: `config_suavizado.json` `b2e64eed…`, `config_calibracion.json` `3e37aede…`, `config_analisis_error.json` `0dfcb4a1…`, `config_saliencia.json` `cbc93387…`; `cierre_etapa6.json` `ba5a13db…`; `cierre_etapa7.json` `e4f875f8…`; `designacion_despliegue.json` `16ae1ddf…`; `costo_minimo.json` `35d08229…`; `mlflow_run_ids.json` de OE1 `b0933ac1…`, OE3 `1f77a636…`, OE2 `cd49b02d…`, OE4 `a52bb1fa…`.
- `mlflow.db` en Drive: sha256 `41ec8e9978426c5a4fdc27f4cfd72a01021ecddf4594a50f88ec3db893717daf`, esquema `f4a9b2c7d1e6`, 104 corridas, todas FINISHED y activas: Default 0, `paralelo-etapa5` 21 (6 madres + 15 hijas), `paralelo-etapa6` 6, `paralelo-etapa7` 47 (14 madres/decisiones + 33 hijas), `paralelo-etapa8` 30 (6 madres/decisiones + 24 hijas). `paralelo-etapa8` tiene `artifact_location = /content/mlruns/4`; las Etapas 5–7 apuntan a Drive.
- Repositorios (clonados 2026-11-29): equipo sin cambios (`58c34af`; ramas `main` y `etapa4-completa`; sin rama paralela; sin `mlflow` en `requirements.txt`); curso sin cambios (`6ebcff2`; 12 ramas remotas, ninguna adelante de `main`). Lista de PR no consultable (sin acceso a la API desde la sesión).
- Sistemas de Aprendizaje Automático: nada nuevo en el proyecto; solo la rúbrica (versionado de datos, modelos y experimentos; MLflow o equivalente; reproducibilidad).
- Permisos en Drive: la carpeta del custodio y `etapa4_prueba_sellada.parquet` tienen solo al propietario. La limpieza de accesos de editora registrada como pendiente en la sesión 33 ya está hecha. La copia en la otra cuenta no es visible desde aquí.

### Inconsistencias registradas
1. **Corrida duplicada `ventaneo` confirmada**: `8a2b5bbd12134a71b682234e98f705ac` (inicio 2026-11-28 09:59:44 −05) junto a `408174bf…` (2026-11-21 07:25:45). Mismos 9 parámetros y 6 métricas; etiquetas iguales salvo `notebook_sha256`; creada dos minutos antes de la primera corrida de `paralelo-etapa8` (10:01:44), coherente con la re-ejecución de la celda 244 en la sesión 30 (su salida guardada muestra ese `run_id`). La propia 244 copió la base a Drive. Sus 4 artefactos están en `artefactos/etapa6/8a2b5bbd…/artifacts/`. El inventario de `cierre_etapa6.json` (4 corridas + cierre) quedó desactualizado; el archivo sigue intacto.
2. **Alcance de la inconsistencia 6** (artefactos de OE1–OE3 en `/content/mlruns/4`): 29 corridas. Se perdieron archivos con equivalente en Drive y diccionarios de `log_dict`: 9 `evaluate_pliegue0.json` (OE1; equivalentes: `evaluate_pliegue0_*.json` de la Etapa 7 para λ* = ∞ y `evaluate_pliegue0_cnn_r1_s*_hsmm.json`) y 15 `evaluate_pliegue0_costo_minimo.json` (OE3; en Drive solo hay el resumen de `costo_minimo.json` → `descriptivo` con principal, F1 macro, exactitud, algunas exhaustividades y estratos; la base guarda las métricas `cm_val_*`; la confusión y las métricas por clase completas no son recuperables como archivo, solo recalculables desde las predicciones con huella).
3. La celda 243 instala `mlflow` sin versión; un MLflow más nuevo que el que creó la base podría exigir migrar el esquema. Hoy la última versión es 3.18.0 (la usada). Se fija `mlflow==3.18.0` en una celda nueva (Z7).
4. La 8.4 tiene 15 celdas de código (348–362), no 14 (documento de OE4 y control 9); la carpeta `saliencia/` tiene 22 archivos (15 productos + `mlflow_run_ids.json` + config + 2 cachés + 4 figuras). Conteos sin efecto.
5. La lista de arranque de la bitácora (238–241, 247, 248, 272, 316, 243) sobra para el cierre y la 238 carga el pool con etiqueta.
6. El notebook en Drive es un archivo nuevo (creado 2026-11-29 18:00, ID distinto del de sesiones previas); la corrida `saliencia` apunta al notebook de la otra cuenta. El vínculo de trazabilidad es `notebook_sha256`, no el ID del archivo.
7. Observación sin acción (no es de la Etapa 8): las 15 hijas de `paralelo-etapa5` no tienen la etiqueta `oficial`.

## Decisiones (aprobadas por Juan José el 2026-11-29)

| # | decisión | valor |
|---|---|---|
| Z1 | controles | K1–K4 (abajo) |
| Z2 | inconsistencia 6 | **documentar con puente verificable**: ni re-registro en las mismas corridas (`log_artifact` escribe en la `artifact_uri` de cada corrida, que sigue en `/content/mlruns/4`; arreglarlo exige editar la base con SQL), ni corridas nuevas (29 duplicados), ni cambiar la ubicación del experimento (no afecta a corridas existentes). `cierre_etapa8.json` lleva la tabla `run_id` → artefactos esperados → archivo de Drive y sha256, con equivalencia por métricas para los `log_dict`. Fuente de verdad: productos en Drive con huella. Límite declarado: la interfaz de MLflow no muestra esos artefactos. Dependencia: `paralelo-etapa9` con `artifact_location` en Drive |
| Z3 | corrida duplicada | no se borra (ni borrado lógico); se le agregan dos etiquetas: `duplicado_de = 408174bf2cf94d828c78c1e9ca21e5ed` y `motivo = re-ejecucion accidental de la celda 244 en la sesion 30; parametros, metricas y artefactos identicos (cierre de la Etapa 8)` |
| Z4 | "predicciones finales suavizadas" | = `paralelo/etapa7/pred_pliegue0_cnn_s0.parquet` (`ea453cf0…`, 12 probabilidades + `y_pred`) + `paralelo/etapa8/calibracion/intervalos_pliegue0_cnn_s0.parquet` (`7b86c9a1`, confianza por capa). No se copia ni se renombra; se declara en `cierre_etapa8.json` → `predicciones_finales`, con la cadena: OE1 sin suavizado (λ* = ∞ por la regla sin etiqueta; resultado negativo prerregistrado), OE3 T = 1 y argmax, modelo de despliegue `cnn_s0` (`4d133cc7…`). Son predicciones del pliegue 0, no de la prueba |
| Z5 | notebook | bloque 0: borrar la 317 (versión fallida del bloque 2 de OE1; si se corre después de la 318 sobrescribe `PRM8` con `rho` NaN; no escribe archivos); anotar el encabezado de la 8.2 (orden de ejecución); no mover la 8.2 (lee los intervalos de la 8.3); agregar el encabezado `## Cierre de la Etapa 8` al final. Desde la 318, la numeración de celdas baja en uno |
| Z6 | rama paralela | lista de la sección "Rama paralela"; excepciones: `cnn_s0.pt` y `pred_pliegue0_cnn_s0.parquet` |
| Z7 | MLflow | `mlflow==3.18.0` en celda nueva; la 243 no se toca |
| Z8 | arranque | una celda nueva que monta Drive, define rutas e importa `file_sha256`, `scan_notebook` y `mlflow_scalars` desde `equipo/`; ninguna de las celdas 238–316 |
| Z9 | alcance | sin GPU, sin modelos, sin predicciones, sin etiqueta; solo huellas, inventarios y productos |

## Prerregistro (escrito antes de ejecutar código)

### Frontera
- Ninguna celda nueva llama a `load_split` ni lee el curado, el consolidado, el sellado o el archivo de trabajo. Sin etiqueta en memoria; sin prueba en memoria.
- Lectura de la base: K3 trabaja sobre una copia en `/content` abierta con `sqlite3` en modo de solo lectura. La única escritura en MLflow es el bloque 5 (una vez).
- Nombres nuevos con sufijo `_c8` / prefijo `C8_`, verificados contra el notebook.
- Si un control da `False`, el cierre se detiene hasta encontrar la causa.

### Valores de referencia
- Notebook después del bloque 0: 363 celdas; resumen por celdas de las 363 primeras (sha256 de las líneas `i\ttipo\tsha256(fuente)`) = **`069c9f91b6ca944d7152fe162d5bc20ab28cd6acbb0fa3d9aaaaa39c2609f2c7`**. Verificado fuera de Colab: frente a `985cb656…` solo cambian la 317 (borrada), la 336 (una línea agregada) y la cabecera nueva; salidas idénticas en las otras 361; `scan_notebook` vacío; un espacio agregado en otra celda cambia el resumen (control negativo). Supuesto: Colab no altera las fuentes al guardar.
- Inventarios (nombre: sha256[:8]), según las celdas de cierre de cada objetivo:
  - `suavizado/` (12): `config_suavizado.json` b2e64eed, `contrastes_suavizado.json` f6e9058b, `densidad_contactos.csv` c87eaefc, `evaluate_pliegue0_cnn_r1_s0_hsmm.json` 7b4249d4, `…_s1_hsmm.json` 9eb44322, `…_s2_hsmm.json` c36c63f6, `mlflow_run_ids.json` b0933ac1, `parametros_hsmm.json` 69fd36b2, `pred_pliegue0_cnn_r1_s0_hsmm.parquet` 18f95c93, `…_s1_hsmm.parquet` bf2be624, `…_s2_hsmm.parquet` cde2ad7f, `seleccion_lambda.json` 2916dc3a.
  - `calibracion/` (13): `calibracion.json` 3dcd19ae, `config_calibracion.json` 3e37aede, `costo_minimo.json` 35d08229, `designacion_despliegue.json` 16ae1ddf, `diagnostico_temperatura.json` 67c63465, `etapa8_3_columna_25-4-5.png` c7e14b97, `etapa8_3_confiabilidad.png` 90f0f412, `etapa8_3_confianza_capas.png` bb4f7492, `intervalos_pliegue0_bilstm_s0.parquet` 08d182e2, `intervalos_pliegue0_cnn_r1_s0.parquet` 7ba0db3f, `intervalos_pliegue0_cnn_s0.parquet` 7b86c9a1, `mlflow_run_ids.json` 1f77a636, `validacion_confianza.json` dd6688e7.
  - `analisis_error/` (16): `asociaciones.json` f671ca4a, `config_analisis_error.json` 0dfcb4a1, `contactos.csv` f75c9854, `descomposicion.csv` 087306b7, `estratos.csv` 9b2bb5ca, `etapa8_2_descomposicion.png` f7b8b903, `etapa8_2_separabilidad.png` 312104d9, `etapa8_2_tipologia.png` bed90554, `etiqueta.json` ec879bd9, `grupos.csv` 87051377, `mlflow_run_ids.json` cd49b02d, `perfiles_pliegues1-4.csv` 2cdc8e03, `pozos.parquet` 73923a7d, `separabilidad_pliegues1-4.csv` 90d38bc6, `tipologia.csv` c610a9e9, `tipologia_cruces.csv` 6ba81f18.
  - `saliencia/` (22): `cache_ig.npz` 97c4f393, `cache_oclusion.npz` e0e68e0b, `carbon.csv` af668129, `config_saliencia.json` cbc93387, `contrastes_oclusion.json` 93685d3d, `cordura.json` 690df904, `cuotas.csv` 520348b2, `distancia_pozos.csv` 0a41503a, `etapa8_4_curvas.png` 2114ffec, `etapa8_4_oclusion.png` b6084139, `etapa8_4_perfil.png` 4e8a94e7, `etapa8_4_pozo_30-3-3.png` f095c8dc, `etiqueta_agregada.csv` 527d6892, `frontera.csv` 2db2d208, `ig_muestra.parquet` a85359db, `mlflow_run_ids.json` a52bb1fa, `oclusion.csv` 1694456b, `perfil_bandas.csv` dc769c67, `perfil_vertical.csv` 3f8a8b10, `pozo_30-3-3.csv` 11c12456, `reproduccion.json` d9789681, `semillas.csv` 0a13297e.
- Corridas de `paralelo-etapa8` (30): las de los cuatro `mlflow_run_ids.json` (OE1 11: `suavizado-hsmm`, 9 hijas `*_hsmm`, `seleccion-suavizado`; OE3 17: `calibracion-costo-minimo`, 15 hijas `*_cal`, `designacion-despliegue`; OE2 1: `analisis-error`; OE4 1: `saliencia`).

### Controles de aceptación
- **K1. Productos de OE1–OE4**
  - K1a. Las cuatro configs con su sha256 completo (arriba).
  - K1b. Cada carpeta (`suavizado/`, `calibracion/`, `analisis_error/`, `saliencia/`) contiene exactamente los archivos del inventario y cada sha256[:8] coincide.
  - K1c. Entradas intactas: cada huella de entrada declarada en las cuatro configs (`entradas_pred_sha256`, `entradas_sha256`, `origen_sha256` cuando apunta a un archivo) = archivo actual.
  - K1d. Etapas 5–7 intactas: `cierre_etapa6.json` (`ba5a13db…`) y sus 7 productos; `cierre_etapa7.json` (`e4f875f8…`), sus `productos_sha256` y los 33 `.pt` de `modelos_sha256`; `paralelo/etapa5/tabla_comparativa.csv` (`a0c92481`) y `oof_logreg.parquet` (`206eeefe`).
- **K2. Productos de la hoja de ruta**
  - K2a. Predicciones finales (Z4), sin etiqueta: `designacion_despliegue.json` dice `cnn_s0`, argmax, T = 1, `pred_sha256` = `ea453cf0…` y `pesos_sha256` = `4d133cc7…` = archivos actuales; `config_suavizado.json` → `salidas_pred_sha256[cnn_s0]` = `entradas_pred_sha256[cnn_s0]` (sin suavizado); `costo_minimo.json` → `adopcion.cnn` falso; objeto de OE2 y OE4 = `cnn_s0`; predicciones: 234,596 filas, probabilidades que suman 1 (< 1e-5), argmax = `y_pred`; intervalos: 5,240 capas que suman 234,596 filas.
  - K2b. Análisis de error documentado: inventario de `analisis_error/` (K1b) y `decisiones_que_cambian_predicciones = 0`.
  - K2c. Figuras de interpretabilidad y calibración: los 10 PNG (3 de OE3, 3 de OE2, 4 de OE4) con su huella.
- **K3. Registro de experimentos** (copia de solo lectura de la base)
  - K3a. sha256 de la base antes del bloque 5 = `41ec8e99…` (si cambió, se detiene).
  - K3b. Inventario global: 5 experimentos con 0 / 21 / 6 / 47 / 30 corridas, todas FINISHED y activas; `paralelo-etapa7` contiene los `run_id` de `cierre_etapa7.json` y `cierre-etapa7` `1e2cd53476e543899ed1e569f6e8cc92`.
  - K3c. `paralelo-etapa8`: los 30 `run_id` = unión de los cuatro `mlflow_run_ids.json`, nombres esperados, 6 madres/decisiones y 24 hijas, todas con `oficial = false`.
  - K3d. Duplicada (Z3): dos `ventaneo` en `paralelo-etapa6` (`408174bf…` y `8a2b5bbd…`), parámetros y métricas iguales, etiquetas iguales salvo `notebook_sha256`; inicio de la duplicada entre la primera corrida de la Etapa 7 y la primera de la Etapa 8; los 4 artefactos de cada una en Drive con sha256 = `cierre_etapa6.json`; las otras 4 corridas de la Etapa 6 = `cierre_etapa6.json` → `mlflow_paralelo_etapa6` + `cierre-etapa6`.
  - K3e. Artefactos de `saliencia`: 20 archivos en `artefactos/etapa8/4ad07043…/`; cada uno = su producto en `saliencia/` y = `productos_sha256.json`.
  - K3f. Puente de OE1–OE3 (Z2): las 29 corridas tienen `artifact_uri` en `/content/mlruns/4` (estado esperado: "perdido", declarado); tabla de equivalencias por corrida; OE1: métricas `val_*` de las 9 hijas = `mlflow_scalars` del JSON equivalente en Drive (tolerancia 1e-9); OE3: `cm_val_score_pozo`, `cm_val_f1_macro` y `cm_val_exactitud` de las 15 hijas = `costo_minimo.json` → `descriptivo[<salida>_cm]` (`principal`, `f1_macro`, `exactitud`; tolerancia 1e-9). La confusión y las métricas por clase de costo mínimo quedan declaradas como no recuperables como archivo.
- **K4. Guardianes**
  - K4a. `scan_notebook` vacío después de `# 5.`.
  - K4b. `registro_ensayo.json` con 5 entradas; sin `registro_prueba.json`.
  - K4c. `equipo/` con los mismos 7 archivos; huellas de partición (`c55dc4d0`), archivo de trabajo (`45a0ed6f`) y matriz (`c312481a`) = `manifiesto_equipo.json`.
  - K4d. Notebook: resumen de las 363 primeras celdas = `069c9f91…`; las celdas posteriores son solo las del cierre y ninguna contiene `load_split(`.
  - K4e. Reúso del pliegue 0: `config_saliencia.json` → `reuso_pliegue0` = 0 decisiones y acumulado "27 -> 29"; `config_analisis_error.json` → 0 decisiones que cambian predicciones. El cierre agrega 0 y 0.
  - K4f. Sin etiqueta ni prueba en memoria (ninguna variable global con nombre de prueba ni `DataFrame` con la columna de litofacies).

### Productos y MLflow
- `paralelo/etapa8/cierre/cierre_etapa8.json`: controles, huellas completas de los productos de OE1–OE4 y de los insumos, `predicciones_finales` (Z4), inventario de MLflow, duplicada (Z3), tabla de equivalencias (Z2), reúso, sha256 del notebook y de la base antes del bloque 5.
- MLflow `paralelo-etapa8` / `cierre-etapa8` (`tipo = cierre`, `etapa = 8`, `oficial = false`, huellas): una sola vez, con guardia (aborta si ya existe una corrida con ese nombre); artefacto `cierre_etapa8.json`; artefactos copiados a `paralelo/mlflow/artefactos/etapa8/<run_id>/`; etiquetas de Z3 en la duplicada; base copiada a Drive; verificación posterior: 105 corridas, `cierre-etapa8` una vez, etiquetas presentes, artefactos en Drive.

### Plan de bloques
0. Notebook: borrar la 317, anotar la 8.2, encabezado del cierre (entrega del notebook completo).
1. Arranque mínimo (Z8) y K1.
2. K2.
3. K3 (copia de solo lectura).
4. K4 y `cierre_etapa8.json`.
5. MLflow `cierre-etapa8` (una vez), etiquetas de la duplicada, copia de artefactos y verificación posterior.

## Rama paralela (después del cierre; push solo con aprobación)
- Rama propia desde `main` (`58c34af`), nunca a `main`. Todo bajo `paralelo/` y `docs/paralelo/`.
- **Entra**: notebook (8.9 MB); documentos `claude/etapa5-*` a `etapa8-*` y `cierre-etapa8.md`; JSON, CSV y PNG de `paralelo/etapa5/` a `etapa8/` (incluidos los cierres de las Etapas 6–8 y las tablas comparativas); parquet pequeños (`indice_recortes`, `subtramos_pool`, `intervalos_pliegue0_*` ×3, `pozos`, `ig_muestra`); excepciones: `cnn_s0.pt` y `pred_pliegue0_cnn_s0.parquet`; `paralelo/requirements-paralelo.txt` (`mlflow==3.18.0`, `torch`) y `.gitignore` propio; `paralelo/README.md` breve (no oficial, reglas, huellas).
- **Fuera**: los otros `.pt`, `ckpt/` y `*_last.pt`; las otras predicciones y `oof_logreg.parquet`; `cache_ig.npz` y `cache_oclusion.npz`; `mlflow.db` y `artefactos/`; `equipo/` (ya está); curado, consolidado, sellado y archivo de trabajo; la bitácora (correos de terceros y contexto personal; repositorio público).

## Enmiendas y desviaciones posteriores al prerregistro

| # | fecha | enmienda | momento | motivo |
|---|---|---|---|---|
| E1 | 2026-11-29 19:05 | K2a: el inicio de cada capa se reconstruye como suma acumulada de `filas` (el parquet de intervalos se guardó sin la columna `inicio`); `cubren_filas` queda como suma de filas; `clase_por_capa` (todo cambio de clase cae en un inicio de capa) se mantiene | la primera ejecución del bloque 2 falló con `KeyError` antes de calcular ningún control | **error de Claude**: tomó las columnas de la tabla en memoria de OE3, no del archivo guardado (OE2 ya había usado la suma acumulada) |
| E2 | 2026-11-29 19:14 | K4c ignora la carpeta `__pycache__` al listar `equipo/` | antes de ejecutar el bloque 4 en Colab (detectado en la prueba sintética) | Python puede crearla al importar los módulos; no es un archivo del equipo. En Colab no existía (K4c `True`) |
| E3 | 2026-11-29 19:16 | la inconsistencia 4 queda corregida: el control 9 de OE4 contaba las celdas de la 8.4 **sin su propia celda** (14 + 8c = 15). No era un error | después del bloque 3 | lectura del código de la celda 8c de la 8.4 |

## Resultados

Todos los bloques con teoría previa (intuición, ejemplo de 5 datos, esquema) y probados antes en un entorno sintético con la estructura de Drive (configs con las claves reales, copias trampa en `mlflow/artefactos/` y `ckpt/`), `acceso_datos.py`, `metricas.py` y `revision_notebooks.py` del repositorio, una **copia de la `mlflow.db` real** (K3 y bloque 5) y MLflow 3.18.0, con controles negativos en cada bloque. CPU; sin GPU; sin etiquetas.

### Bloque 0 — notebook
- Entregado completo (sha256 `6d512792…`, 363 celdas), subido por Juan José con "Administrar versiones". 317 borrada, 8.2 anotada, encabezado `## Cierre de la Etapa 8`. **Desde la antigua 318, la numeración de celdas baja en uno.**

### Bloque 1 — K1 (16/16 `True`)
- Configs con huella completa; los cuatro inventarios exactos (12, 13, 16 y 22 archivos); 32 entradas declaradas intactas; salidas del suavizado = crudas en las candidatas; Etapas 5–7 intactas (cierres, productos, 33 `.pt`, tabla de la Etapa 5). 144 archivos con huella.

### Bloque 2 — K2 (18/18 `True`)
- Cadena de decisiones coherente (designación `cnn_s0` / argmax / T = 1; OE1 salida cruda; OE3 sin costo mínimo; objeto de OE2 y OE4 = `cnn_s0`; huellas de predicción y pesos = designación).
- Predicciones: 234,596 filas, 20 pozos del pliegue 0, suma 1, argmax = `y_pred`. Intervalos: 5,240 capas (alta 315, media 713, baja 4,212 = OE3), clase y pozo por capa, confianza y nivel recalculados.
- 10 figuras. Análisis de error con 0 decisiones.

### Bloque 3 — K3 (12/12 `True`)
- Base `41ec8e99…` sin cambios; 0 / 21 / 6 / 47 / 30 corridas, todas FINISHED y activas; Etapa 8 = los cuatro `mlflow_run_ids.json` (6 madres/decisiones, 24 hijas, `oficial = false`).
- **Duplicada confirmada**: `8a2b5bbd…` (2026-11-28 09:59:44 −05) idéntica a `408174bf…` en parámetros, métricas, etiquetas (salvo `notebook_sha256`) y artefactos (= `cierre_etapa6.json`); fecha entre las Etapas 7 y 8.
- Artefactos de `saliencia` en Drive: 20, iguales a sus productos.
- **Puente de OE1–OE3**: 29 corridas con artefactos perdidos (ruta inexistente); 36 archivos con equivalente y huella en Drive; 24 equivalencias por métricas (9 de OE1, 15 de OE3), todas exactas.

### Bloque 4 — K4 (8/8 `True`) y `cierre_etapa8.json`
- `scan_notebook` limpio; 5 ensayos sin `registro_prueba.json`; `equipo/` intacto con huellas; resumen de las 363 celdas = `069c9f91…` (Colab no alteró las fuentes); celdas del cierre sin `load_split(` ni `evaluate_test`; reúso 0 decisiones / 29 afirmaciones; sin etiqueta ni prueba en memoria.
- **54 controles en `True`.** `paralelo/etapa8/cierre/cierre_etapa8.json`: sha256 **`74a848616af0c2b01bf2f013ee1d1250bd47bac14262b9dafbf1d6ecf29f2020`** (2026-11-29 19:14:47; notebook en ese momento `e8f2dbd9…`, 366 celdas).

### Bloque 5 — MLflow (una sola vez; verificación posterior 7/7 `True`)
- Cerrojos: JSON `74a84861` y base `41ec8e99…` recalculados antes de escribir; guardia por nombre.
- `paralelo-etapa8` / **`cierre-etapa8` `8ea683c34a3b4f1cb9964c4a44b9e9b8`** (`tipo = cierre`, `oficial = false`, huellas de partición, trabajo, notebook, cierre, base anterior, predicción y pesos del despliegue); artefacto `cierre_etapa8.json` copiado a `paralelo/mlflow/artefactos/etapa8/8ea683c3…/`.
- Etiquetas Z3 en `8a2b5bbd…` (`duplicado_de`, `motivo`).
- `paralelo/etapa8/cierre/mlflow_run_ids.json` `d149ad2a…`; base nueva en Drive **`358b763c9a408beace04efdad8341e8df01753ddddaff35ca769e11d65a31fb0`** (105 corridas).
- Verificación posterior contra la copia del bloque 3: nada borrado ni cambiado; solo una corrida nueva, sus parámetros y métricas, y las dos etiquetas de la duplicada.
- **Verificación independiente** (Claude, conector de Drive, solo lectura, después del bloque 5): `cierre_etapa8.json` `74a84861…` (54/54 `True`), base `358b763c…` con 105 corridas, etiquetas presentes en la duplicada, `cierre-etapa8` FINISHED, `mlflow_run_ids.json` `d149ad2a…`.

### Productos de la hoja de ruta (Etapa 8), verificados

| producto | evidencia | estado |
|---|---|---|
| predicciones finales suavizadas, comparadas contra la salida cruda | no se adoptó suavizado (OE1, resultado negativo prerregistrado): finales = crudas de `cnn_s0` (`ea453cf0…`), argmax, T = 1, con confianza por capa (`7b86c9a1…`); comparación con la cruda en `contrastes_suavizado.json`; K2a | **generado y verificado** |
| análisis de error documentado, con confusiones sistemáticas y lectura geológica | `etapa8-objetivo2-analisis-error.md`, `paralelo/etapa8/analisis_error/` (16 archivos); K1b, K2b | **generado y verificado** |
| figuras de interpretabilidad y evaluación de la calibración | 3 de OE3, 3 de OE2, 4 de OE4 (saliencia); `calibracion.json`; K2c | **generado y verificado** |

Prueba sin usar; `equipo/` sin cambios; todo en `paralelo/`. **Etapa 8 completa en el trabajo paralelo.**

## Celdas del notebook (sección "Cierre de la Etapa 8", todas nuevas)
1. `import os, sys, json` — bloque 1 (K1). Se puede repetir (CPU, 1–4 min).
2. `import numpy as np` — bloque 2 (K2). Se puede repetir.
3. `import shutil, sqlite3` — bloque 3 (K3). **Ya no sirve como verificación**: la base cambió en el bloque 5 (K3a daría `False`, esperado).
4. `import hashlib` — bloque 4 (K4 y `cierre_etapa8.json`). **No re-ejecutar**: reescribiría el JSON con otra fecha y otra huella.
5. `%pip install -q mlflow==3.18.0` — bloque 5 (MLflow). **No re-ejecutar** (los cerrojos lo detienen).

Para verificar el cierre más adelante: huellas de `cierre_etapa8.json` (`74a84861…`) y de la base (`358b763c…`), no las celdas.

## Errores de Claude registrados
- Bloque 2: columna `inicio` supuesta en el parquet de intervalos (E1).
- En el mensaje del bloque 3 se anunciaron 13 controles K3; son 12 (el código y la salida, correctos).
- Revisión inicial: la inconsistencia 4 (14 frente a 15 celdas) no era tal (E3).

## Implicaciones
- **Etapa 9**: crear `paralelo-etapa9` con `artifact_location` en Drive (no repetir la inconsistencia 6); fijar `mlflow==3.18.0`; el empaquetado parte de `cnn_s0.pt` (`4d133cc7…`), `representacion.json`/`transform` y la medida de confianza por capa; señales de monitoreo ya registradas (curvas corridas, `NPHI`/`PEF` ausentes, densidad dudosa, proporción de espesor en nivel bajo, puntaje autoestimado).
- **Informe**: la Etapa 8 no cambió el flujo (sin suavizado, sin recalibración, argmax); aportó la confianza por capa, el análisis de error y la interpretabilidad con prueba de cordura.
- **Equipo**: nada del cierre cambia sus etapas; hipótesis α = 0.5 + corrección por prior sigue pendiente de prerregistro propio.
- **Rama paralela**: lista aprobada (arriba); push solo con aprobación.
