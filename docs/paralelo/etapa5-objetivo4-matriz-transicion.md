# Etapa 5 — Objetivo específico 4: matriz de transición frente a la escala vertical (CERRADO, 2026-11-19)

Sesión 21, 2026-11-19, con Claude. Sección 5.4 del notebook del custodio (el encabezado ya existía). **Trabajo paralelo, no oficial** (reglas de la sesión 18 en `etapa5-objetivo1-regresion-logistica.md`): nada en `equipo/`, todo en `paralelo/`, sin `evaluate_test` ni en ensayo, sin predicciones sobre los pozos de prueba, MLflow propio con `oficial = false`, rama propia en el repositorio. **Sin modelos nuevos ni predicciones.** Cierra la Etapa 5 paralela.

**Resumen:**

| elemento | resultado |
|---|---|
| matriz (pliegues 1–4, MLE sin seudoconteo) | permanencias Sh 9.6 m, Ss 4.2, SsSh 3.0, Marl 3.6, Ls 2.0, Coal 1.4, Dol 0.8, Tuf 6.7, Chk 11.3, Hal 46.1 (2 pozos), Anh 4.0; Basement censurado; 184 contactos/km |
| cadena encajada (ascendente) | continuo gradacional Ss ↔ SsSh ↔ Sh; rocas delgadas (Dol, Ls, Tuf, Coal) encajadas en lutita; Chk → Ls/Marl (Shetland); Hal ↔ Anh ↔ Dol (Zechstein, 1–2 pozos); asimetrías ≤ 0.12: sin dirección preferente en la matriz agregada |
| supuestos del HMM | **homogeneidad violada** (permanencia 5–8× entre pozos); **duración geométrica violada** (CV 2.0–3.7 en las clases abundantes, > 1.3 tras normalizar por pozo; exceso de capas de 0.3–1.2 m y cola gruesa; Dol y Coal más regulares que una geométrica) → semi-Markov; **orden 1 insuficiente** (la cadena olvida en ~10 m; la etiqueta conserva memoria: +0.27 a 26 m, ~0.19 dentro del pozo tras descontar composición) |
| escala frente a la Etapa 3 | espesor mediano por capa 1.37 m (6.2 m PELT β = 31.6); la densidad de la etiqueta solo se iguala con β = 5.6–10; precisión de PELT frente a la etiqueta 0.72 (recall 0.40) con β = 31.6; ~25–28% de los contactos de PELT caen dentro de una misma roca interpretada |
| **verificación de W** | **W de la etiqueta = 563 filas (85.6 m), IC [431, 741]; fuera de [231, 471] por arriba** → W_ref = 339 no cumple el criterio con contactos de la etiqueta (cobertura media 0.84; 42% de pozos ≥ 0.9). Hallazgo crítico para la Etapa 6; **W_ref no se cambia** |
| figuras | 6 representativos de los pliegues 1–4 con litofacies y contactos |
| predicciones | cumplidas P2, P4, P7; en parte P3, P6; fallan P1 y P5 |
| productos | `paralelo/etapa5/matriz_transicion/` (10 archivos), 6 figuras `etapa5_4_*.png`, MLflow `matriz-transicion` `15fda8fc40e449678e683763c4f23bd1`, `paralelo/etapa5/tabla_comparativa.csv` (`a0c92481`) |
| controles | los 5 cumplidos |
| Etapa 5 (paralela) | **COMPLETA**: los tres productos de la hoja de ruta verificados |

## Estado de partida (revisión de la sesión 21)

- Notebook: 226 celdas; 5.1–5.3 completas, salidas iguales a lo documentado (constante −1.2210 / −1.0718; logística −0.9202 / −0.8201; A −1.1075 / −0.9695; B −0.9301 / −0.8403; huellas `206eeefe`, `e7d1e4ad`, `7c4b794c`, `ea0fd552`, `32ac4668`, `7f6d2e86`, `94bf2cb5`, `3a0ac58b` (objetivo 2) y `99f7ad2a` (tabla por pozo, objetivo 3); MLflow `715946947eec…`, `ca0b99786a40…`, `1744acdd…`, `31a8d66b…`, `8669017e…`). Encabezado 5.4 con una celda vacía. Contadores de la 5.1 mezclados (34–37 en las celdas 1.ª, 2.ª, 3.ª y 5.ª; el resto de sesiones previas; 11 repetido): sin consecuencia. La línea errónea de P2 (9.1%) sigue en la 5.3, corregida en la celda siguiente (documentado).
- **Re-ejecución en sesión nueva**: solo la 1.ª celda de código de la 5.1 (`import os, sys, gc, importlib`) y luego la 5.4 en orden. La 5.ª celda de la 5.1 depende de `pool["thin"]` (3.ª); no hace falta ninguna de las dos. No correr nada de la 5.2 ni celdas de MLflow.
- Hallazgos que condicionan el diseño:
  1. `transiciones.npz` (`ea0fd552`) contiene los conteos de los 5 pliegues, **incluido el pliegue 0**: solo se usa `counts[1:]` (o `T_out[0]`).
  2. Las permanencias registradas en la sesión 19 llevan el seudoconteo +1 (regularizador de decodificación). Para interpretar se usa máxima verosimilitud (filas/salidas·0.152 m): Halite 46.1 m (no 32.8), Chalk 11.3 (10.5), Anhydrite 4.0 (3.3), Tuff 6.7 (6.4); el resto igual; Basement 0 salidas (censurado; su 1.6 m es artefacto).
  3. Los estratos de espesor de la sesión 20 (5.4 / 9.6 / 19.4 / 65.6% de filas) son por fila y con los 96 pozos (incluye el pliegue 0): no se usan como insumo; se recalculan con los pliegues 1–4 y por capa.
  4. La caché `etapa3_cp_cuts.csv` (`well`, `start`, `pen_idx`, `cut`) no contiene etiqueta pero está indexada por posición en `pool_sorted` (118 pozos). El orden se reconstruye con `load_split` de los 6 conjuntos con `labels=False`, conservando solo `WELL` y `DEPTH_MD` (control de integridad sin etiqueta, permitido por el protocolo §3); no se lee el curado.
- Repositorio (clonado el 2026-11-19): `main` = `58c34af`; **sin rama paralela; `requirements.txt` sin `mlflow`** (pendiente de Juan José).
- Material del curso:
  - Estadística: la cadena de Markov aparece solo dentro del HMM (§6.8, Ej. 6.17: probabilidades de transición estacionarias, filtro 6.152–6.153) y la envolvente espectral para series categóricas con codificación indicadora (§7.9). **No trata** distribución estacionaria, tiempos de permanencia, cadena encajada ni comparación de escalas de dependencia; diapositivas y archivos de R tampoco. La envolvente espectral no se usa (supone una serie larga estacionaria; los pozos son tramos cortos con estratificación jerárquica).
  - Aprendizaje Profundo: sin cambios desde `6ebcff2` (2026-10-27). Campo receptivo en S03 (crece con la profundidad) y S05 (CNN 1-D con campo fijo; la ventana T define el contexto). Insumo de Etapas 6–7.
  - Sistemas de Aprendizaje Automático: sin material.
- Rúbricas: Estadística pide interpretación estadística y comparación crítica; el documento final (3.4) pide modelos, **supuestos** e interpretación. Aquí se evalúan los supuestos de la cadena (orden 1, duración geométrica, homogeneidad entre pozos).

## Dependencias que entran aquí y las que no

- Entran: verificación de W con la etiqueta (s12) y advertencia de capas delgadas (s13); comparación de puntos de cambio con contactos de litofacies (s11, Etapa 3 objetivo 2); permanencias, ~184 cambios/km y contraste con PELT (s19); espesores de capa y contactos (s20, recalculados con los pliegues 1–4); figuras con etiqueta de los 6 representativos de los pliegues 1–4; supuestos del HMM (orden 1, geométrica, homogeneidad; la independencia condicional de las emisiones ya quedó en el objetivo 2).
- Quedan: decisión final de W y tratamiento de huecos (Etapa 6, del equipo); ganancia del contexto por espesor y contacto (Etapa 7); suavizado, error por pozo de baja cobertura y fuera de `cp_runs` (Etapa 8).

## Prerregistro (aprobado por Juan José el 2026-11-19, antes de ejecutar código)

### Datos y frontera
- Etiqueta solo de los **pliegues 1–4 (76 pozos)** vía `load_split` (celda 1.ª de la 5.1); las filas del pliegue 0 se descartan antes de cualquier cálculo con etiqueta. Prueba: sin etiqueta; sus curvas solo para reconstruir el orden de filas de la caché.
- No se leen métricas ni predicciones de modelos. Ninguna celda lee el curado, el consolidado ni el sellado.
- Cortafuegos: nada de lo observado cambia la logística ni el HMM, ni mueve W, β ni `G_max`.

### Matriz
- Conteos de pares consecutivos dentro de pozo + sub-tramo (los de `transiciones.npz`, recalculados por pozo y verificados contra `counts[1:]`).
- **Matriz por fila de máxima verosimilitud** P_ij = c_ij / Σ_j c_ij, sin seudoconteo; permanencia media = 0.152 · n_i / salidas_i (∞ si no hay salidas: censurado). Se reporta al lado la versión con seudoconteo del HMM.
- **Cadena encajada** Q_ij = c_ij / Σ_{k≠i} c_ik, leída en **sentido estratigráfico ascendente** (las filas van de arriba abajo; la transición hacia arriba i→j es c_ji).
- Asimetría: (c_ij − c_ji) / (c_ij + c_ji) para pares con ≥ 30 transiciones.
- Soporte: número de pozos que aportan a cada clase y a cada celda; celdas con < 2 pozos marcadas.
- Agregación: conteos sumados entre pozos (máxima verosimilitud de una cadena homogénea; los pozos largos pesan más, declarado). Incertidumbre: bootstrap por pozo, B = 2000, semilla 0, IC 95% por percentiles, de permanencias y de las probabilidades encajadas principales. Homogeneidad: dispersión entre pozos de la permanencia por clase (descriptiva).
- Zechstein (Halite, Anhydrite) y Shetland (Chalk) se leen con su soporte (Halite: 2 pozos, 27 salidas): descriptivo, no generalizable.

### Espesores y duración geométrica
- Capas = rachas de la misma etiqueta dentro de pozo + sub-tramo. **Interiores** (no tocan el borde del sub-tramo) para la distribución; censuradas aparte. Conteo por capa (no por fila).
- Por clase con ≥ 30 capas interiores: media, mediana, CV crudo y CV de espesores divididos por la media de su clase en su pozo (separa la sobredispersión por mezcla de pozos); fracción de capas de 1–2 filas observada frente a la geométrica con la misma media; fracción de capas < 1.2 m.
- Persistencia a distancia h: P(misma clase a h filas) observada (pares dentro de sub-tramo) frente a la de la cadena Σ_i π_i (Pʰ)_ii (π = proporción de filas), h hasta 471 filas.

### Escala de la Etapa 3 (solo pozos de los pliegues 1–4)
- Contactos/km de la etiqueta frente a la curva de jerarquía de PELT (qué β iguala la densidad).
- Espesor mediano por capa de la etiqueta frente a 6.2 m (β = 31.6).
- Coincidencia de contactos con τ = 2 m y línea base de azar (mismo control que con `FORMATION`/`GROUP`): recall (contactos de etiqueta con PELT a ≤ τ) y precisión (contactos de PELT con etiqueta a ≤ τ), dentro de los tramos de `cp_runs`.
- Límite declarado: espesores en MD (aparentes en pozos desviados), igual que en la Etapa 3.

### Verificación de W con la etiqueta (criterio de la sesión 12 sin cambios)
- Contacto = cambio de clase dentro de pozo + sub-tramo; d por muestra; **d_hi** como regla (lado contra el borde del sub-tramo ignorado; ∞ si el sub-tramo no tiene contacto), d_lo reportada; Q₀.₉ ponderado 1/n_w con `weighted_quantile` de la Etapa 3; h = Q₀.₉ en filas; W = 2h + 1.
- Población principal: todas las filas de los 76 pozos. Secundaria: solo filas de los tramos de `cp_runs` de esos pozos (mismas filas que el proxy). Además: cobertura con contactos de etiqueta de W = 231, 339, 471 (media por pozo y fracción de pozos ≥ 0.9) e IC de h por bootstrap de pozos (informativo).
- **Lectura** (actualiza la regla de la sesión 12 con información nueva, aprobada por Juan José): el criterio es una cota inferior (la ventana debe ver al menos un contacto). W_etiqueta < 231 → W_ref cumple con holgura; se documenta como conservador. W_etiqueta > 471 → W_ref no cumple con la etiqueta; se documenta como hallazgo crítico para la Etapa 6. **En ningún caso se cambia W_ref en este objetivo**: los estratos del protocolo (`strata`) usan 339 con modelos ya evaluados y la Etapa 6 es del equipo. Nunca se miran métricas de modelos.

### Figuras (skill de visualización cargada antes)
- 6 representativos de los pliegues 1–4: `34/10-19`, `7/1-1`, `16/4-1`, `31/3-2`, `25/3-1`, `34/4-10 R` (`25/4-5` excluido: pliegue 0). Acercamiento por la regla de la Etapa 3 (±2W alrededor del punto medio del tramo conjunto más largo, o del sub-tramo más largo si no está en `cp_runs`). Curvas núcleo, columna de litofacies, contactos de PELT (β = 31.6) y de la etiqueta, zonas donde W_ref no ve contacto de etiqueta. Sin predicciones de modelos.

### Inferencia
- Todo descriptivo, con IC por bootstrap de pozos en las cantidades clave. Sin χ² de independencia (pares agrupados por pozo). Ningún contraste declarado; la única regla con consecuencia documental es la de W.

### Predicciones (antes de correr; confianza baja a moderada)

| # | predicción |
|---|---|
| P1 | W de la etiqueta (principal) ≈ 180 filas, rango [120, 300], más probable < 231; cobertura media de W_ref = 339 con contactos de etiqueta ≥ 0.93 |
| P2 | espesor mediano por capa interior de la etiqueta < 3 m; los ~184 contactos/km solo se igualan con β ≤ 10 |
| P3 | precisión de PELT (β = 31.6) frente a la etiqueta ≥ 60%, recall ≤ 35%, ambos sobre el azar |
| P4 | Shale, Sandstone, Sandstone/Shale y Limestone sobredispersas (CV crudo > 1.2); Shale con CV > 1 tras normalizar por pozo |
| P5 | capas de 1–2 filas: menos de la mitad de lo que predice la geométrica, en las clases con ≥ 30 capas |
| P6 | en la cadena encajada, Shale es el destino más frecuente de toda clase salvo Halite y Anhydrite, que son destino mutuo |
| P7 | la cadena subestima P(misma clase) a distancias del orden de W |

### Controles de aceptación
1. Huella de `transiciones.npz`; conteos por pozo de los pliegues 1–4 = `counts[1:].sum()` exactamente; ninguna fila con etiqueta del pliegue 0 en los cálculos.
2. La matriz con seudoconteo recalculada reproduce las p_ii documentadas (Shale 0.98410).
3. Caché alineada: cada `start` cae al inicio de un tramo conjunto de las 5 núcleo del pozo indicado; contactos con β = 31.6 de los representativos = 121, 51, 121, 19, 112.
4. Distancias y W de la etiqueta con las mismas funciones de la Etapa 3, verificadas en un ejemplo de 5 datos.
5. `scan_notebook` limpio después de `# 5.`; `registro_ensayo.json` con 5 entradas, sin `registro_prueba.json`; `equipo/` sin cambios; huellas de origen intactas.

### MLflow y productos
- Una corrida `matriz-transicion` en `paralelo-etapa5` (`objetivo = 4`, `oficial = false`, `tipo = analisis`), sin métricas `cv_`/`val_`; etiquetas con huellas de `transiciones.npz`, caché, partición y archivo de trabajo. Artefactos: tablas en `paralelo/etapa5/matriz_transicion/`, JSON de la verificación de W, figuras `etapa5_4_*.png`.

### Cierre de la Etapa 5 (paralela)
1. Resultados por pozo y por clase: huellas `206eeefe`, `32ac4668`, `94bf2cb5`, `99f7ad2a`; las corridas de MLflow con `evaluate_cv.json` (`por_pozo`, `por_clase`), leídas sin escribir.
2. Matriz interpretada: este documento y sus tablas.
3. Tabla comparativa inicial persistida como `paralelo/etapa5/tabla_comparativa.csv`, generada desde MLflow sin recalcular, con columnas fijas para recibir modelos profundos (marcada paralela).
4. Prueba sin usar, `equipo/` sin cambios, bitácora actualizada.

## Plan de bloques
1. Arranque y matriz (por fila MLE frente a seudoconteo, encajada ascendente, asimetrías, soporte, bootstrap).
2. Espesores, duración geométrica y persistencia a distancia h.
3. Verificación de W con la etiqueta.
4. PELT frente a la etiqueta (caché alineada).
5. Figuras de los 6 representativos.
6. Productos, MLflow, tabla comparativa y cierre de la Etapa 5.

## Resultados por bloque

Todos los bloques con teoría previa (intuición, ejemplo de 5 datos, esquema).

### Bloque 1 — matriz de transición (pliegues 1–4)

- **Controles 1 y 2 cumplidos**: 76 pozos, 952,180 filas, 951,989 pares (= filas − tramos); conteos por pozo = `counts[1:]` del npz; matriz con seudoconteo = `T_out[0]` (Shale 0.98410).
- Permanencia de máxima verosimilitud (m de MD), IC 95% bootstrap por pozos, mediana por pozo (P10–P90, pozos con ≥ 5 salidas), con seudoconteo:

| clase | pares | salidas | pozos | perm. | IC 95% | por pozo P50 (P10–P90) | seudoconteo |
|---|---|---|---|---|---|---|---|
| Ss | 141,880 | 5,147 | 76 | 4.19 | [3.64, 4.78] | 4.1 (2.0–8.5) | 4.18 |
| SsSh | 134,512 | 6,865 | 76 | 2.98 | [2.45, 3.61] | 2.1 (1.1–8.9) | 2.97 |
| Sh | 569,372 | 9,042 | 76 | 9.57 | [8.37, 10.98] | 10.7 (4.1–22.9) | 9.56 |
| Marl | 24,660 | 1,035 | 58 | 3.62 | [3.03, 4.32] | 2.5 (1.2–8.7) | 3.59 |
| Dol | 1,802 | 328 | 32 | 0.84 | [0.72, 0.96] | 0.8 (0.6–1.2) | 0.81 |
| Ls | 44,427 | 3,389 | 74 | 1.99 | [1.55, 2.46] | 1.1 (0.7–4.2) | 1.99 |
| Chk | 10,710 | 144 | 11 | 11.30 | [5.68, 23.30] | 6.2 (3.1–18.6) | 10.51 |
| Hal | 8,186 | 27 | 2 | 46.08 | [21.9, sin cota] | — | 32.79 |
| Anh | 1,314 | 50 | 8 | 3.99 | [1.75, 9.36] | — | 3.30 |
| Tuf | 11,851 | 270 | 44 | 6.67 | [5.27, 8.38] | 4.9 (1.1–10.4) | 6.42 |
| Coal | 3,173 | 355 | 41 | 1.36 | [1.20, 1.50] | 1.3 (0.8–1.8) | 1.32 |
| Bas | 102 | 0 | 1 | ∞ (censurado) | — | — | 1.58 |

- 184.2 contactos/km en 144.7 km. El IC superior de Halite queda sin cota (remuestreos sin salidas de Halite: permanencia ∞; el aviso de NumPy viene de ahí).
- **Homogeneidad violada**: la permanencia de una misma clase varía 5–8 veces entre pozos (P10–P90); el valor agregado supera a la mediana por pozo en SsSh, Ls, Marl, Tuf y Chk (pozos largos con capas gruesas dominan la suma).
- **Cadena encajada ascendente** (fila = roca de abajo, columna = roca de arriba; %): Ss → SsSh 50.8 [42.6, 59.2], Sh 40.3, Ls 6.0; SsSh → Sh 54.3, Ss 37.7, Ls 6.1; Sh → SsSh 41.1, Ss 23.0, Ls 22.8, Marl 5.5, Dol 3.2; Marl → Sh 49.1, Ls 41.7, Chk 3.4; Dol → Sh 84.8, SsSh 4.9, Anh 4.6; Ls → Sh 60.0, Marl 13.0, SsSh 12.2, Ss 9.7; Chk → Ls 70.6 [25.4, 95.4], Marl 23.8 (5–6 pozos); Hal → Anh 58.6, Sh 41.4 (1–2 pozos); Anh → Hal 35.3, Sh 31.4, Dol 25.5; Tuf → Sh 69.0, Ls 20.5; Coal → Sh 52.4, Ss 31.4, SsSh 15.9; Bas → Sh (1 transición).
- **Asimetrías** (pares con ≥ 30 transiciones): todas |asim| ≤ 0.12 (máx. Ss/Marl 0.118 con 34 transiciones; Ss/Ls 0.036 con 639). Sin dirección preferente en la matriz agregada.
- **Lectura**: (i) continuo siliciclástico gradacional Ss ↔ SsSh ↔ Sh con contactos directos Ss ↔ Sh frecuentes; (ii) sin ciclicidad detectable a primer orden al agregar pozos (sucesiones grano-decrecientes y grano-crecientes se cancelan; no prueba ausencia de ciclos dentro de pozos o ambientes); (iii) rocas delgadas encajadas en lutita: dolomía, caliza, toba, carbón (consistente con niveles diagenéticos/concrecionales, cenizas en lodolitas y carbón de llanura deltaica — interpretación no verificada con `GROUP`); (iv) Shetland: Chalk pasa a caliza y marga, casi nunca a lutita o arena; (v) Zechstein: Halite ↔ Anhydrite mutuos y Anhydrite → Dolomite (secuencia evaporítica carbonato–anhidrita–halita), 1–2 pozos, ilustrativo.
- **P6 falla en parte**: Shale es el destino más frecuente salvo en Sandstone (→ SsSh) y Chalk (→ Ls), ambos con sentido geológico; Halite y Anhydrite sí son destino mutuo.

### Bloque 2 — espesores, duración geométrica y persistencia

- Control: contactos = salidas (26,652); 26,843 capas, 26,471 interiores.
- Todas las clases, capas interiores: mediana **1.37 m**, media 5.17 m, P90 10.6 m (**P2, primera parte, cumplida**). Filas según el espesor de su capa (< 1.2 / 1.2–3 / 3–10 / > 10 m): 5.3 / 9.6 / 19.4 / 65.8% (prácticamente igual a lo calculado con los 96 pozos en la sesión 20).
- Por clase (capas interiores; espesores en m; fracción de capas de ≤ 2 filas y de < 8 filas, observada / geométrica con la misma media):

| clase | capas | media | mediana | CV | CV normalizado por pozo | ≤ 2 filas obs / geo | < 1.2 m obs / geo |
|---|---|---|---|---|---|---|---|
| Ss | 5,117 | 4.12 | 1.52 | 2.05 | 1.66 | 0.058 / 0.072 | 0.382 / 0.232 |
| SsSh | 6,826 | 2.77 | 1.22 | 2.20 | 1.36 | 0.077 / 0.107 | 0.468 / 0.327 |
| Sh | 8,959 | 9.13 | 2.43 | 2.56 | 2.23 | 0.028 / 0.033 | 0.269 / 0.111 |
| Marl | 1,030 | 3.63 | 1.22 | 2.52 | 1.90 | 0.050 / 0.082 | 0.441 / 0.259 |
| Dol | 326 | 0.84 | 0.76 | 0.75 | 0.56 | 0.071 / 0.331 | 0.834 / 0.755 |
| Ls | 3,376 | 1.99 | 0.91 | 3.66 | 1.52 | 0.060 / 0.147 | 0.718 / 0.427 |
| Chk | 142 | 11.38 | 2.66 | 3.22 | 1.89 | 0.007 / 0.027 | 0.099 / 0.090 |
| Anh | 50 | 3.69 | 1.22 | 1.83 | 0.89 | 0.080 / 0.081 | 0.480 / 0.255 |
| Tuf | 268 | 6.28 | 2.96 | 1.36 | 0.90 | 0.037 / 0.048 | 0.254 / 0.158 |
| Coal | 350 | 1.35 | 1.22 | 0.65 | 0.52 | 0.026 / 0.212 | 0.483 / 0.566 |

  Halite (27 capas) y Basement (0) no se evalúan (< 30 capas).
- **P4 cumplida**: Ss, SsSh, Sh y Ls con CV crudo 2.0–3.7; Shale 2.23 tras normalizar por pozo. La sobredispersión no es solo mezcla de pozos: dentro del pozo sigue > 1.3 en las clases abundantes.
- **P5 falla en la mayoría**: el déficit de capas de 1–2 filas (< mitad de la geométrica) solo aparece en Dol, Ls, Chk y Coal; en Ss, SsSh, Sh, Marl, Anh y Tuf la fracción de 1–2 filas es cercana a la geométrica.
- **Forma de la distribución**: en las clases abundantes hay **exceso** de capas de 0.3–1.2 m frente a la geométrica (Sh 0.27 frente a 0.11; Ss 0.38 frente a 0.23) y una cola de capas muy gruesas (Sh media 9.1 m con mediana 2.4 m): forma tipo lognormal, no geométrica; la tasa de cierre de la capa no es constante. Las clases delgadas (Dol, Coal) son más regulares que una geométrica (CV 0.5–0.75), con moda cerca de 0.8–1.2 m (piso de interpretación y de resolución). Tuff y Anhydrite son las únicas cercanas a geométricas tras normalizar por pozo.
- **Consecuencia**: la duración geométrica del HMM no se sostiene; el modelo correcto es semi-Markov (cadena encajada + distribución de espesores por clase), como recomiendan Krumbein & Dacey (1969) para espesores no geométricos. Con la geométrica, la cadena subestima las capas finas de las clases abundantes (Sh < 1.2 m: 11% frente a 27% observado), lo que da una explicación adicional de por qué la variante B absorbía capas delgadas (objetivos 2 y 3). No reabre el objetivo 2.
- **Persistencia** P(misma clase a h), observada (pares agregados / promedio por pozo) frente a la cadena:

| h (filas) | m | observada | por pozo | cadena | obs − cadena |
|---|---|---|---|---|---|
| 1 | 0.2 | 0.972 | 0.971 | 0.972 | 0.000 |
| 4 | 0.6 | 0.897 | 0.895 | 0.897 | −0.001 |
| 8 | 1.2 | 0.845 | 0.842 | 0.816 | 0.029 |
| 16 | 2.4 | 0.809 | 0.805 | 0.697 | 0.112 |
| 33 | 5.0 | 0.774 | 0.766 | 0.558 | 0.216 |
| 66 | 10.0 | 0.740 | 0.728 | 0.460 | 0.280 |
| 115 | 17.5 | 0.708 | 0.693 | 0.423 | 0.285 |
| 169 | 25.7 | 0.686 | 0.670 | 0.414 | 0.272 |
| 235 | 35.7 | 0.665 | 0.645 | 0.410 | 0.255 |

  Límite de la cadena Σπ² = 0.403. **P7 cumplida**: la cadena reproduce la persistencia hasta ~0.6 m, pero "olvida" en ~10 m, mientras la etiqueta sigue en 0.67 a 36 m y decae lentamente (memoria larga, coherente con las curvas: d ≈ 0.6–0.8, sin largo de decorrelación en la Etapa 3).
- **Control de composición** (descriptivo, no prerregistrado; Bloque 3, celda 5): piso propio de cada pozo Σπ_w² = 0.46 en promedio (piso agregado 0.403). A 36 m la persistencia por pozo es 0.645: de la diferencia de 0.27 con la cadena, ~0.06 es composición por pozo y **~0.19 es memoria dentro del pozo**.

### Bloque 3 — verificación de W con la etiqueta

- **Control 4 cumplido**: `contact_distances` y `weighted_quantile` (código de la Etapa 3) reproducen el ejemplo de 5 datos (d_hi = 2, 1, 1, 2, 3; h = 3, W = 7); el h por curvas de cobertura por pozo F_w(h) coincide exactamente con `weighted_quantile` en ambas poblaciones.

| población | pozos | filas | sin contacto en el sub-tramo | h (d_hi) | **W (d_hi)** | W (m) | IC 95% bootstrap por pozos | W (d_lo) |
|---|---|---|---|---|---|---|---|---|
| todas las filas (principal) | 76 | 952,180 | 0.04% | 281 | **563** | 85.6 | [431, 741] | 497 |
| tramos `cp_runs` (secundaria) | 64 | 493,593 | 0.00% | 205 | 411 | 62.5 | [323, 519] | 363 |

- Cobertura con contactos de la etiqueta (media entre pozos / fracción de pozos ≥ 0.9 / mínimo):

| población | W = 231 | W = 339 | W = 471 |
|---|---|---|---|
| todas las filas | 0.780 / 0.224 / 0.283 | 0.838 / 0.421 / 0.318 | 0.881 / 0.592 / 0.353 |
| tramos `cp_runs` | 0.822 / 0.312 / 0.299 | 0.877 / 0.469 / 0.359 | 0.916 / 0.719 / 0.431 |

- **Regla prerregistrada**: W de la etiqueta = 563 > 471 → **W_ref = 339 no cumple el criterio con los contactos de la etiqueta** (cobertura media 0.84; solo 42% de los pozos ≥ 0.9). **Hallazgo crítico para la Etapa 6**, documentado; **W_ref no se cambia en este objetivo**. Matiz: el IC por pozos [431, 741] cruza 471; el resultado queda fuera por la estimación puntual (que es lo que la regla prerregistrada usa), no con holgura.
- **P1 falla** (y la advertencia de la sesión 13, "se espera W menor", también): la etiqueta tiene más contactos en promedio (184/km) pero **agrupados** — densos en paquetes heterolíticos, ausentes en unidades homogéneas muy gruesas —; el Q₀.₉ por muestra lo deciden las muestras dentro de esas unidades (paradoja de la inspección: 66% de las filas en capas > 10 m).
- **Descomposición de la diferencia con el proxy**: (i) definición de contacto, en las mismas filas: 339 (PELT) frente a 411 (etiqueta) — PELT pone contactos dentro de intervalos que el intérprete dejó como una sola roca (Bloque 4: ~28% de sus contactos sin contacto de etiqueta a ≤ 2 m); (ii) población: 411 frente a 563 — las filas fuera de `cp_runs` (tramos cortos o con curvas núcleo incompletas) son, con la etiqueta, unidades todavía más gruesas.
- **Lectura para el modelado (hipótesis para el equipo, no decisiones)**: el error de los modelos se concentra cerca de los contactos (objetivo 3: filas a ≤ 8 filas de un contacto = 28% de filas y 44% de la pérdida; capas > 10 m con error 0.24); una ventana sin contacto dentro de una unidad gruesa ve contexto homogéneo, así que la falta de cobertura de 339 con q = 0.9 pesa menos de lo que sugiere la cifra, pero confirma que el criterio está gobernado por la cola de unidades gruesas ("la cola manda", Etapa 3). La respuesta con criterio para la Etapa 6 no es agrandar W (más filas de borde y sin ventana; los estratos del protocolo usan 339), sino arquitecturas cuyo contexto no dependa de una ventana fija (bidireccionales sobre el sub-tramo completo, seq-to-seq, o campo receptivo ≥ 563 filas con dilatación). Las sensibilidades 231 y 471 de la Etapa 3 se evalúan solo en validación, sin reselección.

### Bloque 4 — PELT frente a la etiqueta

- **Control 3 cumplido**: caché `etapa3_cp_cuts.csv` (huella `dee8781d…`, 109,781 cortes, 103 pozos); orden de los 118 pozos reconstruido sin etiqueta (1,429,694 filas; cada `start` cae en el pozo indicado); los 98 tramos de la caché en los pliegues 1–4 = los 98 tramos `cp_runs` recalculados (igualdad de conjuntos); profundidades de los cortes alineadas; contactos con β = 31.6 de los 5 representativos en `cp_runs` = 121, 51, 121, 19, 112.
- Etiqueta en esos tramos (75.0 km): 194.3 contactos/km; espesor mediano interior 1.52 m.
- Coincidencia con τ = 13 filas (1.98 m), agregada sobre contactos:

| β | PELT/km | espesor mediano PELT (m) | recall | azar | precisión | azar | exceso recall | exceso precisión |
|---|---|---|---|---|---|---|---|---|
| 3.2 | 283.7 | 1.98 | 0.848 | 0.710 | 0.563 | 0.420 | 0.138 | 0.143 |
| 5.6 | 210.0 | 2.43 | 0.753 | 0.590 | 0.611 | 0.428 | 0.163 | 0.183 |
| 10.0 | 151.7 | 3.19 | 0.644 | 0.476 | 0.654 | 0.436 | 0.167 | 0.218 |
| 17.8 | 105.6 | 4.26 | 0.523 | 0.367 | 0.693 | 0.442 | 0.156 | 0.251 |
| **31.6** | **72.6** | **6.16** | **0.404** | 0.277 | **0.717** | 0.447 | 0.127 | 0.270 |
| 56.2 | 48.6 | 9.27 | 0.297 | 0.199 | 0.733 | 0.448 | 0.098 | 0.285 |
| 100.0 | 31.0 | 15.66 | 0.201 | 0.134 | 0.738 | 0.449 | 0.066 | 0.289 |
| 177.8 | 20.5 | 24.78 | 0.133 | 0.089 | 0.744 | 0.440 | 0.043 | 0.303 |
| 316.2 | 13.4 | 38.15 | 0.087 | 0.059 | 0.746 | 0.436 | 0.027 | 0.310 |
| 562.3 | 8.0 | 62.78 | 0.051 | 0.034 | 0.730 | 0.415 | 0.017 | 0.315 |
| 1000.0 | 5.0 | 96.98 | 0.032 | 0.022 | 0.727 | 0.413 | 0.011 | 0.313 |
| 1778.3 | 3.2 | 113.54 | 0.019 | 0.013 | 0.692 | 0.404 | 0.005 | 0.288 |
| 3162.3 | 2.0 | 145.39 | 0.013 | 0.008 | 0.736 | 0.389 | 0.005 | 0.347 |

- **P2, segunda parte, cumplida**: la densidad de la etiqueta (194/km) solo se iguala entre β = 5.6 y 10 (210 y 152/km), por debajo del rango confiable de la Etapa 3 (β ≈ 32–562, ≤ 73/km). Espesor mediano de la etiqueta (1.52 m en estos tramos) frente a 6.2 m de PELT con β = 31.6.
- **P3 cumplida en parte**: con β = 31.6, precisión 0.717 (≥ 0.60, cumple) y ambos sobre el azar (cumple), pero recall 0.404 (> 0.35, falla por poco).
- **Lectura**: (i) la precisión sube con β hasta ~0.73–0.75 y se estabiliza: los contactos más fuertes de las curvas son contactos de litofacies en ~3 de cada 4 casos; el ~25–28% restante son cambios de las curvas dentro de una misma roca interpretada (compactación, variaciones internas de la lutita, fluidos) o contactos desplazados más de 2 m; eso explica que el proxy diera un W menor que la etiqueta en las mismas filas; (ii) incluso con β = 3.2 (más contactos que la etiqueta) el 15% de los contactos de la etiqueta no tiene contacto de PELT a ≤ 2 m: contactos sin escalón en las 5 curvas núcleo (capas < 1.2 m, el segmento mínimo de PELT; límites del continuo Ss–SsSh–Sh; interpretación con información no contenida en esas curvas); (iii) el exceso de recall es máximo en β ≈ 5.6–10 (≈ 0.17) y el de precisión crece con β: no hay un orden de la jerarquía que reproduzca la etiqueta; la etiqueta mezcla una escala fina (intercalaciones) con unidades gruesas. Las razones observado/azar (recall 1.46×, precisión 1.6× con β = 31.6) son menores que las de `FORMATION`/`GROUP` (3–11×) porque la línea base de azar es alta: los contactos de la etiqueta son densos (sus bandas de ±2 m cubren ~45% de los tramos).

### Bloque 5 — figuras de los 6 representativos (pliegues 1–4)

- Skill de visualización cargada antes. Paleta por grupo validada con el script de la skill (todos los pares: CVD mínimo ΔE 9.2, visión normal 19.6): arenisca azul `#2a78d6`, arena arcillosa naranja `#eb6834`, carbonatos y marga aqua `#1baf7a`, lutita gris neutro `#c3c2b7` (fondo deliberado), otras gris oscuro `#3d3c39`; trama blanca para la clase dentro del grupo (caliza `///`, marga `...`, dolomía `xx`; toba `///`, anhidrita `...`, halita `xx`). Aqua y gris claro bajo 3:1 de contraste: leyenda con nombres y rótulo directo en capas ≥ 10 m. Primera versión corregida tras revisión visual (clases del mismo grupo indistinguibles en 7/1-1, nota al pie encimada con la leyenda, eje logarítmico con un solo número, cuadrícula sobre la columna de litofacies).
- Archivos: `paralelo/etapa5/figuras/etapa5_4_pozo_<pozo>.png` (6).

| pozo | pliegue | intervalo (m) | contactos etiqueta | contactos PELT β = 31.6 | sin contacto en W (% filas) |
|---|---|---|---|---|---|
| `34/10-19` | 3 | 1747–1953 | 57 | 11 | 0.0 |
| `7/1-1` | 2 | 2367–2573 | 56 | 18 | 6.7 |
| `16/4-1` | 4 | 1561–1768 | 42 | 6 | 0.0 |
| `31/3-2` | 1 | 706–912 | 4 | 2 | 47.9 |
| `25/3-1` | 3 | 3348–3554 | 62 | 15 | 5.0 |
| `34/4-10 R` | 4 | 3998–4204 | 57 | 0 (fuera de `cp_runs`) | 0.0 |

- **Lectura**: (i) `34/10-19` y `25/3-1`: paquetes heterolíticos (Ss/SsSh) dentro de lutita, con contactos de la etiqueta agrupados; PELT marca los límites de los paquetes, no las intercalaciones; (ii) `7/1-1` (Grupo Shetland): chalk con intercalaciones finas de caliza que se hacen más frecuentes hacia abajo; PELT pone contactos entre ~2375 y 2410 m dentro de chalk sin contacto de etiqueta (cambios de porosidad y densidad dentro de una misma roca: ejemplo del ~27% de contactos de PELT sin pareja); (iii) `16/4-1`: lutita con niveles delgados de caliza (< 1.2 m), cada uno con dos contactos de etiqueta; PELT ve 6 de 42 (bajo su segmento mínimo y la resolución de las curvas); (iv) `31/3-2`: lutita blanda gruesa y uniforme, 4 contactos en 206 m y 48% de las filas sin contacto dentro de W: la falta de cobertura estructural de la Etapa 3, confirmada con la etiqueta; es el tipo de intervalo que lleva el W de la etiqueta a 563; (v) `34/4-10 R`: fuera de `cp_runs`, sucesión normal lutita/arena arcillosa con 57 contactos.
- Lectura de conjunto: la etiqueta tiene dos escalas — paquetes con intercalaciones densas (W sobra) y unidades homogéneas gruesas (W = 339 no alcanza) —, coherente con los Bloques 2–4. Las figuras no muestran predicciones de modelos.

### Bloque 6 — productos, MLflow, tabla comparativa y cierre

- Tablas en `paralelo/etapa5/matriz_transicion/` (huellas): `asimetrias.csv` `5745cfc9`, `conteos_pliegues1-4.csv` `bbe2ddbf`, `encajada_ascendente.csv` `6fbd89e2`, `espesores_por_clase.csv` `d0b6490e`, `figuras_representativos.csv` `63826a1b`, `matriz_por_fila_mle.csv` `03526291`, `pelt_vs_etiqueta.csv` `12588d7d`, `permanencias.csv` `697fcbd0`, `persistencia.csv` `9451775c`, `verificacion_W.json` `f4c9f36a`.
- MLflow: corrida `matriz-transicion` `15fda8fc40e449678e683763c4f23bd1` en `paralelo-etapa5` (`objetivo = 4`, `oficial = false`, `tipo = analisis`; etiquetas con huellas de partición, trabajo, matriz de penalización, notebook, `transiciones.npz` y caché de PELT, más los `run_id` de origen; métricas `analisis_` sin `cv_`/`val_`; artefactos: las 10 tablas y las 6 figuras). Base copiada a `paralelo/mlflow/`. La celda no debe re-ejecutarse.
- **Tabla comparativa** `paralelo/etapa5/tabla_comparativa.csv` (`a0c92481`), generada desde MLflow sin recalcular (métricas `cv_`/`val_` y IC de `evaluate_cv.json` / `evaluate_pliegue0.json` de las 4 corridas de modelo), en formato largo (una fila por modelo × conjunto) con columnas fijas: `familia`, `modelo`, `tipo`, `oficial`, `prerregistro`, `run_id`, `conjunto`, `score_pozo`, `ic_lo`, `ic_hi`, `score_filas`, `f1_macro`, `exactitud_balanceada`, `exactitud`, `pozos`. Los modelos profundos (Etapa 7) se agregan como filas con `familia = profundo`. Cifras idénticas a las documentadas en los objetivos 1–2 (validación cruzada: logística −0.9202 [−1.0223, −0.8294], B −0.9301, A −1.1075, constante −1.2210; pliegue 0: −0.8201, −0.8403, −0.9695, −1.0718). El riesgo de IC ausentes para el HMM no se materializó: las 4 corridas tienen `evaluate_cv.json` y `evaluate_pliegue0.json`.
- **Control 5 cumplido**: `scan_notebook` después de `# 5.` → `[]`; `registro_ensayo.json` con 5 entradas, sin `registro_prueba.json`; `equipo/` sin cambios (7 archivos); huellas de origen intactas (`206eeefe`, `e7d1e4ad`, `7c4b794c`, `ea0fd552`, `32ac4668`, `7f6d2e86`, `94bf2cb5`, `3a0ac58b`, `99f7ad2a`).

### Revisión de las predicciones

| # | resultado | estado |
|---|---|---|
| P1 | W de la etiqueta 563 (no ≈ 180); cobertura de 339 = 0.84 (no ≥ 0.93) | **falla** (dirección opuesta) |
| P2 | mediana por capa 1.37 m; densidad igualada con β = 5.6–10 | cumple |
| P3 | precisión 0.717, sobre el azar; recall 0.404 (> 0.35) | cumple en parte |
| P4 | CV crudo 2.0–3.7; Shale 2.23 normalizado por pozo | cumple |
| P5 | déficit de capas de 1–2 filas solo en Dol, Ls, Chk, Coal | **falla** en la mayoría |
| P6 | Shale primer destino salvo Ss (→ SsSh) y Chk (→ Ls); Hal ↔ Anh mutuos | cumple en parte |
| P7 | cadena subestima la persistencia en +0.27 a 26 m | cumple |

La predicción central (P1) y la advertencia de la sesión 13 suponían que más contactos implican una ventana menor; no consideraban que los contactos de la etiqueta están agrupados y que el Q₀.₉ por muestra lo gobiernan las unidades homogéneas gruesas.

## Cierre de la Etapa 5 (paralela)

| producto de la hoja de ruta | evidencia | estado |
|---|---|---|
| Resultados de referencia documentados, por pozo y por clase | `etapa5-objetivo1-regresion-logistica.md`, `etapa5-objetivo2-markov-oculto.md`, `etapa5-objetivo3-analisis-error.md`; `evaluate_cv.json` y `evaluate_pliegue0.json` en las 4 corridas (96 pozos y 12 clases en `por_pozo` / `por_clase`); `analisis_error_pozos.parquet` (`99f7ad2a`); predicciones fuera de pliegue con huella | generado y documentado |
| Matriz de transición estimada e interpretada geológicamente | este documento; `paralelo/etapa5/matriz_transicion/`; corrida `matriz-transicion`; 6 figuras | generado y documentado |
| Tabla comparativa inicial, lista para recibir los modelos profundos | `paralelo/etapa5/tabla_comparativa.csv` (`a0c92481`), esquema fijo en formato largo | generado y documentado |

Prueba sin usar; `equipo/` sin cambios; todo en `paralelo/`. Trabajo paralelo: lo oficial es lo del equipo.

## Implicaciones para etapas posteriores

- **Etapa 6 (equipo; hallazgo crítico, no decisión)**: con contactos de la etiqueta, W = 339 no cubre el 90% de las muestras (cobertura 0.84; W de la etiqueta 563, IC [431, 741]). La causa son unidades homogéneas gruesas (p. ej. `31/3-2`), donde el error de los modelos es bajo; el error se concentra cerca de los contactos, donde W = 339 sobra. Recomendación: no agrandar W (más filas de borde y sin ventana; los estratos del protocolo usan 339), sino preferir arquitecturas cuyo contexto no dependa de una ventana fija (bidireccional sobre el sub-tramo completo, seq-to-seq) o un campo receptivo ≥ 563 filas con dilatación; las sensibilidades 231 y 471 se evalúan solo en validación, sin reselección.
- **Etapa 7**: la etiqueta tiene memoria larga dentro del pozo (persistencia 0.67 a 36 m frente a 0.41 de una cadena de orden 1): hay información de contexto más allá de unos metros; un modelo con contexto debe superar a la logística en el continuo Ss–SsSh–Sh y en capas delgadas sin repetir el defecto de B. Las capas de caliza, dolomía y carbón (< 1.2 m en el pozo típico) están en el límite de resolución de las curvas.
- **Etapa 8**: cualquier suavizado estructurado debe usar duraciones no geométricas (semi-Markov) si pretende respetar las capas finas; la homogeneidad entre pozos no se sostiene (permanencias 5–8× entre pozos).
- **Informe (3.4, supuestos)**: orden 1, homogeneidad y duración geométrica evaluados y violados, con cifras; independencia condicional de las emisiones (objetivo 2).
- **Repositorio**: agregar `mlflow` a `requirements.txt`; subir el trabajo paralelo (objetivos 1–4) en rama propia.

## Celdas del notebook (sección 5.4, todas nuevas)

1. Bloque 1, celda 1: arranque, huella de `transiciones.npz`, conteos por pozo (controles 1 y 2).
2. Bloque 1, celda 2: matriz MLE, permanencias con IC, encajada ascendente, asimetrías, homogeneidad.
3. Bloque 2, celda 3: capas, ajuste geométrico.
4. Bloque 2, celda 4: persistencia a distancia h.
5. Bloque 3, celda 5: control de composición (no prerregistrado).
6. Bloque 3, celda 6: W de la etiqueta (control 4), cobertura, bootstrap.
7. Bloque 4, celda 7: alineación de la caché de PELT (control 3).
8. Bloque 4, celda 8: densidad, espesor y coincidencia de contactos.
9. Bloque 5, celda 9: figuras (versión corregida).
10. Bloque 6, celda 10: productos y MLflow (no re-ejecutar).
11. Bloque 6, celda 11: tabla comparativa y cierre (control 5).

**Re-ejecución en una sesión nueva**: la 1.ª celda de código de la 5.1 y luego la 5.4 en orden sin la celda 10 (`%pip install -q mlflow` antes de la 11 si la sesión se reinició). Tiempo dominado por los bootstraps (bloques 1 y 3) y la carga de los 118 pozos sin etiqueta (bloque 4).

## Bibliografía
- Shumway & Stoffer, *Time Series Analysis and Its Applications*, 3.ª ed., §6.8 (Ej. 6.17), §7.9.
- Krumbein, W. C. & Dacey, M. F. (1969). *Mathematical Geology* 1(1), 79–96. DOI 10.1007/BF02047072 (verificado).
- Carle, S. F. & Fogg, G. E. (1996). Transition probability-based indicator geostatistics. *Math. Geol.* 28(4), 453–476. DOI 10.1007/BF02083656 (verificado; cuartil no verificado).
- Carle, S. F. & Fogg, G. E. (1997). Modeling spatial variability with one and multidimensional continuous-lag Markov chains. *Math. Geol.* 29(7), 891–918. DOI 10.1023/A:1022303706942 (verificado; cuartil no verificado).
- Drummond, C. N. & Wilkinson, B. H. (1996). Stratal thickness frequencies and the prevalence of orderedness in stratigraphic sequences. *J. Geol.* 104(1), 1–18. DOI 10.1086/629798 (verificado; cuartil no verificado).
- Talling, P. J. (2001). On the frequency distribution of turbidite thickness. *Sedimentology* 48(6), 1297–1329. DOI 10.1046/j.1365-3091.2001.00423.x (verificado; cuartil no verificado).
- Straub, K. M. et al. (2012). Prevalence of exponential bed thickness distributions in the stratigraphic record. *JGR Earth Surface* 117, F02003. DOI 10.1029/2011JF002034 (verificado; cuartil no verificado).
- Powers, D. W. & Easterling, R. G. (1982). *J. Sed. Petrol.* 52(3), 913–923. **DOI no verificado.**
- Carlson, J. & Grotzinger, J. P. (2001). *Sedimentology* 48(6), 1331–1351. **DOI no verificado.**
- No se encontró literatura Q2+ verificable que relacione la escala de capas con el tamaño de ventana de modelos secuenciales sobre registros de pozo.
