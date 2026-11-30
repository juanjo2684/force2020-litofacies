# Cifras finales — fuente única (Etapa 10)

Generado por `cifras_finales.py` a partir de archivos registrados. No se edita a mano. Toda cifra del informe, del README y de las diapositivas cita su `id`; un número que no esté aquí no se usa.

- **Puntaje**: puntaje de penalización de FORCE 2020 promediado por pozo. Cada error cuesta según qué tan distintas son las dos rocas (confundir arena con arena arcillosa cuesta menos que arena con sal). 0 es perfecto; más alto (menos negativo) es mejor.
- **Diferencia**: A − B por pozo, con IC 95% por bootstrap de pozos. *Real* si el IC excluye 0; *robusto* si también lo excluye el IC corregido por comparaciones múltiples (Bonferroni).
- **Conjuntos**: validación cruzada = 96 pozos del pool; pliegue 0 = 20 pozos usados en el diseño; prueba = 22 pozos no vistos, evaluados una sola vez (2026-11-30 09:05).
- **Huella**: primeros 8 caracteres del SHA-256 del archivo. Los archivos marcados "Drive" no están en el repositorio: los de la prueba (`registro_prueba.json` `28a2c732…`, `resultados_prueba.json` `8f23e604…`) y los dos productos de la Etapa 1 (inventario de pozos y matriz de faltantes). Las cifras de las Etapas 1 a 3 que no tienen archivo propio se leen de las salidas del notebook versionado, con el número de celda.
- **Grupo aws**: sus cifras vienen del registro de ejecución versionado (`docs/paralelo/etapa9-aws.md`), no de un archivo de salida; las salidas están en S3.

## Mensaje central, verificado contra los archivos

1. En pozos no vistos, `cnn_s0` supera con claridad al constante (T07).
2. No supera a la regresión logística (T06) ni a la misma CNN sin contexto vertical (T08).
3. La ventaja medida en el pliegue 0 (P07, P10) se redujo en la prueba: `cnn_s0` cayó de −0.637 a −0.807 (T11); la logística apenas cambió (T12).

## Excluidas por no tener archivo de origen

- Número de parámetros de las redes (solo en los documentos de la Etapa 7).
- Demostración de la partición aleatoria por filas, "copia del vecino" −0.083 frente a −1.221 (solo en `docs/protocolo/etapa4-objetivo4-particion-aleatoria.md`).

## Tabla

### datos

| id | cifra | valor | qué mide | fuente | huella |
|---|---|---|---|---|---|
| D01 | pozos del conjunto FORCE 2020 con etiqueta | 118 | pozos del archivo consolidado | `manifiesto_datos.json` | `790b2fe9` |
| D02 | filas (una por muestra de profundidad) | 1,429,694 | filas del archivo consolidado | `manifiesto_datos.json` | `790b2fe9` |
| D03 | clases de litofacies | 12 | etiquetas de clase de la partición | `manifiesto_datos.json` | `790b2fe9` |
| D04 | pozos de prueba (reservados, uso único) | 22 | pozos con split = test | `etapa4_particion.csv` | `c55dc4d0` |
| D05 | pozos del pool de diseño | 96 | pozos con split = cv | `etapa4_particion.csv` | `c55dc4d0` |
| D06 | pozos del pliegue 0 (validación fija) | 20 | pozos con fold = 0 | `etapa4_particion.csv` | `c55dc4d0` |
| D07 | pozos de entrenamiento (pliegues 1–4) | 76 | pozos con fold 1–4 | `etapa4_particion.csv` | `c55dc4d0` |
| D09 | paso de muestreo en profundidad | 0.152 m | diferencia de profundidad más frecuente entre filas consecutivas (pozos del pliegue 0) | `paralelo/etapa7/pred_pliegue0_cnn_s0.parquet` | `ea453cf0` |
| D10 | filas por pozo, promedio | 12,116 | aritmética de D02 / D01 | `manifiesto_datos.json` | `790b2fe9` |
| D08 | filas de prueba | 242,918 | filas evaluadas en la prueba | `Drive paralelo/etapa9/prueba/registro_prueba.json` | `28a2c732` |
| D11 | pozos con la confianza del intérprete | 108 de 118 | pozos fuera del grupo leaderboard de la competencia, cuyo archivo no trae esa columna | `Drive etapa1_inventario_pozos.csv` | `74d140d4` |
| D18 | grupo train de la competencia | 98 pozos, 1,170,511 filas | pozos y filas por grupo de origen | `Drive etapa1_inventario_pozos.csv` | `74d140d4` |
| D19 | grupo hidden_test de la competencia | 10 pozos, 122,397 filas | pozos y filas por grupo de origen | `Drive etapa1_inventario_pozos.csv` | `74d140d4` |
| D20 | grupo leaderboard_test de la competencia | 10 pozos, 136,786 filas | pozos y filas por grupo de origen | `Drive etapa1_inventario_pozos.csv` | `74d140d4` |
| D21 | filas por pozo, mínimo y máximo | 1,734 y 25,131 | extremos de filas por pozo | `Drive etapa1_inventario_pozos.csv` | `74d140d4` |
| D22 | pozos de prueba que estaban en el entrenamiento de la competencia | 17 de 22 | cruce de la partición con el grupo de origen | `Drive etapa1_inventario_pozos.csv` | `74d140d4` |
| D12 | curvas de registro en el conjunto | 20 | columnas de curvas de la matriz de faltantes | `Drive etapa1_faltantes_pozo_curva.csv` | `9c5ee0aa` |
| D13 | curvas medidas en los 118 pozos | 5 | curvas sin ningún pozo con 100% de faltante | `Drive etapa1_faltantes_pozo_curva.csv` | `9c5ee0aa` |
| D14 | máximo de curvas medidas en un pozo | 18 | curvas con menos de 100% de faltante, por pozo | `Drive etapa1_faltantes_pozo_curva.csv` | `9c5ee0aa` |
| D15 | curvas nunca medidas por pozo, promedio | 6.7 | curvas con 100% de faltante, promedio sobre 118 pozos | `Drive etapa1_faltantes_pozo_curva.csv` | `9c5ee0aa` |
| D23 | columnas de la tabla curada | 47 | manifiesto de la Etapa 2 | `manifiesto_datos.json` | `790b2fe9` |
| D24 | pares pozo–curva completos, nunca medidos y parciales | 676, 796 y 888 de 2360 | 0%, 100% y faltante intermedio, con el filtro de centinelas corregido (Etapa 1, celda 26) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| D25 | pozos con etiqueta en todas sus filas | 118 de 118 | cobertura de la litofacies por pozo | `Drive etapa1_inventario_pozos.csv` | `74d140d4` |

### clases

| id | cifra | valor | qué mide | fuente | huella |
|---|---|---|---|---|---|
| C01 | Shale: filas y pozos | 61.31% en 118 pozos | porcentaje de filas etiquetadas y pozos donde aparece (Etapa 1, celda 24 del notebook) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| C02 | Sandstone: filas y pozos | 14.48% en 118 pozos | porcentaje de filas etiquetadas y pozos donde aparece (Etapa 1, celda 24 del notebook) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| C03 | Sandstone/Shale: filas y pozos | 12.61% en 117 pozos | porcentaje de filas etiquetadas y pozos donde aparece (Etapa 1, celda 24 del notebook) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| C04 | Limestone: filas y pozos | 4.86% en 114 pozos | porcentaje de filas etiquetadas y pozos donde aparece (Etapa 1, celda 24 del notebook) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| C05 | Marl: filas y pozos | 2.87% en 92 pozos | porcentaje de filas etiquetadas y pozos donde aparece (Etapa 1, celda 24 del notebook) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| C06 | Tuff: filas y pozos | 1.22% en 67 pozos | porcentaje de filas etiquetadas y pozos donde aparece (Etapa 1, celda 24 del notebook) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| C07 | Halite: filas y pozos | 1.03% en 4 pozos | porcentaje de filas etiquetadas y pozos donde aparece (Etapa 1, celda 24 del notebook) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| C08 | Chalk: filas y pozos | 0.98% en 15 pozos | porcentaje de filas etiquetadas y pozos donde aparece (Etapa 1, celda 24 del notebook) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| C09 | Coal: filas y pozos | 0.33% en 63 pozos | porcentaje de filas etiquetadas y pozos donde aparece (Etapa 1, celda 24 del notebook) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| C10 | Dolomite: filas y pozos | 0.17% en 47 pozos | porcentaje de filas etiquetadas y pozos donde aparece (Etapa 1, celda 24 del notebook) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| C11 | Anhydrite: filas y pozos | 0.13% en 10 pozos | porcentaje de filas etiquetadas y pozos donde aparece (Etapa 1, celda 24 del notebook) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| C12 | Basement: filas y pozos | 0.01% en 1 pozos | porcentaje de filas etiquetadas y pozos donde aparece (Etapa 1, celda 24 del notebook) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |

### datos

| id | cifra | valor | qué mide | fuente | huella |
|---|---|---|---|---|---|
| D16 | filas etiquetadas como lutita | 61.3% | proporción de filas de los 118 pozos (Etapa 1, celda 24 del notebook) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| D17 | filas de lutita, arenisca y arenisca arcillosa | 88.4% | suma de las tres clases mayoritarias (Etapa 1, celda 24 del notebook) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |

### eda

| id | cifra | valor | qué mide | fuente | huella |
|---|---|---|---|---|---|
| E01 | autocorrelación de GR entre lecturas consecutivas | 0.991 | ACF agregada a 0.152 m (Etapa 3, celda 117 del notebook) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |

### ventana

| id | cifra | valor | qué mide | fuente | huella |
|---|---|---|---|---|---|
| W01 | ventana W_ref | 339 filas (51.5 m) | largo del recorte de entrenamiento, fijado en la Etapa 3 antes de modelar; paso de 0.1524 m de FORCE 2020 | `paralelo/etapa6/representacion.json` | `3cf52a35` |
| W02 | W con los contactos de la etiqueta (pliegues 1–4) | 563 filas [431, 741] | mismo criterio de la Etapa 3 aplicado a la etiqueta; IC por pozos | `paralelo/etapa5/matriz_transicion/verificacion_W.json` | `f4c9f36a` |

### eda

| id | cifra | valor | qué mide | fuente | huella |
|---|---|---|---|---|---|
| E02 | autocorrelación de GR a 3.8 m | 0.807 | ACF agregada (Etapa 3, celda 117 del notebook) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| E03 | autocorrelación de GR a 19 m | 0.635 | ACF agregada (Etapa 3, celda 117 del notebook) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| E04 | autocorrelación de GR a 76 m | 0.374 | ACF agregada (Etapa 3, celda 117 del notebook) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| E05 | autocorrelación a 76 m de un autorregresivo de orden 1 con la misma ρ(1) | 0.011 | aritmética: E01 elevado a 500 | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| E06 | escala directa de las 12 curvas de roca | 0.9 a 1.7 m | último rezago con autocorrelación parcial apreciable (Etapa 3, celdas 117 a 119) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| E07 | ADF en GR: tramos que rechazan la caminata aleatoria | 92%; 100% en tramos largos | rechazo al 5%, regla de rezagos del curso; largos = 10 000 filas o más (celda 117) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| E08 | mediana del coeficiente γ̂ de la ADF en GR | -0.008 | velocidad de regreso al nivel (celda 117) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| E09 | varianza de GR por debajo de 4.6 m y por encima de 76 m | 8.6% y 67% | fracción del espectro (segmentos de 8 000 filas, celda 117) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| E10 | correlación cruda RHOB–DTC | -0.795 | correlación en la misma profundidad antes de preblanquear (celda 127) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| E11 | máxima correlación preblanqueada entre curvas núcleo | 0.138 | valor absoluto, 10 pares de las 5 curvas núcleo (celda 127) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| E12 | tramos y pozos del análisis de puntos de cambio | 150 tramos de 103 pozos | tramos de al menos 2 000 filas con las 5 curvas núcleo (celda 131) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| E13 | espesor mediano y contactos por km, β = 31.6 y β = 562 | 6.2 → 62 m; 70 → 8 por km | rango confiable de β; 13 valores en la grilla (celda 132) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| E14 | topes de formación con un contacto a 2 m o menos, β = 31.6 | 79% (azar 24%) | sensibilidad frente a cortes al azar (celda 133) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| E15 | distancia de una fila al contacto más cercano, β = 31.6 | mediana 4.9 a 5.0 m; percentil 90 24.5 a 25.7 m | cota baja y alta según el tratamiento de los bordes (celda 136) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |

### ventana

| id | cifra | valor | qué mide | fuente | huella |
|---|---|---|---|---|---|
| W04 | medio ancho h y sensibilidad de W | h = 169; W = 231 y 471 con β = 17.8 y 56.2 | percentil 90 de la distancia al contacto, ponderado por pozo (celda 137) | `paralelo/notebook/Proyecto_Integrador_II.ipynb` | `478e53d9` |
| W05 | hueco máximo que se interpola (G_max) | 8 filas | representación de la Etapa 6 | `paralelo/etapa6/representacion.json` | `3cf52a35` |
| W03 | campo receptivo de la CNN | 339 filas | filas de contexto vertical que ve cada predicción | `paralelo/etapa7/config.json` | `7b58a652` |

### markov

| id | cifra | valor | qué mide | fuente | huella |
|---|---|---|---|---|---|
| H01 | permanencia media en lutita, arenisca y arenisca arcillosa | 9.6 / 4.2 / 3.0 m | espesor medio implícito en la diagonal de la matriz de transición (pliegues 1–4) | `paralelo/etapa5/matriz_transicion/permanencias.csv` | `697fcbd0` |
| H02 | variación de la permanencia entre pozos (P90/P10) en las tres clases mayoritarias | 4 a 8 veces | una cadena homogénea supone el mismo valor en todos los pozos | `paralelo/etapa5/matriz_transicion/permanencias.csv` | `697fcbd0` |
| H03 | coeficiente de variación del espesor de capa | 2.1 a 3.7 | las 5 clases con 1 000 capas o más; una distribución geométrica da cerca de 1 | `paralelo/etapa5/matriz_transicion/espesores_por_clase.csv` | `d0b6490e` |
| H04 | persistencia de la etiqueta a 25.7 m: observada y según la cadena | 0.69 y 0.41 (+0.27) | probabilidad de seguir en la misma clase; la cadena de orden 1 olvida antes | `paralelo/etapa5/matriz_transicion/persistencia.csv` | `9451775c` |

### redes

| id | cifra | valor | qué mide | fuente | huella |
|---|---|---|---|---|---|
| M01 | canales de entrada | 42 + 1 | 14 curvas escaladas, 14 marcas de faltante y 14 de interpolado, más la marca de fila real | `paralelo/etapa6/representacion.json` | `3cf52a35` |
| M02 | recortes de entrenamiento | 5,563 de 339 filas, paso 169 | con 169 filas de contexto a cada lado (677 filas de entrada) | `paralelo/etapa6/bordes.json` | `551de5e8` |
| M03 | entrenamiento | lote 32, AdamW 0.001 / 0.01, recorte 1, hasta 60 épocas, paciencia 8 | configuración común a todas las redes | `paralelo/etapa7/config.json` | `7b58a652` |
| M04 | arquitecturas | CNN de 8 bloques, ancho 64, dropout 0.1; BiLSTM de 2 capas × 64, dropout 0.2 | dilataciones 1, 2, 4, 8, 16, 32, 64, 42 | `paralelo/etapa7/config.json` | `7b58a652` |
| M07 | tiempo de entrenamiento por corrida en GPU | 0.7 a 5.1 min | 6 corridas de la comparación de arquitecturas | `paralelo/etapa7/config.json` | `7b58a652` |
| M05 | semillas por arquitectura | 3 | la semilla 0 de cada arquitectura se fijó antes como candidata | `paralelo/etapa7/config.json` | `7b58a652` |
| M06 | parámetros de la CNN sin contexto | 37,900 | misma CNN con filtros de tamaño 1 | `paralelo/etapa7/comparacion/control/config_control.json` | `7e890587` |

### referencia_cv96

| id | cifra | valor | qué mide | fuente | huella |
|---|---|---|---|---|---|
| R01 | regresión logística, validación cruzada | -0.920 [-1.022, -0.829] | puntaje de penalización de FORCE promediado por pozo; 0 es perfecto, más alto es mejor; IC 95% bootstrap por pozo | `paralelo/etapa5/tabla_comparativa.csv` | `a0c92481` |
| R02 | constante (siempre lutita), validación cruzada | -1.221 [-1.332, -1.112] | puntaje de penalización de FORCE promediado por pozo; 0 es perfecto, más alto es mejor; IC 95% bootstrap por pozo | `paralelo/etapa5/tabla_comparativa.csv` | `a0c92481` |
| R03 | Markov oculto A, validación cruzada | -1.108 [-1.215, -1.005] | puntaje de penalización de FORCE promediado por pozo; 0 es perfecto, más alto es mejor; IC 95% bootstrap por pozo | `paralelo/etapa5/tabla_comparativa.csv` | `a0c92481` |
| R04 | Markov oculto B, validación cruzada | -0.930 [-1.030, -0.838] | puntaje de penalización de FORCE promediado por pozo; 0 es perfecto, más alto es mejor; IC 95% bootstrap por pozo | `paralelo/etapa5/tabla_comparativa.csv` | `a0c92481` |
| R05 | logística − constante, validación cruzada | +0.30 | diferencia de medias por pozo (aritmética de R01 y R02) | `paralelo/etapa5/tabla_comparativa.csv` | `a0c92481` |
| R06 | error de la logística en el continuo arena–arena arcillosa–lutita | 60.5% | fracción del puntaje perdido entre Ss, SsSh y Sh | `paralelo/etapa5/analisis_error/descomposicion.csv` | `f7607b4c` |

### pliegue0

| id | cifra | valor | qué mide | fuente | huella |
|---|---|---|---|---|---|
| P01 | CNN con contexto (cnn_s0), pliegue 0 | -0.637 [-0.730, -0.547] | puntaje de penalización de FORCE promediado por pozo; 0 es perfecto, más alto es mejor; 20 pozos | `paralelo/etapa7/comparacion/tabla_comparativa.csv` | `e94692d4` |
| P02 | BiLSTM (bilstm_s0), pliegue 0 | -0.692 [-0.836, -0.570] | puntaje de penalización de FORCE promediado por pozo; 0 es perfecto, más alto es mejor; 20 pozos | `paralelo/etapa7/comparacion/tabla_comparativa.csv` | `e94692d4` |
| P03 | CNN sin contexto (cnn_r1_s0), pliegue 0 | -0.682 [-0.808, -0.566] | puntaje de penalización de FORCE promediado por pozo; 0 es perfecto, más alto es mejor; 20 pozos | `paralelo/etapa7/comparacion/tabla_comparativa.csv` | `e94692d4` |
| P04 | regresión logística, pliegue 0 | -0.820 [-1.018, -0.652] | puntaje de penalización de FORCE promediado por pozo; 0 es perfecto, más alto es mejor; 20 pozos | `paralelo/etapa7/comparacion/tabla_comparativa.csv` | `e94692d4` |
| P05 | constante, pliegue 0 | -1.072 [-1.289, -0.888] | puntaje de penalización de FORCE promediado por pozo; 0 es perfecto, más alto es mejor; 20 pozos | `paralelo/etapa7/comparacion/tabla_comparativa.csv` | `e94692d4` |
| P06 | F1 macro de cnn_s0, pliegue 0 | 0.339 | promedio del F1 de las clases; de 0 a 1, más alto es mejor | `paralelo/etapa7/comparacion/tabla_comparativa.csv` | `e94692d4` |
| P07 | cnn_s0 − logística, pliegue 0 | +0.184 [0.053, 0.334]; gana en 14 de 20; real, robusto | diferencia pareada por pozo (A − B), IC 95% bootstrap por pozo; real si el IC excluye 0 | `paralelo/etapa7/comparacion/contrastes.json` | `d9cd5a9c` |
| P08 | bilstm_s0 − logística, pliegue 0 | +0.128 [0.032, 0.226]; gana en 13 de 20; real, robusto | diferencia pareada por pozo (A − B), IC 95% bootstrap por pozo; real si el IC excluye 0 | `paralelo/etapa7/comparacion/contrastes.json` | `d9cd5a9c` |
| P09 | cnn_s0 − constante, pliegue 0 | +0.435 [0.307, 0.585]; gana en 20 de 20; real | diferencia pareada por pozo (A − B), IC 95% bootstrap por pozo; real si el IC excluye 0 | `paralelo/etapa7/comparacion/contrastes.json` | `d9cd5a9c` |
| P10 | CNN con contexto − CNN sin contexto (medias de 3 semillas), pliegue 0 | +0.033 [0.007, 0.064]; gana en 13 de 20; real | diferencia pareada por pozo (A − B), IC 95% bootstrap por pozo; real si el IC excluye 0 | `paralelo/etapa7/comparacion/contrastes.json` | `d9cd5a9c` |
| P11 | CNN sin contexto − logística (medias de 3 semillas), pliegue 0 | +0.141 [0.018, 0.277]; gana en 15 de 20; real | diferencia pareada por pozo (A − B), IC 95% bootstrap por pozo; real si el IC excluye 0 | `paralelo/etapa7/comparacion/contrastes.json` | `d9cd5a9c` |
| P12 | CNN − BiLSTM (medias de 3 semillas), pliegue 0 | +0.035 [-0.008, 0.087]; gana en 11 de 20; no real | diferencia pareada por pozo (A − B), IC 95% bootstrap por pozo; real si el IC excluye 0 | `paralelo/etapa7/comparacion/contrastes.json` | `d9cd5a9c` |
| P13 | peso por clase α = 0.5 − α = 0 (CNN) | -0.009 [-0.059, 0.034]; gana en 11 de 20; no real | diferencia pareada por pozo (A − B), IC 95% bootstrap por pozo; real si el IC excluye 0; no se adoptó | `paralelo/etapa7/hiperparametros/contraste_alfa.json` | `8d7feecc` |
| P14 | pérdida con penalización − sin penalización (CNN) | +0.008 [-0.037, 0.048]; gana en 10 de 20; no real | diferencia pareada por pozo (A − B), IC 95% bootstrap por pozo; real si el IC excluye 0; no se adoptó | `paralelo/etapa7/penalizacion/contraste_con_sin.json` | `401bab4c` |
| P15 | F1 macro de la CNN con α = 0 y α = 0.5 (media de 3 semillas) | 0.324 y 0.402 | el peso por clase mejora las clases raras sin mejorar el puntaje | `paralelo/etapa7/comparacion/tabla_comparativa.csv` | `e94692d4` |
| P16 | sensibilidad de W (231 y 471 filas) frente a 339, CNN y BiLSTM | +0.0002 a +0.0093; ninguna real | 4 diferencias, IC entre -0.042 y 0.054 | `paralelo/etapa7/hiperparametros/sensibilidad_W.json` | `651156db` |

### evaluacion

| id | cifra | valor | qué mide | fuente | huella |
|---|---|---|---|---|---|
| V01 | remuestreos bootstrap por pozo | 2,000 | IC 95% por percentiles | `equipo/metricas.py` | `d9cb995e` |
| V03 | costo de confundir arenisca con arenisca arcillosa, con lutita y con sal | 2, 3.5 y 4 (máximo de la matriz 4) | matriz de penalización de FORCE 2020; el puntaje es el costo promedio con signo negativo | `equipo/penalty_matrix.npy` | `c312481a` |
| V04 | submatriz de penalización: arenisca, arenisca arcillosa, lutita y sal | 0 2 3.5 4; 2 0 2.375 3.875; 3.5 2.375 0 4; 4 3.875 4 0 | filas y columnas en ese orden | `equipo/penalty_matrix.npy` | `c312481a` |
| V02 | contrastes de la familia declarada (Bonferroni) | 5 | IC al 1 − 0.05/k | `paralelo/etapa7/comparacion/contrastes.json` | `d9cd5a9c` |

### etapa8

| id | cifra | valor | qué mide | fuente | huella |
|---|---|---|---|---|---|
| I01 | suavizado semi-Markov − salida cruda (cnn_s0) | 0.000 (empate en 20 de 20) | el criterio sin etiqueta eligió no suavizar (λ = ∞); no se adoptó | `paralelo/etapa8/suavizado/contrastes_suavizado.json` | `f6e9058b` |
| I02 | error de calibración (ECE) de cnn_s0 | 0.025 | distancia media entre confianza y acierto; 0 es perfecto; no se recalibró (T = 1) | `paralelo/etapa8/calibracion/calibracion.json` | `3dcd19ae` |
| I03 | error de cnn_s0 en el continuo Ss–SsSh–Sh | 66% | fracción del puntaje perdido | `paralelo/etapa8/analisis_error/descomposicion.csv` | `087306b7` |
| I04 | error de cnn_s0 entre arena arcillosa y lutita (ambos sentidos) | 40% | fracción del puntaje perdido | `paralelo/etapa8/analisis_error/descomposicion.csv` | `087306b7` |
| I05 | tipología del error de cnn_s0 (delgada / contacto / espuria / sostenida) | 19 / 18 / 8 / 56% | capa delgada perdida, contacto corrido, capa espuria, confusión sostenida | `paralelo/etapa8/analisis_error/tipologia.csv` | `c610a9e9` |
| I06 | parte de la ventaja de cnn_s0 sobre la logística que está en la confusión sostenida | 78% | aritmética sobre las columnas absolutas de la tipología | `paralelo/etapa8/analisis_error/tipologia.csv` | `c610a9e9` |
| I09 | costo del error encontrado al revisar el 20% del espesor menos confiable | 43% | cnn_s0, pliegue 0; revisar al azar encontraría el 20% | `paralelo/etapa8/calibracion/validacion_confianza.json` | `dd6688e7` |
| I10 | capas de confianza baja: espesor y costo del error | 24% y 51% | cnn_s0, pliegue 0 | `paralelo/etapa8/calibracion/validacion_confianza.json` | `dd6688e7` |
| I11 | separabilidad por la mejor curva: SsSh–Sh y Ss–Sh | AUC 0.81 (NPHI) y 0.95 (GR) | área bajo la curva ROC de una sola curva, etiqueta de los pliegues 1–4 | `paralelo/etapa8/analisis_error/separabilidad_pliegues1-4.csv` | `90d38bc6` |
| I12 | costo de las capas espurias: CNN sin contexto y con contexto (medias) | 0.109 y 0.046 | el contexto reduce las capas cortas inventadas | `paralelo/etapa8/analisis_error/tipologia.csv` | `c610a9e9` |
| I13 | optimismo de la parada temprana en cnn_s0 | 0.039 | mejor época 3 de 11; puntaje con la época elegida por las otras semillas | `paralelo/etapa7/comparacion/optimismo_parada.json` | `91a61fdc` |
| I07 | ocluir NPHI (cnn_s0) | -0.246 [-0.345, -0.146]; gana en 4 de 20; real, robusto | cambio del puntaje al quitar la curva; negativo = la curva ayuda | `paralelo/etapa8/saliencia/contrastes_oclusion.json` | `93685d3d` |
| I08 | ocluir PEF (cnn_s0) | -0.042 [-0.076, -0.004]; gana en 5 de 19; real | cambio del puntaje al quitar la curva; negativo = la curva ayuda | `paralelo/etapa8/saliencia/contrastes_oclusion.json` | `93685d3d` |

### prueba

| id | cifra | valor | qué mide | fuente | huella |
|---|---|---|---|---|---|
| T01 | CNN con contexto (cnn_s0), prueba | -0.807 [-1.030, -0.622] | puntaje de penalización de FORCE promediado por pozo; 0 es perfecto, más alto es mejor; 22 pozos no vistos | `Drive paralelo/etapa9/prueba/resultados_prueba.json` | `8f23e604` |
| T02 | BiLSTM (bilstm_s0), prueba | -0.843 [-1.045, -0.666] | puntaje de penalización de FORCE promediado por pozo; 0 es perfecto, más alto es mejor; 22 pozos no vistos | `Drive paralelo/etapa9/prueba/resultados_prueba.json` | `8f23e604` |
| T03 | CNN sin contexto (cnn_r1_s0), prueba | -0.807 [-0.996, -0.653] | puntaje de penalización de FORCE promediado por pozo; 0 es perfecto, más alto es mejor; 22 pozos no vistos | `Drive paralelo/etapa9/prueba/resultados_prueba.json` | `8f23e604` |
| T04 | regresión logística, prueba | -0.857 [-1.013, -0.720] | puntaje de penalización de FORCE promediado por pozo; 0 es perfecto, más alto es mejor; 22 pozos no vistos | `Drive paralelo/etapa9/prueba/resultados_prueba.json` | `8f23e604` |
| T05 | constante, prueba | -1.192 [-1.421, -0.984] | puntaje de penalización de FORCE promediado por pozo; 0 es perfecto, más alto es mejor; 22 pozos no vistos | `Drive paralelo/etapa9/prueba/resultados_prueba.json` | `8f23e604` |
| T06 | cnn_s0 − logística, prueba | +0.050 [-0.134, 0.190]; gana en 16 de 22; no real | diferencia pareada por pozo (A − B), IC 95% bootstrap por pozo; real si el IC excluye 0; contraste declarado | `Drive paralelo/etapa9/prueba/resultados_prueba.json` | `8f23e604` |
| T07 | cnn_s0 − constante, prueba | +0.386 [0.255, 0.524]; gana en 20 de 22; real, robusto | diferencia pareada por pozo (A − B), IC 95% bootstrap por pozo; real si el IC excluye 0; contraste declarado | `Drive paralelo/etapa9/prueba/resultados_prueba.json` | `8f23e604` |
| T08 | cnn_s0 − CNN sin contexto, prueba | +0.0004 [-0.153, 0.120]; gana en 15 de 22; no real | diferencia pareada por pozo (A − B), IC 95% bootstrap por pozo; real si el IC excluye 0; contraste declarado | `Drive paralelo/etapa9/prueba/resultados_prueba.json` | `8f23e604` |
| T09 | F1 macro de cnn_s0, prueba | 0.356 | promedio del F1 de las clases; de 0 a 1, más alto es mejor | `Drive paralelo/etapa9/prueba/resultados_prueba.json` | `8f23e604` |
| T10 | F1 macro de logistica, prueba | 0.254 | promedio del F1 de las clases; de 0 a 1, más alto es mejor | `Drive paralelo/etapa9/prueba/resultados_prueba.json` | `8f23e604` |
| T18 | F1 macro de bilstm_s0, prueba | 0.264 | promedio del F1 de las clases; de 0 a 1, más alto es mejor | `Drive paralelo/etapa9/prueba/resultados_prueba.json` | `8f23e604` |
| T19 | F1 macro de cnn_r1_s0, prueba | 0.295 | promedio del F1 de las clases; de 0 a 1, más alto es mejor | `Drive paralelo/etapa9/prueba/resultados_prueba.json` | `8f23e604` |
| T20 | F1 macro de constante, prueba | 0.086 | promedio del F1 de las clases; de 0 a 1, más alto es mejor | `Drive paralelo/etapa9/prueba/resultados_prueba.json` | `8f23e604` |
| T11 | caída pliegue 0 → prueba, cnn_s0 | -0.637 → -0.807 (-0.170) | brecha entre pozos usados en el diseño y pozos no vistos | `Drive paralelo/etapa9/prueba/resultados_prueba.json` | `8f23e604` |
| T12 | caída pliegue 0 → prueba, logistica | -0.820 → -0.857 (-0.037) | brecha entre pozos usados en el diseño y pozos no vistos | `Drive paralelo/etapa9/prueba/resultados_prueba.json` | `8f23e604` |
| T21 | caída pliegue 0 → prueba, constante | -1.072 → -1.192 (-0.121) | brecha entre pozos usados en el diseño y pozos no vistos | `Drive paralelo/etapa9/prueba/resultados_prueba.json` | `8f23e604` |
| T13 | filas por nivel de confianza, prueba (alta / media / baja) | 55% / 21% / 24% | proporción de filas en capas predichas con pureza esperada ≥ 0.80, ≥ 0.60, < 0.60 | `Drive paralelo/etapa9/prueba/resultados_prueba.json` | `8f23e604` |
| T14 | filas por nivel de confianza, pliegue 0 (alta / media / baja) | 52% / 26% / 22% | misma medida que T13, calculada igual | `Drive paralelo/etapa9/prueba/resultados_prueba.json` | `8f23e604` |
| T15 | capas predichas por cnn_s0 en la prueba | 5,703 | rachas de la misma clase dentro de un sub-tramo | `Drive paralelo/etapa9/prueba/resultados_prueba.json` | `8f23e604` |
| T16 | predicciones prerregistradas cumplidas | 11 de 12 | falla P6 | `Drive paralelo/etapa9/prueba/resultados_prueba.json` | `8f23e604` |
| T17 | alarmas de fuga activadas | 0 de 3 | resultado demasiado bueno frente a umbrales prerregistrados | `Drive paralelo/etapa9/prueba/resultados_prueba.json` | `8f23e604` |

### aws

| id | cifra | valor | qué mide | fuente | huella |
|---|---|---|---|---|---|
| A01 | reproducción en CPU (SageMaker) de las predicciones de prueba hechas en GPU | concordancia 1.0; diferencia máxima de probabilidad 5.4e-7 | fracción de filas con la misma clase y mayor diferencia de probabilidad (registro de ejecución, no archivo de salida) | `docs/paralelo/etapa9-aws.md` | `bf21ec35` |
| A02 | reevaluación de cnn_s0 en el pliegue 0 dentro del pipeline | -0.6365736464803491 | igual a P01 con todos los decimales (registro de ejecución, no archivo de salida) | `docs/paralelo/etapa9-aws.md` | `bf21ec35` |
| A03 | sub-tramos generados por el flujo de datos (raw → features) | 296 | tramos continuos de pozo listos para el modelo (registro de ejecución, no archivo de salida) | `docs/paralelo/etapa9-aws.md` | `bf21ec35` |
| A04 | versión registrada del modelo | force2020-litofacies/1 (aprobada) | Model Registry de SageMaker, sin endpoint (registro de ejecución, no archivo de salida) | `docs/paralelo/etapa9-aws.md` | `bf21ec35` |
| A05 | costo del Learner Lab | USD 0 de 50 | crédito consumido al cierre (registro de ejecución, no archivo de salida) | `docs/paralelo/etapa9-aws.md` | `bf21ec35` |
| A06 | alerta de monitoreo por confianza baja | más de 40% del espesor de un pozo | umbral del plan de monitoreo aprobado (registro de ejecución, no archivo de salida) | `docs/paralelo/etapa9-aws.md` | `bf21ec35` |
| A07 | criterio de reentrenamiento | al menos 10 pozos etiquetados nuevos | del orden de un pliegue; el candidato pasa la misma compuerta (registro de ejecución, no archivo de salida) | `docs/paralelo/etapa9-aws.md` | `bf21ec35` |
| A08 | objetos en el bucket al cierre | 142 | inventario de cierre, sin recursos con costo por hora (registro de ejecución, no archivo de salida) | `docs/paralelo/etapa9-aws.md` | `bf21ec35` |
