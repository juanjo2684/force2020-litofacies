# Mapa de la rúbrica (Etapa 10)

Cada ítem de las rúbricas de las tres materias (`3. RÚBRICAS PROYECTO INTEGRADOR 2.md`) se asigna a una sección del informe final (`informe/Proyecto_integrador_II.pdf`) y a las diapositivas de `paralelo/etapa10/presentacion/presentacion_final.pdf` que lo sustentan.

Estados: **cubierto** (el trabajo lo hace y hay evidencia registrada), **parcial** (lo hace en parte; lo que falta va a Limitaciones, 5.3) y **no cubierto** (no se hizo; se declara y no se inventa).

Los 8 puntos que exige el curso para la presentación quedan así: 1 nombre y 2 integrantes en la diapositiva 1; 3 problema y datos en la 2 y la 3; 4 EDA en la 4; 5 modelado de la 5 a la 7; 6 despliegue en la 8; 7 resultados de la 9 a la 11; 8 conclusiones en la 12.

## Métodos Estadísticos Avanzados

| # | ítem | evidencia | informe | diapositivas | estado |
|---|---|---|---|---|---|
| E1 | Rigor técnico en la formulación y aplicación | ACF, PACF, ADF y espectro agregados por pozo; CCF con preblanqueo; PELT; criterio explícito de W (W01); Markov oculto supervisado; bootstrap por pozo | 3.3, 3.4.1, 3.4.3 | 4, 5–7 | cubierto |
| E2 | Coherencia entre método y objetivo (predicción) | problema de predicción evaluado en pozos completos no vistos; la estadística fija el diseño (W, G_max) y da las líneas base | 3.1, 3.4 | 2–3, 5–7 | cubierto |
| E3 | Comparación crítica entre enfoques | constante, logística y Markov A/B (R01–R04); el Markov no supera a la logística y se explica con los supuestos violados (homogeneidad, duración geométrica, orden 1) | 3.4.1, 5.1 | 5–7, 9–11 | cubierto |
| E4 | Dominio conceptual, matemático y computacional | fórmulas del curso en 3.3; hacia adelante–hacia atrás del Markov; bootstrap pareado por pozo | 2, 3.3, 3.4.1 | 4, 5–7 | cubierto |
| E5 | Interpretación estadística de los resultados | IC por pozo y criterio de diferencia real (P07–P12, T06–T08); W con la etiqueta fuera del rango de diseño (W02) | 5.2 | 9–11 | cubierto |
| E6 | Claridad en la comunicación | glosario, principio de escritura, títulos con el hallazgo | todo | todo | cubierto |

## Aprendizaje Profundo

| # | ítem | evidencia | informe | diapositivas | estado |
|---|---|---|---|---|---|
| A1 | Pipeline de datos (preprocesamiento, aumentación, batching) | recortes que no cruzan pozos, bordes con máscara, escala ajustada solo con los pliegues 1–4, ponderación por pozo y clase, lotes de 32 | 3.4.2, 4.2 | 5–7 | parcial: sin aumentación de datos |
| A2 | Selección de arquitecturas según el problema | CNN 1-D dilatada con campo receptivo = W (W03) y BiLSTM; CNN sin contexto como control | 3.4.2 | 5–7 | parcial: sin transformador |
| A3 | Pérdida, optimización y estrategia de entrenamiento | entropía cruzada ponderada, AdamW, parada temprana por pozo; pérdida con penalización probada y no adoptada (P14) | 3.4.2 | 5–7 | cubierto |
| A4 | Estrategia de validación y métricas | partición por pozos, pliegue 0 fijo, prueba de uso único, puntaje de FORCE por pozo (D04–D07) | 3.4.3 | 2–3, 5–7 | cubierto |
| A5 | Comparación de arquitecturas o configuraciones | CNN − BiLSTM (P12), peso por clase (P13), penalización (P14), sensibilidad de W, control sin contexto (P10, T08) | 3.4.2, 5.1 | 5–7, 9–11 | cubierto |
| A6 | Manejo conceptual y matemático (retropropagación, regularización, generalización) | decaimiento de pesos, dropout, parada temprana; brecha pliegue 0 → prueba (T11) | 2, 3.4.2, 5.2 | 5–7, 9–11 | cubierto: la sección 2 explica retropropagación, decaimiento de pesos, dropout, parada temprana y generalización |
| A7 | Análisis de desempeño (sobreajuste, interpretabilidad básica) | curvas de entrenamiento, brecha (T11, T12), calibración (I02), oclusión (I07, I08), tipología del error (I05) | 5.1, 5.2 | 9–11 | cubierto |
| A8 | Claridad en la comunicación técnica | igual que E6 | todo | todo | cubierto |

## Sistemas de Aprendizaje Automático (MLOps)

| # | ítem | evidencia | informe | diapositivas | estado |
|---|---|---|---|---|---|
| M1 | Pipelines reproducibles (datos, entrenamiento, evaluación) | Step Functions raw → curated → features (A03); pipeline de SageMaker con reevaluación (A02), compuerta y Batch Transform | 4.1–4.3 | 8 | parcial: el entrenamiento no corre en AWS; se reproduce en Colab por huellas |
| M2 | Versionado de datos, modelos y experimentos | huellas SHA-256 y manifiestos, git, bucket versionado, Model Registry (A04) | 4.4 | 8 | cubierto |
| M3 | Seguimiento de experimentos | MLflow con todas las corridas de las Etapas 5–9 | 4.3 | 8 | cubierto |
| M4 | Estrategia de despliegue | inferencia por lotes (Batch Transform) sobre pozos completos; sin endpoint por diseño | 4.5 | 8 | cubierto (lotes); sin API |
| M5 | Monitoreo (deriva, degradación) | plan aprobado: confianza baja por pozo, curvas ausentes, recortes, brecha de referencia (T11, T13) | 4.5, 5.3 | 8 | parcial: plan documentado, no implementado |
| M6 | Automatización (pipelines, CI/CD) | Step Functions y SageMaker Pipelines | 4.2, 4.3 | 8 | parcial: sin CI/CD |
| M7 | Escalabilidad, eficiencia y robustez | CPU `ml.m5.large`, costo (A05), reproducción en CPU (A01), registro idempotente | 4.5 | 8 | parcial: sin pruebas de carga |
| M8 | Documentación técnica y reproducibilidad | README con tres niveles de reproducción, `docs/`, prueba de humo (Parte D) | 4, anexo | 8 | cubierto: prueba de humo con 190 de 190 huellas en una clonación limpia |
| M9 | Integración de extremo a extremo hasta un servicio funcional | raw → predicción con confianza por capa publicada en S3 | 4.6 | 8 | parcial: la curación de la Etapa 2 no corre en AWS (A4); el consumo es un archivo, no una aplicación |

## Limitaciones que el trabajo no cubre (van a 5.3, sin inventar)

1. Sin aumentación de datos (A1).
2. Sin transformador; solo CNN y BiLSTM (A2).
3. El entrenamiento no se orquesta en AWS; se reproduce en Colab con huellas y MLflow (M1).
4. El monitoreo es un plan, no un servicio en operación (M5).
5. Sin CI/CD ni pruebas de carga (M6, M7).
6. La curación de la Etapa 2 no corre en AWS: un pozo nuevo en su formato original no recorre todo el flujo; las correcciones manuales de `SP` son una tabla de configuración (M9).
7. El consumo es un archivo de predicciones en S3, sin API ni aplicación (M4, M9).
8. W con la etiqueta (W02) queda fuera del rango usado en el diseño; W no se cambió.
9. La ventaja del contexto vertical no se confirmó en la prueba (T06, T08) y la prueba tiene 22 pozos, así que los IC son anchos.
10. El modelo reentrenado con los 118 pozos no está evaluado: no queda prueba para él.

## Resumen

23 ítems: 16 cubiertos y 7 parciales con su limitación declarada en la sección 5.3 del informe. Ningún ítem queda sin sección ni sin diapositiva. Verificado al cierre de la sesión 36 contra el informe y la presentación finales.
