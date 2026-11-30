# Predicción de litofacies a partir de registros de pozo (FORCE 2020)

Proyecto Integrador II, Maestría en Ciencia de Datos y Analítica, Universidad EAFIT (2026-2). Equipo 7: Juan José Morales, David Gómez, Daniel Pareja, Andrés Velasco y Santiago Molano.

## Qué hace

Predice el tipo de roca (litofacies, 12 clases) a cada profundidad de un pozo a partir de sus registros geofísicos, las curvas de propiedades físicas que se miden a lo largo del pozo. Cada pozo se trata como una serie multivariada indexada por profundidad, y la pregunta es si mirar el contexto vertical (las mediciones de arriba y de abajo) mejora la predicción en pozos completos que el modelo nunca vio. Se comparan, con el mismo protocolo, modelos estadísticos y redes con y sin contexto; el mejor se empaqueta en un flujo reproducible en AWS.

## Resultado principal

Puntaje de FORCE 2020 promediado por pozo (0 es perfecto, más alto es mejor) en los 22 pozos de prueba, evaluados una sola vez, con su IC 95 % por bootstrap de pozos:

| modelo | prueba (22 pozos) |
|---|---|
| CNN dilatada con contexto (`cnn_s0`) | −0.807 [−1.030, −0.622] |
| BiLSTM | −0.843 [−1.045, −0.666] |
| CNN sin contexto (control) | −0.807 [−0.996, −0.653] |
| Regresión logística | −0.857 [−1.013, −0.720] |
| Constante (siempre lutita) | −1.192 [−1.421, −0.984] |

La CNN supera con claridad al constante (+0.386, IC [0.255, 0.524]), pero no se distingue de la regresión logística (+0.050, IC [−0.134, 0.190]) ni de la misma red sin contexto (+0.0004). En pozos no vistos no se pudo demostrar que el contexto vertical aporte. Todas las cifras del informe, de la presentación y de esta tabla salen de `paralelo/etapa10/cifras_finales.md`, con su archivo de origen y su huella.

## Cómo obtener los datos

Los datos no están en este repositorio. La fuente es el conjunto público de la competencia FORCE 2020 (Bormann et al., 2020, Zenodo, DOI [10.5281/zenodo.4351156](https://doi.org/10.5281/zenodo.4351156)), con la copia de trabajo en <https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition>, carpeta `lithology_competition/data`. El conjunto compilado tiene licencia CC BY 4.0 y los registros originales la licencia noruega de datos abiertos NOLD 2.0. El notebook descarga los archivos desde ahí y verifica sus huellas contra `manifiesto_datos.json`.

## Cómo reproducir

**Nivel 1, verificar huellas (minutos, sin datos ni GPU).** Comprueba que la partición, la matriz de penalización y los 186 productos de las Etapas 5 a 8 que están en el repositorio son los registrados:

```bash
git clone https://github.com/juanjo2684/force2020-litofacies.git
cd force2020-litofacies
pip install -r requirements.txt
python verificar_huellas.py        # debe imprimir "190 de 190 huellas coinciden"
```

**Nivel 2, correr los notebooks en Colab (horas, con GPU).** Copiar el repositorio a `MyDrive/Proyecto_Integrador_II` y abrir `paralelo/notebook/Proyecto_Integrador_II.ipynb` en Colab con GPU. Las secciones 1 a 4 descargan la fuente, curan los datos y construyen la partición y la prueba sellada; las secciones 5 a 8 entrenan y analizan los modelos; las últimas celdas (Etapa 9) hacen la evaluación única de la prueba y arman el paquete para AWS. Las celdas de cierre de cada etapa imprimen las huellas de sus productos para compararlas con los manifiestos y con `paralelo/huellas.json`. Las reglas de evaluación están en `docs/protocolo/protocolo-evaluacion.md`.

**Nivel 3, correr el flujo en AWS.** Con una cuenta de AWS (se usó AWS Academy Learner Lab, `us-east-1`), seguir `paralelo/etapa9/aws/README.md`: capas de datos en S3, Glue y Step Functions para el procesamiento, y un pipeline de SageMaker que reevalúa el modelo, aplica la compuerta, predice por lotes, valida y registra. La ejecución del 30 de noviembre de 2026 y sus resultados están en `docs/paralelo/etapa9-aws.md`.

## Estado

| etapa | estado |
|---|---|
| 1. Inspección y consolidación de los datos | completa |
| 2. Curación y control de calidad | completa |
| 3. Análisis exploratorio como series (W = 339 filas, 51.5 m) | completa |
| 4. Protocolo de evaluación | completa |
| 5. Modelos de referencia | completa (`paralelo/etapa5/`) |
| 6. Preparación de datos para aprendizaje profundo | completa (`paralelo/etapa6/`) |
| 7. Modelado profundo y comparación | completa (`paralelo/etapa7/`) |
| 8. Interpretabilidad, incertidumbre y análisis de error | completa (`paralelo/etapa8/`) |
| 9. Industrialización en AWS | completa (`paralelo/etapa9/aws/`); la curación de la Etapa 2 no corre en AWS |
| 10. Consolidación y comunicación | completa: informe, presentación y este repositorio |

Las Etapas 5 a 10 se desarrollaron como trabajo paralelo del custodio de los datos, que el equipo adoptó como oficial el 30 de noviembre de 2026. Las rutas `paralelo/` se conservan para que las huellas, los registros de MLflow y los documentos de cada etapa sigan apuntando a los mismos archivos.

## Estructura

```
(raíz)                 notebook de las Etapas 1 a 4 publicado con el protocolo, partición, manifiesto de datos y evaluate_test
paralelo/notebook/     notebook del custodio, Etapas 1 a 9, con salidas
paralelo/etapa5..8/    productos de cada etapa (tablas, figuras, modelo cnn_s0.pt, predicciones del pliegue 0)
paralelo/etapa9/aws/   código del flujo en AWS (S3, Glue, Step Functions, SageMaker) y su diagrama
paralelo/etapa10/      cifras finales, mapa de la rúbrica, verificador de cifras y presentación
equipo/                módulos compartidos de acceso a datos y métricas, partición y matriz de penalización
docs/protocolo/        protocolo de evaluación (Etapa 4)
docs/paralelo/         prerregistro, resultados y enmiendas de cada objetivo de las Etapas 5 a 9
informe/               informe final (LaTeX, referencias, figuras y PDF)
verificar_huellas.py   verificación de huellas del nivel 1
```

## Informe y presentación

- Informe final: [`informe/Proyecto_integrador_II.pdf`](informe/Proyecto_integrador_II.pdf)
- Presentación: [`paralelo/etapa10/presentacion/presentacion_final.pdf`](paralelo/etapa10/presentacion/presentacion_final.pdf) (también en PPTX, con notas del orador)
