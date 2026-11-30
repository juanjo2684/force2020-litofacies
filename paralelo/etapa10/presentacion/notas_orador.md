# Notas del orador — presentación final (15 minutos)

## 1 · Juan José · ¿Puede un modelo leer la roca de un pozo que nunca vio?

Buenas tardes. Somos Andrés Velasco, Daniel Pareja, Santiago Molano, David Gómez y yo, Juan José Morales. Nuestra pregunta es fácil de decir: si le mostramos a un modelo las mediciones de un pozo que nunca vio, ¿puede decirnos qué roca hay a cada profundidad? Y, sobre todo, ¿le ayuda mirar lo que hay arriba y abajo?

## 2 · Juan José · Hoy un geólogo lee cada pozo a mano; queremos una primera lectura automática

Un pozo es un agujero de varios kilómetros que atraviesa capas de roca apiladas. Casi nunca vemos la roca, porque sacar muestras es muy costoso. Lo que sí tenemos son herramientas que bajan por el pozo y miden cada 15 centímetros propiedades físicas: la radiactividad natural, la densidad, la velocidad del sonido, la resistencia eléctrica. Cada propiedad forma una curva. Ninguna curva identifica la roca sola. Un geólogo las combina, como un médico que lee varios exámenes a la vez, y asigna un tipo de roca a cada profundidad. Es lento, porque un pozo tiene unas doce mil mediciones, y es subjetivo, porque dos especialistas pueden leer distinto el mismo tramo. Queremos una primera lectura automática que el geólogo revise, y solo sirve si funciona en pozos nuevos.

## 3 · Juan José · 118 pozos públicos; 22 se guardaron bajo llave para un único examen final

Usamos un conjunto de datos público, FORCE 2020: 118 pozos del Mar del Norte, con la roca interpretada por geólogos a cada profundidad, 1.43 millones de filas. Hay 12 tipos de roca, muy desiguales: la lutita, una roca de arcilla compactada, ocupa el 61 por ciento. Un modelo que dijera siempre lutita acertaría seis de cada diez veces sin aprender nada. La decisión más importante fue cómo separar los datos. Dos mediciones vecinas de un pozo son casi iguales, así que si mezcláramos filas de un mismo pozo entre entrenar y evaluar, el modelo vería casi la respuesta. Por eso separamos pozos completos, como en un examen: 76 pozos para estudiar, 20 para practicar y decidir, y 22 guardados bajo llave que abrimos una sola vez, al final.

## 4 · David · Las curvas se parecen a sí mismas hasta decenas de metros, así que el contexto se fijó por los cambios de roca

Antes de entrenar medimos cómo se comportan las curvas a lo largo del pozo, con las herramientas de series de tiempo del curso, usando la profundidad en lugar del tiempo. La autocorrelación dice cuánto se parece una lectura a otra que está a cierta distancia. En los rayos gamma vale 0.991 entre vecinas y todavía 0.374 a 76 metros. La curva sigue pareciéndose a sí misma a decenas de metros y no hay una distancia de corte. Por eso buscamos otro criterio: detectamos dónde saltan las curvas a la vez, como en un cambio de capa. Esos cortes coinciden con los límites geológicos conocidos el 79 por ciento de las veces, frente a un 24 por ciento al azar. Con ellos fijamos el contexto en 339 mediciones, 51.5 metros, antes de entrenar cualquier modelo.

## 5 · David · No todos los errores cuestan lo mismo; la logística es la vara a superar

¿Cómo medimos si un modelo es bueno? No todos los errores cuestan lo mismo. En la matriz de la competencia, confundir arenisca con arenisca arcillosa cuesta 2 y confundirla con sal cuesta 4, el máximo. El puntaje es el costo promedio por pozo con signo negativo, así que cero sería perfecto. La referencia es la regresión logística, que mira una sola profundidad a la vez: saca menos 0.92, frente a menos 1.22 de responder siempre lutita. Después probamos un modelo de Markov oculto, que agrega la idea de que las capas persisten. No la superó: menos 1.11 y menos 0.93 en sus dos versiones. La razón es que sus supuestos no se cumplen: lo que dura una capa cambia de cuatro a ocho veces de un pozo a otro, y el Markov aplica a todos el mismo promedio.

## 6 · Daniel · La CNN mira 51.5 m alrededor de cada punto; su gemela con los vecinos tapados es el control

Nuestra primera red es una convolucional, una CNN. Imaginen una lupa que se desliza a lo largo del pozo y combina cada profundidad con sus vecinas. Si apilamos varias de estas capas, cada predicción ve un tramo más largo. Usamos convoluciones dilatadas: la lupa salta posiciones, una, dos, cuatro, ocho, y el alcance crece muy rápido. Con ocho capas, cada predicción ve exactamente las 339 mediciones que fijó el análisis exploratorio. Pero si la CNN gana, ¿gana por mirar alrededor o porque es más flexible que la logística? Para separarlo entrenamos una gemela: la misma red y el mismo entrenamiento, con los vecinos tapados. La diferencia entre las dos es el aporte del contexto vertical.

## 7 · Andrés · La BiLSTM lee el tramo completo en los dos sentidos, y empata con la CNN

La segunda red es una LSTM bidireccional. Una red recurrente lee el pozo como se lee un texto, una medición tras otra, y lleva una memoria de lo que ya vio; sus compuertas deciden qué recordar y qué olvidar. La versión bidireccional lee el tramo dos veces, de arriba abajo y de abajo arriba, y combina las dos lecturas. Así, cada predicción usa todo el tramo continuo, mucho más que los 51 metros de la CNN. Ver más no dio ventaja: en los 20 pozos de práctica, la diferencia entre la CNN y la BiLSTM es 0.035, y su intervalo incluye el cero.

## 8 · Santiago · El flujo corre en AWS y reproduce exactamente el diseño

Todo esto tiene que funcionar fuera del cuaderno, así que montamos el flujo en AWS siguiendo el curso de sistemas. Los datos pasan por capas, de crudos a listos para el modelo, y en cada paso un control revisa que estén completos y que no se haya colado ninguna etiqueta de la prueba. Un flujo de promoción reevalúa el modelo, solo lo registra si supera a la logística y al constante, y predice por lotes, un pozo completo a la vez, sin un servidor encendido. El resultado fue exacto: la reevaluación dio el mismo puntaje del diseño con todos sus decimales, y las predicciones en CPU coincidieron al cien por ciento con las hechas en GPU. El modelo quedó registrado como versión 1 y el costo fue cero dólares. Falta llevar a AWS la limpieza de los datos.

## 9 · Andrés · En el diseño las redes ganan; en pozos nuevos quedan dentro del margen de la logística

Ahora, los resultados. Cada fila es un modelo y más a la derecha es mejor. El círculo azul es el puntaje en los 20 pozos de práctica, el cuadrado naranja en los 22 del examen final, y las barras muestran la incertidumbre. En la práctica, las redes ganan con claridad a la logística. En el examen final, la CNN sigue muy por encima de responder siempre lutita: 0.386 mejor, y gana en 20 de los 22 pozos. Pero frente a la logística la ventaja es de 0.050, con un intervalo que va de menos 0.134 a 0.190 e incluye el cero. Con 22 pozos no podemos decir que la red sea mejor. Además, la CNN bajó de menos 0.64 a menos 0.81: parte de su ventaja dependía de los pozos de práctica.

## 10 · Daniel · Casi toda la ganancia viene de combinar mejor las curvas, no de mirar a los vecinos

¿De dónde venía la ventaja? Aquí ayuda la gemela sin contexto. En los pozos de práctica, la red sin contexto ya supera a la logística por 0.141. Es decir, casi toda la ganancia viene de combinar las curvas de forma más flexible, no de mirar a los vecinos. Mirar alrededor agregó solo 0.033 más: real, pero pequeño. Y en el examen final, la diferencia entre la CNN y su gemela fue 0.0004, es decir, nada. Por eso no pudimos demostrar que el contexto vertical ayude en pozos nuevos. Sin la gemela, le habríamos atribuido al contexto una mejora que no era suya.

## 11 · Santiago · El modelo falla donde las rocas se parecen, y sabe cuándo dudar

¿Dónde se equivoca? El 40 por ciento del error está en un solo par: arenisca arcillosa y lutita. La arenisca arcillosa es una mezcla de las otras dos, así que es la frontera más difusa. Lo útil es que el modelo sabe cuándo duda: sus probabilidades están bien calibradas, y cada capa predicha recibe una confianza alta, media o baja que se publica con la predicción. Si el geólogo revisa primero el 20 por ciento del pozo con menor confianza, encuentra el 43 por ciento del error, más del doble que revisando al azar. Esa confianza es también la base del monitoreo: si en un pozo nuevo más del 40 por ciento del espesor sale con confianza baja, el sistema lo marca.

## 12 · Juan José · No se pudo demostrar que el contexto ayude; queda un método que no se engaña

Volvamos a la pregunta. Con 22 pozos de examen no pudimos demostrar que mirar el contexto vertical mejore la predicción en pozos nuevos. Es un resultado negativo, pero confiable: la prueba se abrió una sola vez, cada decisión se escribió antes de ver su resultado y un control nos mostró de dónde venía la ganancia. Queda un sistema reproducible en la nube que entrega la roca con su confianza. El siguiente paso es claro: más pozos de prueba, porque es lo que hoy limita la conclusión. Muchas gracias.
