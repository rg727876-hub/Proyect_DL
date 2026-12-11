# Guion de demostración

## Introducción

“Nuestro proyecto estudia intervenciones audiovisuales en un conjunto local asociado a figuras públicas peruanas. El sistema recibe un video con audio y dos referencias independientes: una fotografía y una grabación de voz. Buscamos comprobar si estas referencias ayudan a analizar el fragmento frente a un modelo que solo recibe el video.”

## Preparación de datos

“Primero conservamos la procedencia y revisamos los archivos. Tenemos 75 IDs candidatos, separados en entrenamiento, validación y prueba. También apartamos los videos utilizados como referencias para que no aparezcan como consultas. Los controles técnicos no certifican quién aparece ni si la fuente es auténtica, por eso mantenemos el estado provisional.”

“En el experimento generamos cuatro versiones por base: sin intervención añadida, intercambio facial, doblaje sintético y ambas. Conocemos la intervención porque la registra nuestro procedimiento de generación. El doblaje utiliza voces genéricas; no estamos afirmando haber clonado la voz de los personajes.”

## Cómo se entrena

“El video se procesa en ventanas de dos segundos. De cada ventana extraemos 16 imágenes del rostro y la boca y 32 000 muestras de audio. Las redes convolucionales aprenden características y el módulo temporal integra su orden. El detector se entrena desde cero con PyTorch en nuestra RTX 5060.”

Abrir `notebooks/01_entrenamiento_local.ipynb` para mostrar el control de GPU y el flujo del proyecto. Mostrar el registro del experimento ampliado, su configuración y el historial completo. No ejecutar un segundo entrenamiento mientras el primero sigue usando la GPU.

“Completamos 50 épocas y conservamos el checkpoint de menor pérdida de validación, además del último. Entrenar más no siempre mejora el modelo; por eso mostramos las curvas y evaluamos también una versión sin referencias con el mismo protocolo.”

## Demostración en pantalla

1. Abrir el enlace HTTPS de la sesión AWS y colocar la clave compartida por separado; si la sesión terminó, abrir `http://127.0.0.1:8765` con la aplicación local en ejecución e indicar que es la alternativa local.
2. Explicar las tres entradas: video, foto y voz. Mostrar el segundo inicial de la ventana.
3. En AWS, cargar los archivos de las carpetas de comparación de Descargas. Los ejemplos integrados solo aparecen cuando están incluidos en la instalación local. Aclarar que son muestras de validación conocidas, no una prueba independiente.
4. Mostrar la clase predicha y las cuatro puntuaciones. Si se equivoca, señalar la discrepancia registrada en pantalla y relacionarla con la matriz de confusión.
5. Cargar un fragmento propio o autorizado con una sola persona visible y voz clara, junto con sus referencias. Ejecutar el análisis.
6. Leer el resumen y descargar el reporte. Explicar que los archivos se eliminan al finalizar.

“La descripción que mostramos resume la predicción mediante una plantilla. No es una explicación causal de lo que ocurrió y no identifica al hablante. Preferimos una salida coherente y verificable en esta etapa, porque el texto libre del modelo todavía puede contradecir la clasificación.”

## Preguntas que puede hacer el profesor

**¿Por qué es multimodal?** Combina información visual y sonora, además de las referencias. Cada tipo de entrada aporta señales diferentes.

**¿Dónde está la temporalidad?** En las 16 imágenes ordenadas de una ventana de dos segundos y en el módulo que integra esa secuencia junto con el audio. La versión actual usa un Transformer temporal; no presentar una GRU como ya implementada.

**¿Qué significa intervalo de muestreo?** Es la separación nominal entre instantes de captura: dos segundos divididos entre 16 puntos son 0,125 segundos. El audio se muestrea a 16 000 valores por segundo.

**¿Las cuatro salidas prueban que el video es real o falso?** No. En este experimento representan intervenciones añadidas y documentadas. Para afirmar autenticidad de videos externos hace falta una validación más amplia y revisión de fuentes.

**¿Por qué usar referencias?** Para investigar si aportan información adicional. La comparación con y sin ellas permite medirlo; no asumimos de antemano que mejoran el resultado.

**¿Las referencias ya están verificadas?** Los archivos pasan comprobaciones técnicas, pero la revisión humana de identidad y autenticidad sigue pendiente. Eso limita las conclusiones que podemos presentar.

**¿Cómo evitan fuga de información?** Separación por ID candidato, exclusión de videos de referencia, comprobación de IDs fuente y duplicados exactos, y generación dentro de cada partición. Aun así, un ID mal asignado requiere revisión y no se resuelve con esos controles.

**¿Por qué no basta con la exactitud?** El macro-F1 permite observar el desempeño medio entre las cuatro clases. La matriz muestra qué condiciones se confunden. Los intervalos por candidato reflejan parte de la incertidumbre del conjunto pequeño.

**¿Qué aporta la adecuación local?** Las grabaciones corresponden al contexto audiovisual peruano y permiten estudiar sus condiciones. No significa que 75 candidatos representen toda la diversidad del Perú.

**¿El modelo describe libremente el video?** El código contiene un decodificador de texto, pero esa generación todavía no está validada. La web utiliza un resumen de plantilla basado en la predicción y lo indica expresamente.

**¿Pueden publicarlo como detector confiable?** Por ahora es una demostración de investigación. Deben revisarse las referencias, ampliar los métodos de manipulación y evaluar material independiente antes de afirmar confiabilidad general.

**¿Dónde se despliega?** Se verificó el contenedor CPU en EC2 y su enlace HTTPS público mediante CloudFront. El entrenamiento permanece en la GPU local. La API exige clave y la sesión tiene apagado automático; no es un servicio permanente. Véase `despliegue/PRUEBA_AWS.md`.

## Cierre

“Con este avance ya podemos demostrar preparación de datos, generación controlada, entrenamiento y una aplicación que ejecuta el modelo. El siguiente objetivo científico es comprobar la utilidad de las referencias y la generalización con fuentes revisadas y manipulaciones ajenas a las usadas para entrenar.”
