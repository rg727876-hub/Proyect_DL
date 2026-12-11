# Análisis de intervenciones audiovisuales con referencias personales

## Problema y propósito

Un video de una figura pública puede circular acompañado de imágenes o voces alteradas. Su apariencia resulta familiar y eso puede facilitar que se comparta sin comprobar la fuente. El proyecto estudia si combinar el rostro, el movimiento de la boca, el audio y referencias independientes ayuda a reconocer intervenciones audiovisuales. La adecuación local consiste en trabajar con grabaciones asociadas a figuras públicas peruanas y conservar la procedencia de cada muestra.

El objetivo experimental es distinguir cuatro condiciones documentadas: una base sin intervención añadida, intercambio facial neuronal, doblaje sintético y ambas intervenciones. La etiqueta de una base no demuestra que su grabación original sea auténtica. Esta distinción es necesaria porque la revisión de las fuentes y referencias todavía no ha terminado.

## Entradas y temporalidad

| Entrada | Representación por muestra | Uso |
|---|---|---|
| Rostro del video | `uint8`, 16 × 3 × 96 × 96 | Aprender rasgos visuales de una secuencia de dos segundos. |
| Boca del video | `uint8`, 16 × 3 × 96 × 96 | Representar cambios de la región de los labios en los mismos instantes. |
| Audio del video | `int16`, 32 000 muestras | Representar dos segundos de audio mono a 16 kHz. |
| Foto de referencia | `uint8`, 3 × 96 × 96 | Aportar una representación visual de referencia. |
| Voz de referencia | `int16`, 48 000 muestras | Aportar hasta tres segundos de una grabación independiente, con relleno cuando falta duración. |

En un lote de entrenamiento se antepone la dimensión B, que indica cuántas muestras se procesan juntas. Las tres componentes de las imágenes son los canales rojo, verde y azul. Dentro del modelo, las imágenes y el audio se convierten a valores de punto flotante para realizar los cálculos.

Se extraen 16 imágenes distribuidas a lo largo de cada ventana de dos segundos: el intervalo nominal entre puntos de muestreo es 0,125 segundos. El procesamiento conserva su orden. La implementación actual del repositorio utiliza un Transformer temporal; no contiene una GRU ni un procedimiento Teacher–Student. Esas alternativas se discutieron como propuestas y no deben presentarse como componentes ya implementados.

## Datos y protocolo

La base contiene 3 921 clips candidatos y referencias para 75 IDs candidatos. El inventario se divide en 53 IDs de entrenamiento, 11 de validación y 11 reservados para prueba. La auditoría técnica conserva 36 exclusiones de encuadre y no activa estos clips para el experimento. Las 75 referencias tienen comprobaciones técnicas vigentes, pero no hay revisiones humanas importadas que certifiquen su identidad o autenticidad.

La auditoría integral vuelve a comprobar la existencia de los archivos, las huellas SHA-256, la vigencia de las revisiones técnicas, los duplicados exactos y los cruces de IDs o videos fuente entre particiones. Una separación correcta por ID declarado no descarta que una referencia esté asignada a la persona equivocada; las alertas documentales y de referencia siguen pendientes de comprobación.

La ampliación selecciona hasta dos clips por candidato de entrenamiento y validación, con al menos seis segundos de separación cuando proceden del mismo video. Las referencias no pueden proceder del video usado como consulta. No se seleccionan clips de los 11 IDs de test. Cada base que supera la generación y el recorte produce las cuatro condiciones, para evitar que una clase tenga más ejemplos por construcción.

Los intercambios faciales se generan con InSwapper mediante FaceFusion. El donante y el objetivo pertenecen a la misma partición. El doblaje usa dos voces genéricas de Piper y una transcripción automática no revisada del fragmento. No se afirma que se haya clonado la voz del personaje. Se registran modelos, donantes declarados, huellas y fallos; las comprobaciones de contenido del generador permanecen activas.

Los clips se recodifican con parámetros comunes. Esto reduce algunas diferencias de formato, pero no demuestra que el modelo haya dejado de utilizar pistas del generador, del sonido o de la compresión. El conjunto sigue siendo pequeño y las cuatro variantes de una misma base están relacionadas.

## Arquitectura y entrenamiento

El detector aprende desde cero mediante codificadores convolucionales para rostro, boca y audio. El audio se transforma en una representación log-mel dentro del modelo. Las características visuales y sonoras se combinan y el módulo temporal procesa su secuencia. Las referencias se incorporan mediante representaciones adicionales. Una cabeza auxiliar predice las cuatro condiciones y un decodificador de texto aprende informes supervisados de plantilla.

Los modelos externos de generación y el detector facial de preprocesamiento no son pesos aprendidos por nuestro detector. No deben confundirse con un preentrenamiento del clasificador. La prueba de comparación desactiva las referencias y conserva los clips, la semilla, el objetivo de entrenamiento y las 50 épocas para observar su contribución.

Se guardan dos checkpoints por experimento: el de menor pérdida total de validación y el de la última época. El criterio de selección se define antes de conocer la evaluación final. Una ejecución que llega a 50 épocas no implica una mejor generalización; una pérdida de validación creciente puede mostrar sobreajuste.

## Salida de la aplicación

La demostración permite cargar un video, una foto y una voz. Extrae una ventana, comprueba que la entrada sea legible, prepara los tensores y devuelve cuatro puntuaciones y un resumen en español. También permite descargar el reporte y ejecutar cuatro entradas conocidas de validación para demostrar el funcionamiento.

El resumen mostrado se construye mediante una plantilla coherente con la clase predicha. El decodificador libre no se usa como explicación validada porque se han observado contradicciones entre su texto y la clasificación. La aplicación no determina quién aparece ni quién habla, y no convierte sus probabilidades en una certificación de autenticidad.

```mermaid
flowchart TD
  V[Video con audio] --> P[Ventana de 2 s y control de entrada]
  F[Foto de referencia] --> R[Recorte facial]
  A[Voz de referencia] --> S[Audio mono a 16 kHz]
  P --> I[16 imágenes: rostro y boca]
  P --> AU[32 000 muestras de audio]
  I --> C[Codificadores convolucionales propios]
  AU --> C
  C --> T[Módulo temporal y fusión]
  R --> T
  S --> T
  T --> Q[Cuatro puntuaciones de intervención]
  Q --> D[Resumen experimental y reporte descargable]
```

## Evaluación e interpretación

Se reportan exactitud, macro-F1, F1 por clase y matriz de confusión en validación. Las curvas muestran la evolución de la pérdida y la exactitud. Los intervalos descriptivos se obtienen remuestreando IDs candidatos completos, sin tratar sus variantes como ejemplos independientes. La comparación con y sin referencias utiliza las mismas entradas y una diferencia pareada de macro-F1.

Los dos modelos ampliados completaron 50 épocas. Los checkpoints seleccionados alcanzan macro-F1 0,6057 con referencias y 0,6291 sin referencias; la diferencia pareada es −0,0234, con intervalo descriptivo [−0,1091; 0,0552]. No se demuestra una mejora por referencias. Los [resultados completos y el diagnóstico de errores](resultados/ampliacion_peruana/README.md) conservan la evidencia. Las cifras anteriores de 32 entradas no son directamente comparables. El test permanece reservado y no hay validación concluyente frente a generadores externos.

## Uso responsable y contexto local

La utilidad prevista es apoyar una revisión académica de material audiovisual peruano y estudiar las limitaciones de un detector multimodal. Un error puede atribuir una manipulación a un video legítimo o dejar pasar una alteración. Por ello se muestran puntuaciones, alcance experimental y errores de los ejemplos, sin acusaciones sobre personas ni decisiones automáticas de identidad.

Que un video sea público no significa que exista autorización para cualquier redistribución. Los medios y pesos permanecen fuera del repositorio público. Se conserva la procedencia y debe documentarse la autorización o las condiciones de uso antes de difundir el dataset. Los clips sintéticos son material de investigación y deben identificarse como tales cuando se compartan.

La cobertura local también tiene límites: figuras públicas y grabaciones de buena calidad no representan todas las edades, acentos, condiciones de iluminación ni regiones del Perú. No se afirma equidad entre grupos demográficos que no han sido evaluados. Se propone ampliar la diversidad de grabaciones con autorización y estudiar los errores por condiciones observables, como ruido, resolución y duración.

El entrenamiento se hace en la RTX 5060 y la web permite inferencia CPU con una solicitud a la vez. Se evitan servicios GPU permanentes para una demostración breve. Los archivos cargados en la web se almacenan solo de forma temporal y se eliminan al finalizar; no se incorporan automáticamente al entrenamiento.

## Evidencias para la rúbrica

| Criterio | Evidencia que puede mostrarse | Límite que debe explicarse |
|---|---|---|
| Implementación y adaptación de redes | Modelo multimodal, entrenamiento GPU, 50 épocas, comparación sin referencias. | No hay prueba final de generalización ni implementación GRU/Teacher–Student. |
| Impacto social, local y ético | Procedencia, control de difusión, identificación de material sintético, revisión pendiente y manejo de errores. | La disponibilidad pública no equivale a permiso de redistribución; la muestra local no es representativa del país. |
| Uso de herramientas y reproducibilidad | Código versionado, semilla, hashes, historias, pruebas y ejecución de contenedor CPU en AWS, con HTTPS público comprobado. | Una semilla y una validación pequeña no bastan para resultados concluyentes. La sesión de AWS tiene apagado y no es un servicio permanente. |

El [informe Word según la estructura del grupo](Proyecto_final_G7_Deepfake_Peru.docx) incluye resultados, riesgos, guion y preguntas. La [matriz de defensa](RUBRICA_Y_DEFENSA.md), la [ficha de datos](FICHA_DATOS.md) y la [ficha del modelo](FICHA_MODELO.md) distinguen evidencias actuales y validación pendiente.

## Fuentes técnicas

- [Repositorio del proyecto](https://github.com/rg727876-hub/Proyect_DL).
- [FaceFusion 3.9.2](https://github.com/facefusion/facefusion/tree/3.9.2), utilizado para generar variantes; se conserva su versión y comprobaciones.
- [InsightFace: política de modelos e InSwapper](https://github.com/deepinsight/insightface#license). La licencia del código no equivale a una autorización general sobre todos los pesos; el repositorio indica restricciones de investigación no comercial y condiciones particulares para InSwapper.
- [Voz Piper davefx](https://huggingface.co/rhasspy/piper-voices/tree/main/es/es_ES/davefx/medium) y [ficha de ald](https://huggingface.co/rhasspy/piper-voices/blob/main/es/es_MX/ald/medium/MODEL_CARD). Las fichas documentan las voces genéricas y sus datos de origen.
- [Whisper](https://github.com/openai/whisper) y [faster-whisper](https://github.com/SYSTRAN/faster-whisper), utilizados para transcripciones automáticas de apoyo a la generación.
- [YuNet de OpenCV](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), utilizado para detección y recorte, sin verificar identidades en la web.
- [Carga de archivos en FastAPI](https://fastapi.tiangolo.com/tutorial/request-files/), base de la API de demostración.
