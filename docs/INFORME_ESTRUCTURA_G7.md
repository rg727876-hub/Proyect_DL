# Descripción del problema

Deepfake Perú estudia intervenciones de rostro y audio en grabaciones asociadas a figuras públicas peruanas. Una imagen o una voz familiar puede hacer creíble un contenido alterado. La herramienta busca aportar señales para revisar el material y comunicar sus límites, sin convertir una predicción en una acusación sobre quien aparece.

El sistema recibe un video con audio y dos referencias independientes: una fotografía y una grabación de voz. La pregunta experimental es si esas referencias mejoran el resultado frente a un modelo que analiza el mismo fragmento sin utilizarlas. Los resultados actuales no demuestran esa mejora; conservar y explicar este hallazgo forma parte del trabajo.

El objetivo general es implementar y evaluar una red multimodal que distinga cuatro intervenciones documentadas sobre una base local provisional. Los objetivos específicos son conservar la procedencia de las muestras, representar su temporalidad, entrenar y comparar ambos modelos bajo el mismo protocolo y desplegar una aplicación que permita revisar las puntuaciones y los errores.

El alcance es académico. El sistema no verifica identidades, no certifica autenticidad y no está validado como detector general de cualquier deepfake. La adecuación local se concreta en los materiales peruanos y su trazabilidad; no significa que la colección represente a toda la población del Perú. Las fuentes y referencias siguen pendientes de revisión humana.

# Variables de entrada y salida

La unidad de análisis implementada es una ventana de dos segundos con una sola persona visible y habla clara. La web analiza el inicio elegido por el usuario: no recorre automáticamente todo el video ni produce un dictamen global sobre su autenticidad. B indica el tamaño del lote; la demostración procesa una muestra por solicitud.

## Variables de entrada

| Variable | Representación almacenada | Preparación y uso |
|---|---|---|
| Rostro del video | uint8, B × 16 × 3 × 96 × 96 | Dieciséis recortes ordenados; conversión a flotante y normalización dentro de la CNN. |
| Boca del video | uint8, B × 16 × 3 × 96 × 96 | Región geométrica de boca en los mismos instantes. No se afirma seguimiento mediante puntos faciales. |
| Audio del video | int16, B × 32 000 | Dos segundos, mono a 16 kHz. Se transforma a log-mel dentro del modelo. |
| Foto de referencia | uint8, B × 3 × 96 × 96 | Una fotografía con un rostro detectable, procesada con la CNN facial compartida. |
| Voz de referencia | int16, B × 48 000 | Hasta tres segundos de grabación independiente; ajuste de longitud y relleno cuando hace falta. |

Se distribuyen 16 imágenes a lo largo de dos segundos: el intervalo nominal de muestreo es 0,125 s. Los tres canales corresponden a rojo, verde y azul. uint8 almacena valores de imagen e int16 amplitudes de audio; la red calcula en punto flotante. La implementación actual no recibe una máscara de voz como entrada adicional del clasificador.

## Variables de salida

| Salida | Tipo o formato | Interpretación |
|---|---|---|
| Cuatro puntuaciones | float32, B × 4; softmax | Suman uno. No están automáticamente calibradas para videos externos. |
| Clase y descripción | Entero de 0 a 3 y texto | La descripción es una plantilla ligada a la predicción; no una explicación causal ni texto libre validado. |
| Comparación y calidad | Reporte JSON | Resultado sin referencias, ventana elegida y cantidad de imágenes con rostro; no identifica personas. |
| Entrada insuficiente | Error descriptivo | No se predice si los medios son ilegibles o faltan rostro o audio suficientes. |

Las similitudes coseno se utilizan internamente para construir los tokens de referencia. No se publican como medidas biométricas validadas. La salida libre del decodificador tampoco se utiliza como descripción fiable del video. Estas diferencias actualizan la propuesta inicial del grupo.

# Variable a predecir

La variable objetivo es cualitativa nominal: identifica la intervención añadida por nuestro procedimiento. Los números son categorías, no una escala de gravedad. La cabeza auxiliar produce cuatro salidas y se entrena con entropía cruzada.

| Clase | Condición registrada | Qué permite afirmar |
|---|---|---|
| 0 | Sin intervención añadida | El experimento no añadió intercambio facial ni doblaje. No certifica la fuente original. |
| 1 | Intercambio facial neuronal | Se añadió un cambio de rostro y se conservó el audio de la base. |
| 2 | Doblaje sintético | Se añadió una voz genérica neuronal; no se clonó la voz del personaje. |
| 3 | Intercambio y doblaje | Se añadieron ambas intervenciones documentadas. |

La pérdida total combina aprendizaje del texto supervisado y clasificación auxiliar, con peso 0,2 para esta última. El checkpoint se selecciona por menor pérdida total de validación. No se elige por el resultado de una demostración ni se utiliza test para seleccionar el modelo.

# Datasets

El experimento actual utiliza el conjunto peruano del proyecto. FakeAVCeleb, VidTIMIT y DeepfakeTIMIT pertenecen a planteamientos o pruebas anteriores; no son la base de las nuevas métricas de este informe. Cada base local conserva fuente, intervalo y huellas SHA-256 fuera del repositorio público.

| Nivel | Cantidad y partición | Estado y limitación |
|---|---|---|
| Inventario local | 75 IDs candidatos; 3 921 clips | 3 885 pasan controles técnicos; 36 quedan excluidos. Un ID no equivale a identidad verificada. |
| Partición del inventario | 53 IDs train, 11 val y 11 test | Separación por ID declarado, videos fuente y duplicados exactos. |
| Bases del experimento | 123 bases de 64 candidatos | Hasta dos clips por candidato de train y val, sujetos a generación y recorte. |
| Ejemplos neuronales | 404 train y 88 val | Por clase: 101 train y 22 val. Las cuatro variantes de una base permanecen juntas. |
| Referencias y test | 75 revisiones técnicas vigentes; test reservado | Cero aprobaciones humanas importadas y 34 fichas con alertas pendientes. No se utilizó test. |

InSwapper añade la alteración visual y Piper genera doblajes con dos voces genéricas. Se registran el donante declarado, la voz generadora, la transcripción automática y las huellas de los archivos. Donante y objetivo se mantienen en su partición. Las referencias no deben proceder del mismo video utilizado como consulta.

Las variantes comparten su base: no son 492 observaciones independientes. Por eso los intervalos descriptivos remuestrean IDs candidatos completos. Los controles de archivos y particiones no descartan referencias atribuidas a otra persona ni duplicados semánticos. La autenticidad original tampoco se deduce de la etiqueta de intervención.

No consta una revisión humana completa de identidad, hablante y condiciones de uso. Las comprobaciones de lectura, audio o similitud no sustituyen esa evidencia. Antes de redistribuir el dataset deben documentarse las condiciones aplicables de las fuentes y los modelos externos. La disponibilidad pública no acredita permiso para cualquier redistribución.

# Diagrama de proceso

![Flujo implementado](resultados/ampliacion_peruana/diagrama_actual.png)

Figura 1. Flujo actual: preparación, codificadores propios, temporalidad, fusión con referencias y clasificación. La comparación sin referencias utiliza un segundo modelo entrenado por separado. El detector se entrena desde cero.

El Transformer integra 16 pasos ordenados; no entrega una medida validada de sincronía labios–voz. Las referencias llegan al clasificador, pero su beneficio se comprueba con la ablación. No se implementaron GRU ni Teacher–Student.

# Código

[Repositorio de Deepfake Perú](https://github.com/rg727876-hub/Proyect_DL). Código versionado y documentación; los pesos y los medios se entregan por separado.

## Organización y componentes

| Archivo | Función | Evidencia para mostrar |
|---|---|---|
| entrenamiento/03_preparar_entradas.py | Prepara rostro, boca, audio y referencias. | Tensores y controles de entrada. |
| entrenamiento/modelo.py | CNN, temporalidad, fusión y clasificación. | Conexión real de las referencias. |
| entrenamiento/04_entrenar.py | Optimiza, registra y selecciona checkpoints. | Configuración y 50 épocas. |
| entrenamiento/evaluar_lote_neuronal.py | Evalúa exclusivamente val. | Matrices, predicciones e intervalos. |
| entrenamiento/analizar_errores_validacion.py | Recalcula errores desde predicciones existentes. | Concordancia de métricas; análisis por clase, modalidad e ID. |
| aplicacion/motor.py y servidor.py | Preparación e inferencia CPU. | Carga real, autenticación y limpieza temporal. |
| notebooks/01_entrenamiento_local.ipynb | Entrada por celdas en VS Code. | Comprobación de GPU y flujo del proyecto. |
| despliegue/ | Contenedor y prueba AWS. | HTTPS, origen restringido y apagado programado. |

### Preparación de las entradas

![Preparación de rostro y boca](capturas_codigo/01_preparacion.png)

Figura 2. Fragmento de entrenamiento/03_preparar_entradas.py, líneas 70–85. La función recorre los fotogramas, detecta el rostro principal y reúne recortes de rostro y boca. Conserva qué imágenes tenían detección y devuelve los arreglos preparados. Esto no identifica a la persona.

## Arquitectura y corrección de la fusión

El detector con referencias tiene 7 039 300 parámetros entrenables. Las CNN propias representan rostro, boca y log-mel de audio. Las características se fusionan en dimensión 256; el Transformer temporal tiene dos capas y cuatro cabezas. Un decodificador de tres capas aprende texto supervisado, aunque la web muestra una plantilla para evitar presentar texto libre no validado.

![Definición de la arquitectura](capturas_codigo/02_arquitectura.png)

Figura 3. Fragmento de entrenamiento/modelo.py, líneas 136–146. Define las CNN de rostro, boca y audio, la fusión y el Transformer temporal, junto con las representaciones de referencia y la cabeza auxiliar de cuatro clases. La configuración proporciona dimensión 256, dos capas temporales y cuatro cabezas.

Se corrigió una conexión: antes las referencias llegaban al decodificador de texto, pero no directamente al clasificador. Ahora se incorporan al resumen usado por la cabeza auxiliar. Una prueba de gradientes comprueba la influencia de ambas; la ablación comprueba que el modelo sin referencias no depende de ellas.

```python
resumen = temporal.mean(1)
if self.usar_referencias and self.fusion_referencias_clasificador:
    resumen = (resumen + tokens[:, -2] + tokens[:, -1]) / 3
return tokens, self.auxiliar(resumen)
```

Fragmento de entrenamiento/modelo.py. La conexión permite investigar referencias, pero no garantiza que mejoren el resultado. Todos los pesos del detector se entrenaron desde cero. YuNet detecta rostros en el preprocesamiento y los generadores externos producen variantes; no son pesos preentrenados incorporados al detector.

## Entrenamiento y decisiones de optimización

| Configuración | Valor ejecutado | Justificación y límite |
|---|---|---|
| Ejecución | 50 épocas, semilla 42 y lote 4 | Comparación con historial completo; una sola semilla limita la conclusión. |
| Optimizador | AdamW; tasa inicial 0,0005; weight decay 0,01 | Actualización y regularización; no se realizó una búsqueda exhaustiva. |
| Tasa y gradientes | OneCycleLR; recorte de norma 1,0 | El código varía la tasa y limita gradientes grandes. No es una ablación de optimizadores. |
| Regularización y selección | Dropout 0,1; menor pérdida total val | Mejor época: 30 con referencias y 23 sin referencias. No seleccionar por apariencia de una demo. |
| Comparación | Mismos clips, semilla y 50 épocas | Evalúa el uso de referencias; el test permanece fuera del ajuste. |

![Bucle de entrenamiento](capturas_codigo/03_entrenamiento.png)

Figura 4. Fragmento de entrenamiento/04_entrenar.py, líneas 195–205. Por cada época activa el modo de entrenamiento, recorre lotes, calcula la pérdida y obtiene gradientes con backward. Limita su norma y actualiza parámetros con el optimizador. Comprobar que la pérdida sea finita permite detener una ejecución inválida.

![Selección del checkpoint](capturas_codigo/04_checkpoint.png)

Figura 5. Fragmento de entrenamiento/04_entrenar.py, líneas 217–221. Compara la pérdida seleccionada con el mejor valor registrado y guarda mejor.pt únicamente si mejora. La ejecución usa pérdida total val; completar 50 épocas no significa que el último checkpoint sea el seleccionado.

El lote permite ejecutar el entrenamiento en la RTX 5060 local. La web usa CPU y una solicitud de análisis a la vez; no necesita una GPU permanente en AWS. Una corrección de código no equivale a una mejora estadística: se documentan por separado la implementación y el rendimiento observado.

## Resultados del experimento ampliado

| Modelo y checkpoint | Exactitud val | Macro-F1 val |
|---|---|---|
| Con referencias, seleccionado | 0,6136 | 0,6057 |
| Con referencias, época 50 | 0,6023 | 0,6005 |
| Sin referencias, seleccionado | 0,6364 | 0,6291 |
| Sin referencias, época 50 | 0,6136 | 0,6126 |

La exactitud cuenta la proporción de aciertos. El macro-F1 promedia el F1 de las cuatro clases y permite comparar su desempeño. Cada clase tiene 22 ejemplos val. Estas cifras no deben mezclarse con las antiguas pruebas de 30 épocas o con otra validación de 32 entradas.

La diferencia con menos sin referencias es −0,0234; el intervalo descriptivo pareado al 95 % es [−0,1091; 0,0552]. Incluye cero: no se demuestra mejora por referencias ni una superioridad general definitiva del otro modelo con una sola ejecución. El resultado desfavorable se conserva.

![Curvas de entrenamiento](resultados/ampliacion_peruana/con_referencias_curvas.png)

Figura 6. Historial real del modelo con referencias durante 50 épocas. El checkpoint se selecciona por pérdida total val y puede ser distinto del último.

El diagnóstico con una tercera voz genérica, no usada para entrenar, alcanza macro-F1 0,5943 con referencias. Reutiliza imágenes val y la familia Piper: explora sensibilidad a otra voz, pero no es un test independiente de deepfakes externos.

## Análisis de errores y confiabilidad

![Matrices de confusión](resultados/ampliacion_peruana/matrices_actuales.png)

Figura 7. Filas: condición registrada; columnas: predicción. Clases 0 a 3 definidas en el apartado 3. Cada fila contiene 22 ejemplos.

| Clase, modelo con referencias | Precisión | Recall | F1 |
|---|---|---|---|
| 0, base | 0,714 | 0,455 | 0,556 |
| 1, intercambio | 0,600 | 0,818 | 0,692 |
| 2, doblaje | 0,611 | 0,500 | 0,550 |
| 3, ambas | 0,577 | 0,682 | 0,625 |

De las 22 bases, 12 se predicen como intercambio facial. Es un fallo importante: el modelo sugiere una intervención que el experimento no añadió. La etiqueta conocida no debe cambiarse para coincidir con la predicción. Un posible falso señalamiento exige revisión humana.

Al agrupar por presencia de doblaje, ambos modelos aciertan 88 de 88 en esta validación. Las confusiones se concentran en la intervención facial. Esto puede reflejar pistas de las voces genéricas o del generador; no demuestra detección general de voces falsas ni comprensión del contenido hablado.

El diagnóstico con referencias obtiene Brier multiclase 0,4788 y ECE de diez intervalos 0,0448. Son medidas descriptivas de 88 entradas relacionadas, ya utilizadas para selección. No se calibraron probabilidades ni se demuestra calibración en la población. Una puntuación softmax del 60 % no es certeza del 60 % sobre un video externo.

El ejemplo registrado como Andrés Wiese muestra ambos casos sin escoger únicamente aciertos: la versión doblada obtiene 56,9 % para doblaje; la base obtiene 52,0 % para intercambio y 48,0 % para base. Son pruebas locales de validación conocida, con identidad y referencias provisionales. Deben presentarse el acierto y el error.

## Impacto social, uso responsable y límites

La adecuación local permite discutir la suplantación audiovisual en el contexto peruano. El beneficio esperado es apoyar la alfabetización mediática y la revisión de contenidos. Un falso positivo puede dañar la reputación y un falso negativo puede facilitar que se comparta una alteración. Mostrar una puntuación alta no elimina esos riesgos.

| Riesgo | Medida aplicada | Trabajo pendiente |
|---|---|---|
| Falso señalamiento | Estado experimental, puntuaciones, comparación y errores visibles. | Validación independiente y revisión antes de cualquier afirmación pública. |
| Privacidad de rostro y voz | Archivos temporales, limpieza, API con clave y HTTPS de acceso. | Documentar condiciones de uso y permisos antes de redistribuir medios. |
| Referencias mal atribuidas | Se conserva el estado provisional; no se aprueba identidad automáticamente. | Revisar 34 fichas con alertas y registrar evidencia, responsable y fecha. |
| Cobertura y sesgo | Se declara que figuras públicas no representan a todo el país. | Ampliar fuentes autorizadas y evaluar condiciones de captura con muestras suficientes. |
| Uso indebido de sintéticos | Se documenta la intervención y no se presenta el audio generado como declaración real. | Mantener la identificación del material y respetar condiciones de los modelos externos. |
| Recursos y sostenibilidad | Entrenamiento local, prueba CPU y apagado de EC2 a dos horas. | Medir energía antes de afirmar ahorro ambiental y revisar recursos ociosos. |

No se han evaluado grupos demográficos ni se infieren atributos sensibles para completar ese análisis. Tampoco se afirma cumplimiento legal certificado. Las fichas de datos y modelo registran cobertura, uso previsto y restricciones de difusión. La procedencia pública no sustituye revisar los permisos aplicables.

## Reproducibilidad y despliegue

![Predicción sin actualizar los pesos](capturas_codigo/05_inferencia.png)

Figura 8. Fragmento de aplicacion/motor.py, líneas 102–113. Comprueba dimensiones y tipos, utiliza inference_mode para predecir sin calcular gradientes y convierte los logits en cuatro puntuaciones softmax. argmax elige la categoría de mayor puntuación; esa elección no verifica autenticidad.


El repositorio conserva configuración, historias, selección de bases, versiones de generadores, huellas y resultados agregados. Python, NumPy y PyTorch reciben semilla 42. No se promete reproducción bit a bit entre CPU, GPU y versiones distintas; deben conservarse el entorno y tolerancias numéricas.

En VS Code se abre C:\DEEPLEARNINGOFICIAL y notebooks/01_entrenamiento_local.ipynb, se elige .venv como kernel y se ejecutan las comprobaciones. Entrenar requiere los medios y entradas del experimento; clonar solo el código no los descarga. Los pesos se entregan por separado y se verifican con su manifiesto.

En esta revisión pasaron diez pruebas web con pesos reales y la prueba de conexión y gradientes de referencias. El nuevo análisis comprueba concordancia entre predicciones y matriz antes de generar tablas. Los archivos reproducibles principales son aplicacion/verificar_web.py, entrenamiento/verificar_fusion_clasificador.py y entrenamiento/analizar_errores_validacion.py.

[Demostración pública HTTPS](https://d2xlrvng7jaoxb.cloudfront.net/). Sesión temporal de AWS comprobada el 10 de diciembre de 2026; clave compartida por separado.

El modelo corre en un contenedor CPU en EC2 y se publica mediante CloudFront. El visitante utiliza HTTPS; el tramo CloudFront–EC2 usa HTTP por la red de AWS, con origen restringido a direcciones CloudFront y una cabecera secreta adicional. SSH solo admite la IP del operador. El contenedor usa un usuario sin privilegios y sistema de archivos de solo lectura.

Se verificaron página y salud HTTP 200, metadatos con clave HTTP 200, acceso sin clave HTTP 401 y carga incompleta HTTP 422. La cuenta conservó FREE ACTIVE. EC2 se apaga el 11 de diciembre de 2026 a las 00:52, hora de Perú. EBS y CloudFront permanecen configurados; con el servidor apagado no pueden realizarse análisis. Es una sesión de demostración, no un servicio permanente.

## Correspondencia con la rúbrica

| Criterio | Evidencia disponible | Límite que debe defenderse |
|---|---|---|
| Arquitectura y rendimiento, 10 puntos | Red multimodal, fusión corregida, 50 épocas, ablación, curvas, matrices y diagnóstico. | No se demuestra mejora por referencias ni generalización independiente. |
| Impacto social y ético, 5 puntos | Contexto peruano, fichas, riesgos, archivos temporales, advertencias y límites de difusión. | Permisos y referencias pendientes; no hay estudio demográfico ni certificación de autenticidad. |
| Herramientas y reproducibilidad, 5 puntos | PyTorch, configuración, Git, semilla, huellas, pruebas y HTTPS en AWS. | Una semilla; pesos y medios externos a Git; sin garantía bit a bit. |

La documentación permite defender las evidencias, pero no garantiza una nota. Para cerrar la validación científica faltan revisión humana de fuentes y referencias, permisos documentados, varias semillas y test reservado con protocolo congelado. Esos trabajos no se sustituyen por aprobaciones automáticas ni por aumentar épocas sobre los mismos datos.

# Despliegue y pruebas

El sistema se desplegó en Amazon EC2, región us-east-2, con Ubuntu Server 24.04 y una instancia CPU c7i-flex.large de dos vCPU y 4 GiB de memoria. Docker ejecuta la aplicación con los modelos exportados con y sin referencias. El entrenamiento se mantiene en la RTX 5060 local; el servidor ejecuta inferencia, sin volver a entrenar con los archivos del visitante.

CloudFront ofrece el enlace público HTTPS para que el profesor y los compañeros accedan desde otras computadoras. Nginx recibe únicamente tráfico autorizado del origen y lo dirige al modelo en localhost. La API conserva la clave de demostración y SSH continúa restringido a la IP del operador. Los pesos se verifican con huellas SHA-256 y el dataset completo no se publica en el servidor.

[Enlace público de Deepfake Perú](https://d2xlrvng7jaoxb.cloudfront.net/). La clave se comparte por separado para evitar incluir una credencial en el informe o en GitHub.

## Evidencias visuales del despliegue

![Aplicación pública](capturas_despliegue/01_web_publica.jpg)

Figura 9. Captura real de la aplicación servida mediante el enlace HTTPS de CloudFront. Se observan las tres entradas y el aviso de versión experimental. La imagen documenta la interfaz pública; no demuestra por sí sola exactitud del modelo.

![EC2 y CloudFront](capturas_despliegue/02_ec2_cloudfront.png)

Figura 10. Captura real de la consulta en AWS CloudShell: instancia EC2 en estado running, tipo c7i-flex.large, y distribución CloudFront en estado Deployed con redirección a HTTPS. Se recortó únicamente el área de resultados para excluir la cabecera de cuenta y pestañas ajenas al proyecto. Comprobación del 10 de diciembre de 2026.

## Cómo probar la aplicación

1. Abrir el enlace público, pegar la clave en “Clave de acceso” y pulsar “Entrar”. No se necesita instalar Python ni abrir un túnel SSH en la computadora del visitante.

2. Seleccionar 01_VIDEO_BASE.mp4 de la carpeta Prueba_Deepfake_Peru_Andres_Wiese_Base, ubicada en Descargas. En otra PC deben copiarse primero los tres archivos de prueba.

3. Cargar 02_FOTO_REFERENCIA.jpg y 03_VOZ_REFERENCIA.wav de esa carpeta. Mantener “Comenzar en el segundo” en 0 y pulsar “Analizar video”.

4. Revisar la clase, las cuatro puntuaciones, el resumen, la calidad de entrada y la comparación sin referencias. Descargar el reporte JSON para conservar la evidencia.

5. Cambiar únicamente el video por 01_VIDEO_PRUEBA.mp4 de la carpeta Prueba_Deepfake_Peru_Andres_Wiese. Conservar foto, voz y segundo inicial. Repetir el análisis y descargar el segundo reporte.

6. Comparar ambos resultados con las intervenciones registradas: la primera versión no tiene intervención añadida por el experimento y la segunda tiene doblaje sintético genérico. No modificar estas etiquetas para hacerlas coincidir con la predicción.

Los ejemplos pertenecen a validación conocida y el nombre corresponde al candidato registrado en el dataset. No constituyen una prueba independiente ni certifican identidad. En la comprobación local, la base fue confundida con intercambio facial, con 52,0 %, mientras el doblaje se clasificó como doblaje sintético, con 56,9 %. La demostración debe mostrar el error y el acierto.

## Pruebas realizadas y evidencia

| Comprobación | Resultado verificado | Qué demuestra |
|---|---|---|
| Página y salud del servidor | HTTP 200 | La aplicación responde desde el enlace HTTPS público. |
| Metadatos con clave | HTTP 200 | El modelo seleccionado está cargado y la comparación está disponible. |
| API sin clave | HTTP 401 | El análisis exige autenticación de demostración. |
| Carga sin los archivos obligatorios | HTTP 422 | Las entradas incompletas se rechazan con un error. |
| Inferencia CPU dentro del contenedor | Cuatro puntuaciones finitas, suma uno | Ambos modelos ejecutan el cálculo con entradas sintéticas; no mide exactitud. |
| Diez pruebas web locales con pesos reales | Aprobadas | Incluyen carga, limpieza temporal y controles de solicitudes. |
| Prueba de gradientes y ablación | Aprobada | Las referencias llegan al clasificador corregido y se omiten en la comparación. |

Las comprobaciones de despliegue demuestran ejecución y controles de la aplicación. Las métricas científicas proceden de las 88 muestras de validación y no de que una página responda correctamente. Los reportes y registros privados conservan la evidencia sin publicar claves ni medios del visitante.

## Disponibilidad de la sesión

La cuenta permaneció en el plan gratuito activo, utilizando créditos disponibles. La sesión mantiene el apagado automático de EC2 el 11 de diciembre de 2026 a las 00:52, hora de Perú. El enlace deja de permitir análisis al apagarse el servidor. EBS y CloudFront permanecen configurados; no se presenta esta prueba como un servicio permanente.

# Anexo A. Guion de exposición y demostración

Duración orientativa: ocho a diez minutos. La exposición sigue los seis apartados del informe. La demostración muestra ejecución; la evaluación se sustenta en las métricas completas, no en un solo caso.

### Problema y propuesta, un minuto

“Nuestro proyecto analiza intervenciones audiovisuales en un conjunto peruano. Recibe un video, una foto y una voz de referencia. Buscamos comprobar si esas referencias mejoran el resultado frente a un modelo que solo utiliza el fragmento audiovisual.”

### Entradas y temporalidad, un minuto

“Procesamos dos segundos con 16 imágenes ordenadas del rostro y la boca. El audio contiene 32 000 muestras y la referencia de voz hasta 48 000. Las CNN representan las modalidades y el módulo temporal integra la secuencia. No identificamos a la persona ni certificamos autenticidad.”

### Datos y entrenamiento, dos minutos

“El inventario contiene 75 candidatos. El experimento utiliza 404 ejemplos train y 88 val, equilibrados en cuatro condiciones. El test permanece reservado. Entrenamos dos modelos desde cero durante 50 épocas y seleccionamos por menor pérdida total de validación. Las referencias todavía requieren revisión humana.”

### Resultados, dos minutos

“Con referencias obtuvimos macro-F1 0,606 y sin referencias 0,629. No demostramos una mejora por añadirlas. Encontramos errores importantes en la intervención facial; por eso mostramos las matrices y un caso donde la versión base se clasifica incorrectamente. Este resultado orienta el siguiente trabajo, sin ocultar el fallo.”

### Demostración, dos minutos

Abrir la web e introducir la clave. Cargar el video base de Andrés Wiese con la foto y voz de su carpeta en Descargas, inicio 0. Analizar y guardar el reporte. Cambiar solamente el video por la versión doblada y repetir. Mostrar ambas distribuciones, la comparación sin referencias y las intervenciones registradas. Aclarar que son ejemplos conocidos de validación y que el nombre corresponde al candidato registrado, no a una identidad certificada.

Si la sesión AWS terminó, utilizar la aplicación local o reportes guardados, indicando su fecha. No presentar capturas como ejecución en vivo. Para enseñar el entrenamiento, abrir el notebook, la configuración y el historial de 50 épocas sin iniciar otro entrenamiento innecesario durante la exposición.

### Cierre, un minuto

“Implementamos preparación de datos, generación documentada, entrenamiento, evaluación y una aplicación desplegada. El siguiente paso es revisar fuentes y referencias y evaluar material independiente con varios generadores. Nuestro sistema es una demostración de investigación y sus predicciones necesitan revisión.”

### Preguntas del profesor y respuestas sugeridas

¿Por qué es multimodal? Combina señales visuales y sonoras. Las referencias son entradas adicionales cuyo aporte se mide con una comparación controlada.

¿Por qué es un proyecto semestral? Integra trazabilidad, preparación temporal, generación, arquitectura, entrenamiento, evaluación, ablación y despliegue. La complejidad está en comprobar el flujo y sus límites, no solo en aumentar el número de entradas.

¿Por qué conservar referencias si no mejoran? Son la hipótesis investigada. El resultado se conserva; posibles causas son el conjunto pequeño, las referencias provisionales y la fusión. Deben estudiarse, no presentarse como causas demostradas.

¿Aplicaron transferencia o Teacher–Student? No en estos modelos. Se entrenaron desde cero; las propuestas o componentes disponibles no deben confundirse con experimentos ejecutados.

¿El Transformer demuestra sincronización de labios? No. Integra la secuencia audiovisual, pero validar sincronía exige un objetivo y protocolo específicos.

¿Por qué la base de Andrés Wiese sale como alterada? Es una predicción incorrecta frente a la intervención registrada. Las puntuaciones están próximas. No debemos convertirla en acusación ni cambiar la etiqueta para ocultarla.

¿La descripción es generada libremente? La web usa una plantilla ligada a la clase estimada. El decodificador libre no está validado como descripción fiable y no se presenta como tal.

¿Con 100 % en audio ya funciona perfectamente? No. Es una agrupación de clases en 88 ejemplos controlados con voces genéricas específicas. Puede reflejar pistas del generador y no prueba detección de otras voces falsas.

¿Qué significa macro-F1 0,606? Es el promedio del F1 de las cuatro clases; combina precisión y recuperación. No es una probabilidad de autenticidad ni debe llamarse “60,6 % de certeza”.

¿Qué falta para un resultado más sólido? Referencias y permisos revisados, varias semillas, mejor cobertura y test reservado con pesos y protocolo congelados; además, fuentes y generadores no vistos.

¿Por qué no basta una puntuación del 60 %? Softmax representa la distribución del modelo, no certeza calibrada sobre un video externo. Deben revisarse la fuente, el contexto y evidencia adicional.

# Anexo B. Fuentes y evidencias

Las cifras del proyecto proceden del experimento ampliado. Los artículos respaldan métodos de arquitectura y documentación, no acreditan el rendimiento del detector. Las versiones y huellas de los generadores se conservan en los archivos del experimento.

[Repositorio del proyecto](https://github.com/rg727876-hub/Proyect_DL). Código, historial y documentación.

[Resultados ampliados](https://github.com/rg727876-hub/Proyect_DL/tree/main/docs/resultados/ampliacion_peruana). Historias, configuración, matrices, intervalos y diagnóstico de errores.

[Vaswani et al. (2017), Attention Is All You Need](https://arxiv.org/abs/1706.03762). Referencia del Transformer; no demuestra por sí misma sincronía audiovisual ni mejora en este proyecto.

[Mitchell et al. (2019), Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993). Orienta la ficha del modelo: uso previsto, evaluación y limitaciones.

[Gebru et al., Datasheets for Datasets](https://arxiv.org/abs/1803.09010). Orienta la ficha de datos y su procedencia; no sustituye revisar fuentes y permisos.

[PyTorch, Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html). Controles de aleatoriedad y límites de reproducción entre entornos.

[InsightFace, condiciones de código y modelos](https://github.com/deepinsight/insightface#license). Las condiciones de los pesos externos deben comprobarse separadamente de la licencia del código.

[FaceFusion 3.9.2](https://github.com/facefusion/facefusion/tree/3.9.2). Herramienta utilizada para generar variantes, no el detector entrenado del proyecto.

[Piper, ficha de la voz ald](https://huggingface.co/rhasspy/piper-voices/blob/main/es/es_MX/ald/medium/MODEL_CARD). Una de las voces genéricas utilizadas para el doblaje.

[FastAPI, archivos de entrada](https://fastapi.tiangolo.com/tutorial/request-files/). Referencia de la API de carga de la demostración.

[AWS, políticas de solicitudes de CloudFront](https://docs.aws.amazon.com/AmazonCloudFront/latest/DeveloperGuide/using-managed-origin-request-policies.html). Configuración del reenvío de solicitudes y autorización.

Evidencias adicionales del repositorio: docs/FICHA_MODELO.md, docs/FICHA_DATOS.md, docs/RUBRICA_Y_DEFENSA.md y despliegue/PRUEBA_AWS.md. Las claves, medios y comprobantes privados permanecen fuera de Git. Documento actualizado con las evidencias disponibles el 10 de diciembre de 2026.
