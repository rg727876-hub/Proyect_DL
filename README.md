# Deepfake Perú — G7

Proyecto local basado en [rg727876-hub/Proyect_DL](https://github.com/rg727876-hub/Proyect_DL), con las correcciones realizadas durante la revisión. El modelo recibe video, audio y referencias personales para producir un informe en español y una clasificación auxiliar.

## Demostración y entrega final

La aplicación recibe un video, una fotografía y una voz de referencia. Devuelve las cuatro puntuaciones y un resumen experimental en español, con reporte descargable. La descripción visible es una plantilla de la predicción; la generación libre de texto todavía no está validada.

En esta copia, con el modelo ya exportado:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements/web.txt
.\aplicacion\iniciar.ps1
```

Abrir `http://127.0.0.1:8765`. Si la aplicación ya está ejecutándose, basta con abrir la página. La ejecución web usa CPU y no inicia otro entrenamiento en la GPU.

- [Descripción técnica, datos, entradas, salidas y correspondencia con la rúbrica](docs/PROYECTO_FINAL.md).
- [Guion y preguntas para la demostración](docs/GUION_DEMOSTRACION.md).
- [Preparación del servidor y AWS](despliegue/README.md).
- [Informe Word para la exposición, con la estructura del grupo](docs/Proyecto_final_G7_Deepfake_Peru.docx).
- [Matriz de evidencias para la rúbrica y validación pendiente](docs/RUBRICA_Y_DEFENSA.md), [ficha del modelo](docs/FICHA_MODELO.md) y [ficha de datos](docs/FICHA_DATOS.md).
- La ampliación y la comparación con/sin referencias completaron 50 épocas. Los resultados están en `docs/resultados/ampliacion_peruana/`; el estado privado y los comprobantes permanecen en `reports/`.

En otra computadora hay que clonar el repositorio, crear el entorno y disponer de una carpeta de modelo exportada. Los pesos y el dataset se entregan por separado; no están incluidos en Git. `MODELO_DIR` permite indicar la carpeta del modelo, que debe contener `modelo.pt`, `config_modelo.json`, `vocabulario.json`, `sha256.json` y el detector de recorte.

## Abrir en VS Code

1. Abre **Archivo → Abrir carpeta → `C:\DEEPLEARNINGOFICIAL`**.
2. Abre `notebooks/01_entrenamiento_local.ipynb`.
3. En **Select Kernel → Python Environments**, selecciona `C:\DEEPLEARNINGOFICIAL\.venv\Scripts\python.exe`.
4. Ejecuta las celdas de comprobación en orden. El entrenamiento tiene un interruptor desactivado para evitar iniciarlo con los datos pendientes.

El entorno local incluye el PyTorch con CUDA que ya se comprobó en esta PC. La prueba `verificar_gpu.py` comprueba el modelo en la RTX 5060 con datos sintéticos, sin guardar pesos entrenados.

## Carpetas

| Carpeta | Contenido |
|---|---|
| `notebooks/` | Entrada por celdas para revisar el estado y ejecutar el flujo local. |
| `entrenamiento/` | Modelo, preparación de entradas, entrenamiento y evaluación. |
| `recopilacion/` | Revisión de referencias, etiquetas, controles y exportación del dataset aprobado. |
| `recopilacion/data/` | Clips candidatos, referencias y trazabilidad; excluidos de Git. |
| `reports/` | Comprobaciones de esta copia y del entorno. |
| `aplicacion/` | API, interfaz web, exportación de pesos y pruebas de inferencia. |
| `despliegue/` | Contenedor CPU y guía de servidor; no crea recursos por sí solo. |
| `docs/ORIGEN.txt` | Repositorio y commit usados como base. |

## Estado de los datos

Hay 75 personas candidatas y 3.921 clips. Los 21 encuadres señalados están corregidos. Los archivos pasan la comprobación de lectura y audio; esto no certifica identidad, hablante ni autenticidad.

Se añadieron 53 candidatos para completar el mínimo técnico de las ocho personas de evaluación. De los 3.921 candidatos, 3.885 superan los controles técnicos; 36 encuadres heredados quedan excluidos de la exportación. Continúan pendientes 34 referencias con alertas y la revisión de identidades, hablantes y etiquetas. No se ha exportado una base aprobada. Se entrenaron pilotos experimentales con datos provisionales, cuyos resultados no sustituyen esa revisión.

Para revisar, abre primero **`REVISAR_DATOS.html`** en esta carpeta.

La auditoría de lectura y audio se ejecuta con `python recopilacion/calidad_referencias.py`. Comprueba las tres fotos, el WAV mono a 16 kHz, su duración, volumen, saturación y presencia estimada de habla. El exportador exige que esta auditoría corresponda a los archivos actuales; una aceptación manual no anula un fallo técnico. No se utiliza este control para identificar personas.

La voz candidata de p020 se recortó de nuevo de su fuente registrada entre los segundos 86,5 y 89,5. Se conservaron respaldo, hashes e intervalo; alcanza un 97,8% de habla estimada con el VAD aislado. Esto corrige la calidad técnica, pero no confirma al hablante. `python recopilacion/auditar_documentacion_referencias.py` genera el detalle documental de las 34 fichas con alertas, sin asignar aprobaciones.

`python recopilacion/contrastar_fuentes_referencias.py` consulta los títulos y publicadores disponibles mediante oEmbed público, sin descargar videos ni cambiar las fuentes originales. Guarda un resumen local en `recopilacion/data/revision_referencias/estado_referencias.html`. Esta consulta documenta procedencia; no aprueba identidad, hablante, autenticidad o derechos de uso.

Paneles y estado:

- Referencias: `recopilacion/data/revision_referencias/revisar_referencias.html`.
- Todos los clips: `recopilacion/data/preparacion_75/revision_completa_clips.html`.
- Estado actual: `recopilacion/data/preparacion_75/estado_para_entrenar.json`.

## Flujo de entrenamiento

### Experimento ampliado y clasificador corregido

Se completaron dos modelos de **50 épocas** con 404 ejemplos de entrenamiento y 88 de validación, procedentes de 123 bases de 64 IDs candidatos. Se añadieron intercambios faciales y doblajes neuronales con dos voces genéricas. Los 11 IDs de test permanecen reservados.

La foto y la voz ahora llegan también a la cabeza de clasificación; los checkpoints anteriores solo las incorporaban directamente al texto. La prueba de conexión y gradientes se incluye en `entrenamiento/verificar_fusion_clasificador.py`.

| Checkpoint seleccionado por pérdida de validación | Exactitud | Macro-F1 |
|---|---:|---:|
| Con referencias | 0,6136 | 0,6057 |
| Sin referencias | 0,6364 | 0,6291 |

La diferencia de macro-F1 es −0,0234, con intervalo descriptivo pareado de aproximadamente [−0,1091; 0,0552]. **Este experimento no demuestra que las referencias mejoren el resultado.** Se conservan también las métricas de la última época y un diagnóstico con una tercera voz Piper no usada al entrenar.

Consulta [las historias, curvas, matrices y controles](docs/resultados/ampliacion_peruana/README.md), el [informe en Word](docs/Informe_final_Deep_Learning.docx) y el [cuaderno de resultados](notebooks/02_resultados_y_prueba.ipynb).

Los [pesos y las instrucciones de prueba](https://drive.google.com/file/d/1WTsr1jzKMGHVw5C2qD09M7XerQiyOOnn/view) se entregan por separado. Este paquete incluye los modelos con y sin referencias y la época 50 del modelo principal; no contiene medios ni tensores de entrada. Para probarlo en otra PC, sigue su `LEEME.txt` y utiliza archivos propios o autorizados.

Para una ejecución nueva completa, con los datos y generadores instalados:

```powershell
.venv\Scripts\python.exe entrenamiento/ejecutar_experimento_local.py --iniciar
```

El lanzador evita iniciar otro trabajo mientras haya generación o entrenamiento en curso. La revisión humana sigue pendiente; esta ejecución no activa una base validada.

### Piloto anterior: 120 ejemplos de entrenamiento y 32 de validación

Se completaron 50 épocas en una RTX 5060 con 120 ejemplos de entrenamiento y 32 de validación, derivados de clips del dataset peruano. El último modelo obtuvo **68,75% de exactitud** y **0,683 de macro-F1** sobre las intervenciones añadidas. Se guardaron el modelo de la época 50 y el seleccionado por menor pérdida de validación, correspondiente a la época 30. Las curvas muestran señales de sobreajuste al final.

El [resumen, historial, matrices y configuración de las 50 épocas](docs/resultados/entrenamiento_50_epocas/README.md) se incluyen en Git. Los videos, entradas preparadas y pesos se conservan por separado. Las métricas corresponden a un experimento provisional con intercambio facial y doblaje neuronales; no acreditan detección general de deepfakes ni autenticidad de las bases.

Para la siguiente etapa con tu dataset peruano, consulta [las variantes neuronales locales](docs/DATASET_NEURONAL_LOCAL.md). El generador añade intercambio facial neuronal y doblaje sintético a los clips candidatos, con trazabilidad y sin sustituirlos por FakeAVCeleb. Su estado está en `reports/LOTE_NEURONAL_ACTUAL.json`.

### Piloto experimental con candidatos provisionales

Para comprobar el aprendizaje sin aprobar las etiquetas pendientes:

```powershell
& .\.venv\Scripts\python.exe -u entrenamiento/piloto_provisional.py --aceptar-datos-provisionales --epocas 3
```

Este flujo aislado usa un clip por persona de train/val, conserva test sin utilizar y añade cuatro variantes: sin transformación añadida, pixelación visual, audio desplazado medio segundo y ambas operaciones. Entrena la arquitectura actual en CUDA desde cero. Las fuentes y referencias siguen sin verificar. Las métricas miden las operaciones controladas del piloto; no acreditan detección de deepfakes reales ni la calidad de una descripción libre. No activa el dataset aprobado.

Guarda los pesos, curvas, historial y trazabilidad bajo `entrenamiento/salidas/piloto_PROVISIONAL_*`. El estado y la carpeta de la ejecución más reciente están en `reports/PILOTO_PROVISIONAL_ACTUAL.json`. El registro en vivo está en `entrenamiento.log` dentro de esa carpeta. Ejecuta una sola instancia a la vez.

### Entrenamiento con una base revisada

Después de completar las revisiones y exportar `recopilacion/data/dataset75_validado`, desde la terminal de VS Code:

```powershell
Set-Location C:\DEEPLEARNINGOFICIAL\entrenamiento
& ..\.venv\Scripts\python.exe 00_importar_dataset_v3.py --dataset ../recopilacion/data/dataset75_validado
& ..\.venv\Scripts\python.exe verificar_fugas.py
& ..\.venv\Scripts\python.exe 01_generar_falsos.py --limite 10
```

Revisa esas variantes controladas antes de generar el resto. No continúes si las transformaciones no corresponden a sus etiquetas. Después:

```powershell
& ..\.venv\Scripts\python.exe 01_generar_falsos.py
& ..\.venv\Scripts\python.exe verificar_fugas.py --hash
& ..\.venv\Scripts\python.exe 02_construir_informes.py
& ..\.venv\Scripts\python.exe 03_preparar_entradas.py --aumentos 2
& ..\.venv\Scripts\python.exe 04_entrenar.py --estrategia desde_cero --epocas 3 --limite 200
```

El primer entrenamiento es un piloto. La configuración predeterminada usa un máximo de 30 épocas con parada anticipada. Para otra duración usa `--epocas`; `--sin-parada-anticipada` permite completar las épocas solicitadas. Las otras estrategias y la evaluación se describen en `entrenamiento/README.md`. La comparación se hace con validación; prueba se reserva para la evaluación final.

## RTX 5060

Se configuró un lote de 4, 16 imágenes por ventana y recortes de 96 × 96. La tarjeta de esta PC tiene 8 GB de VRAM. La prueba sintética informa del uso de memoria; el consumo real también depende del resto de aplicaciones abiertas y de la longitud de los informes.

La arquitectura conservada del repositorio es CNN + Transformer temporal + decodificador de texto. Esta copia no implementa GRU ni Teacher–Student. Las descripciones proceden de etiquetas y modificaciones documentadas; no son una prueba forense concluyente.

## Alcance de esta copia

Se conservaron código necesario, clips candidatos, referencias, contextos de revisión y metadatos. Se omitieron ZIP, entrevistas completas de la recopilación anterior, respaldos, versiones de listas anteriores, cachés del proyecto y modelos entrenados antiguos. Los enlaces a las fuentes siguen en los metadatos; para recortar más material harán falta nuevas descargas o las grabaciones guardadas en la carpeta anterior.

Los datos, el entorno y los pesos están excluidos de Git. El repositorio contiene el código y los resúmenes de experimentos; el material audiovisual se comparte por separado.

## Última validación de datos

El detalle actual está en `reports/VALIDACION_DATOS.txt`. Se comprobaron los encuadres de los 3.093 clips heredados y se aplicaron 36 exclusiones técnicas. El paquete exportado incluye hashes de manifiesto, revisiones, referencias y videos; el importador rechaza archivos modificados. Pasaron 22 comprobaciones del exportador e importador, siete pruebas de calidad de referencias y cuatro de reparación vocal con archivos sintéticos. Los exportadores heredados no activan candidatos de esta ampliación como reales.

Las nuevas fuentes descargadas para completar cobertura están en `recopilacion/data/raw/`. Se conservaron fuera del protocolo seis muestras de una fuente sin contexto de entrevista acreditado. El VAD detecta habla estimada, pero no certifica quién habla ni distingue siempre el canto del habla; esto se revisa antes de aceptar una muestra.

## Comprobaciones de la entrega

Pasaron 45 comprobaciones: 22 de importación/exportación, siete de calidad de referencias, cuatro de reparación vocal, una de independencia de la ablación, una de conexión real de referencias y diez de la aplicación con los pesos nuevos. La auditoría integral comprobó los 3.921 clips y las 75 referencias; la del lote verificó las 492 variantes y sus tensores.

La aplicación se comprobó con una carga completa de video, fotografía y voz, entradas inválidas, límites de carga, autenticación opcional, limpieza temporal y comparación de los dos modelos. La imagen Docker y la publicación en AWS todavía requieren verificación en el servidor; no se crearon recursos de nube.
