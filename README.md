# Detección de deepfakes audiovisuales — Grupo 7

Proyecto local basado en [rg727876-hub/Proyect_DL](https://github.com/rg727876-hub/Proyect_DL), con las correcciones realizadas durante la revisión. El modelo recibe video, audio y referencias personales para producir un informe en español y una clasificación auxiliar.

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

### Resultado del lote neuronal: 50 épocas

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
