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

Se añadieron 53 candidatos para completar el mínimo técnico de las ocho personas de evaluación. De los 3.921 candidatos, 3.885 superan los controles técnicos; 36 encuadres heredados quedan excluidos de la exportación. Continúan pendientes 34 referencias con alertas y la revisión de identidades, hablantes y etiquetas. No se ha exportado una base aprobada ni se ha entrenado un detector con estos datos pendientes.

Para revisar, abre primero **`REVISAR_DATOS.html`** en esta carpeta.

Paneles y estado:

- Referencias: `recopilacion/data/revision_referencias/revisar_referencias.html`.
- Todos los clips: `recopilacion/data/preparacion_75/revision_completa_clips.html`.
- Estado actual: `recopilacion/data/preparacion_75/estado_para_entrenar.json`.

## Flujo de entrenamiento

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

El primer entrenamiento es un piloto. La configuración permite hasta 30 épocas, con parada anticipada. Las otras estrategias y la evaluación se describen en `entrenamiento/README.md`. La comparación se hace con validación; prueba se reserva para la evaluación final.

## RTX 5060

Se configuró un lote de 4, 16 imágenes por ventana y recortes de 96 × 96. La tarjeta de esta PC tiene 8 GB de VRAM. La prueba sintética informa del uso de memoria; el consumo real también depende del resto de aplicaciones abiertas y de la longitud de los informes.

La arquitectura conservada del repositorio es CNN + Transformer temporal + decodificador de texto. Esta copia no implementa GRU ni Teacher–Student. Las descripciones proceden de etiquetas y modificaciones documentadas; no son una prueba forense concluyente.

## Alcance de esta copia

Se conservaron código necesario, clips candidatos, referencias, contextos de revisión y metadatos. Se omitieron ZIP, entrevistas completas de la recopilación anterior, respaldos, versiones de listas anteriores, cachés del proyecto y modelos entrenados antiguos. Los enlaces a las fuentes siguen en los metadatos; para recortar más material harán falta nuevas descargas o las grabaciones guardadas en la carpeta anterior.

Los datos, el entorno y los pesos están excluidos de Git. Esta reorganización no publica archivos en GitHub ni distribuye material audiovisual.

## Última validación de datos

El detalle actual está en `reports/VALIDACION_DATOS.txt`. Se comprobaron los encuadres de los 3.093 clips heredados y se aplicaron 36 exclusiones técnicas. El paquete exportado incluye hashes de manifiesto, revisiones, referencias y videos; el importador rechaza archivos modificados. Pasaron 18 pruebas con fixtures sintéticas. Los exportadores heredados no activan candidatos de esta ampliación como reales.

Las nuevas fuentes descargadas para completar cobertura están en `recopilacion/data/raw/`. Se conservaron fuera del protocolo seis muestras de una fuente sin contexto de entrevista acreditado. El VAD detecta habla estimada, pero no certifica quién habla ni distingue siempre el canto del habla; esto se revisa antes de aceptar una muestra.
