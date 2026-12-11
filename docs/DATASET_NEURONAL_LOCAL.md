# Variantes neuronales del dataset peruano

La base del proyecto es la recopilación local de 75 IDs candidatos. La etapa neuronal añade intercambios faciales y doblajes producidos por modelos sobre sus clips, con trazabilidad de cada operación.

## Experimento ampliado

La ampliación utiliza hasta dos clips por ID de entrenamiento y validación. Se conservaron 123 grupos completos: 404 ejemplos de entrenamiento y 88 de validación. Cuatro grupos quedaron excluidos por transcripción automática insuficiente o duración del doblaje. Los 11 IDs de test permanecen reservados.

Se emplean las voces genéricas `es_ES-davefx-medium` y `es_MX-ald-medium` para generar entrenamiento y validación. Una tercera voz, `es_ES-carlfm-x_low`, se utiliza solo en un diagnóstico adicional sobre imágenes de validación; sigue perteneciendo a la familia Piper y no constituye una evaluación independiente.

El clasificador corregido incorpora el resumen temporal y los dos tokens de referencia. Los checkpoints anteriores conservan su comportamiento mediante una opción de configuración desactivada por defecto para ellos. No se mezclan sus métricas con la comparación corregida.

Para iniciar una ejecución nueva completa desde la raíz, con el entorno y los datos ya disponibles:

```powershell
.venv\Scripts\python.exe entrenamiento/ejecutar_experimento_local.py --iniciar
```

El lanzador comprueba que no haya otra generación o entrenamiento en curso, audita la base, selecciona los clips y ejecuta dos modelos de 50 épocas, con y sin referencias. Evalúa sus checkpoints seleccionados y finales, añade el diagnóstico de voz y exporta los modelos para la web. El estado se guarda en `reports/PROYECTO_FINAL_ACTUAL.json`. El [cuaderno de resultados](../notebooks/02_resultados_y_prueba.ipynb) permite mostrar esta ejecución sin iniciarla de nuevo.

Los [resultados agregados de la ampliación](resultados/ampliacion_peruana/README.md) conservan historias, matrices, intervalos y selección de bases. Los apartados siguientes también documentan el primer lote, de menor tamaño.

## Qué se genera

| Clase | Intervención añadida al clip candidato |
|---|---|
| 0 | Sin intervención añadida; la autenticidad de la fuente sigue sin verificar. |
| 1 | Intercambio facial neuronal con una fotografía candidata de otra persona de la misma partición. |
| 2 | Sustitución del audio por un doblaje neuronal en español. |
| 3 | Intercambio facial neuronal y doblaje neuronal. |

El generador facial es InSwapper 128 ejecutado mediante [FaceFusion 3.9.2](https://github.com/facefusion/facefusion/tree/3.9.2). Se conserva su código y sus controles originales. La síntesis de voz utiliza [Piper](https://github.com/OHF-Voice/piper1-gpl) y el modelo `es_ES-davefx-medium`. Esta voz es genérica, de español de España: no clona a los participantes ni acredita un acento peruano. La adecuación local de esta etapa procede de las fuentes audiovisuales peruanas.

Whisper tiny obtiene una transcripción automática del audio base para el doblaje. Esa transcripción no fue revisada por una persona y puede contener errores. No se etiqueta como una transcripción verificada ni como prueba de sincronía labial. Las variantes usan los mismos dos segundos y una recodificación final común; esto reduce diferencias de formato, pero no garantiza que desaparezcan todos los atajos de compresión.

## Separación y alcance

El primer lote toma hasta 32 personas candidatas de train y 8 de val, con un clip por persona y cuatro versiones por clip. Las fotografías donantes pertenecen a la misma partición que el video. Los IDs candidatos, sus videos y sus derivados conservan la separación del piloto; esto no demuestra que las identidades reales estén correctamente anotadas. Test permanece sin utilizar.

Las etiquetas describen las intervenciones añadidas y registradas. Una clase 0 no certifica que el video descargado sea auténtico. No se aprueban automáticamente las 34 referencias pendientes ni se activa el paquete de datos revisados.

La comparación válida es entre variantes de este lote y sus bases. El macro-F1 de este experimento no se debe presentar como precisión frente a cualquier deepfake real ni compararse directamente con el 0,909 del piloto anterior: cambiaron las manipulaciones y las muestras.

## Reproducir en esta PC

El entorno principal debe estar configurado y los clips deben estar disponibles localmente. Para instalar los generadores en un entorno separado:

```powershell
& .\recopilacion\preparar_generadores_neuronales.ps1
```

El script descarga las herramientas y la voz; los modelos de FaceFusion y Whisper se descargan al utilizarlos. El entorno de entrenamiento no se sustituye. Los modelos, el entorno de generación y los medios quedan fuera de Git.

Para generar y entrenar un lote experimental con la selección trazable del piloto:

```powershell
& .\recopilacion\data\herramientas\venv_generacion\Scripts\python.exe -u recopilacion/generar_lote_neuronal.py --trazabilidad-piloto entrenamiento/salidas/piloto_PROVISIONAL_20261207_200217/trazabilidad.json --max-train 32 --max-val 8 --entrenar --epocas 5
```

La ruta del ejemplo corresponde al piloto de esta PC. En otra instalación debe indicarse la trazabilidad de su propia selección. El proceso no inventa selecciones ni importa decisiones de revisión.

## Archivos de salida

`reports/LOTE_NEURONAL_ACTUAL.json` indica el estado y la carpeta de ejecución. En `recopilacion/data/deepfakes_neuronales/lote_PERU_PROVISIONAL_*` quedan:

- `trazabilidad.json`: clips base, fotografías, voces, transcripciones automáticas, métodos, hashes y exclusiones.
- `clips/`: las cuatro versiones por grupo completado.
- `entradas/`: tensores preparados para el modelo.
- `informes.jsonl`: objetivos de texto que describen las intervenciones realizadas.
- `config.yaml`: configuración del entrenamiento aislado.
- `entrenamiento/`: pesos, historial y curvas generados por el entrenador del repositorio.
- `p*/facefusion.log` y `proceso.log`: registros de generación y errores.

Si un generador no completa un clip o un grupo no supera los controles de lectura, audio y recortes, se registra la exclusión. No se etiqueta una copia sin modificación como si fuera un deepfake.

## Límites que debe cubrir la siguiente evaluación

Este lote utiliza una familia de intercambio facial y una voz de síntesis. Hace falta ampliar generadores y voces, revisar las bases y los resultados, comprobar fugas por republicaciones y evaluar manipulaciones no vistas durante el entrenamiento. Un buen resultado dentro de este lote no sustituye esas comprobaciones.

FaceFusion identifica InSwapper como modelo de uso no comercial. El modelo de voz [davefx publica su ficha y procedencia](https://huggingface.co/rhasspy/piper-voices/blob/main/es/es_ES/davefx/medium/MODEL_CARD); Piper publica su licencia en su repositorio. Estas herramientas y pesos son externos; el generador neuronal no debe describirse como desarrollado desde cero por el grupo.
