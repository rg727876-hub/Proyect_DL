# Ficha del modelo Deepfake Perú

## Uso previsto

Demostración académica de intervenciones audiovisuales añadidas sobre un conjunto peruano provisional. Apoyo a revisión humana; no identifica personas, no certifica autenticidad y no debe utilizarse para acusaciones, peritajes ni decisiones sobre derechos de una persona.

## Implementación comprobada

CNN propias para rostro, boca y log-mel de audio; Transformer temporal de dos capas y cuatro cabezas, dimensión 256. La fusión corregida incorpora foto y voz a la clasificación. El detector con referencias tiene 7 039 300 parámetros y se entrenó desde cero. No se aplicaron GRU, Teacher–Student, transferencia ni congelamiento en este experimento. YuNet y los generadores externos tienen funciones distintas del entrenamiento del detector.

## Datos y selección

404 ejemplos train y 88 val; cuatro condiciones equilibradas. Las variantes comparten su base y no son observaciones independientes. Se seleccionó el checkpoint de menor pérdida total en validación: época 30 con referencias y 23 sin referencias, dentro de ejecuciones de 50 épocas y semilla 42. El test está reservado.

| Modelo seleccionado | Exactitud val | Macro-F1 val |
|---|---:|---:|
| Con referencias | 0,6136 | 0,6057 |
| Sin referencias | 0,6364 | 0,6291 |

La diferencia pareada de macro-F1 es −0,0234; intervalo descriptivo por ID [−0,1091; 0,0552]. No hay mejora demostrada por referencias. No se seleccionó un modelo usando test ni se cambió la selección para mejorar la demostración.

## Fallos y puntuaciones

El modelo con referencias confunde 12 de las 22 bases de validación con intercambio facial. La condición de doblaje se separa correctamente de la ausencia de doblaje al agrupar clases, pero solo en este conjunto controlado: puede reflejar señales de las voces genéricas o del generador. No establece sincronía de labios ni generalización a clonación de voces.

El diagnóstico de calibración es descriptivo: ECE en diez intervalos 0,0448; Brier multiclase 0,4788. No se calibraron las probabilidades. Un valor softmax de 0,60 no demuestra una probabilidad real del 60 % de manipulación en videos externos.

## Salida y despliegue

La web devuelve cuatro puntuaciones, clase estimada y descripción de plantilla; muestra la comparación sin referencias. No publica similitudes de identidad como resultados biométricos validados. Se verificaron inferencia CPU, protección por clave, limpieza de archivos en las pruebas locales y acceso público HTTPS mediante CloudFront. El apagado de EC2 limita la disponibilidad de la sesión.

## Riesgos y acciones pendientes

Revisión humana de fuentes y referencias; condiciones de uso de datos y modelos; evaluación de fuentes nuevas y varios generadores; varias semillas; análisis por condiciones de captura y cobertura de la población. No se certifica equidad demográfica. Consulte [la ficha de datos](FICHA_DATOS.md) y [la matriz de la rúbrica](RUBRICA_Y_DEFENSA.md).

Resultados: [métricas y trazabilidad](resultados/ampliacion_peruana/README.md). Estructura de reporte inspirada en [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993).
