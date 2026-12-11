# Evidencias para la exposición final

Informe principal: [Word actualizado](Proyecto_final_G7_Deepfake_Peru.docx), construido con la portada y los seis apartados de `PROYECTO_g7.docx.docx`. [Texto del informe](INFORME_ESTRUCTURA_G7.md). No se garantiza una calificación: la rúbrica exige evidencias y juicio crítico.

## Arquitectura y rendimiento, 10 puntos

Mostrar `entrenamiento/modelo.py`, la corrección de fusión y la prueba `entrenamiento/verificar_fusion_clasificador.py`. Diferenciar CNN de imagen, CNN sobre log-mel y Transformer temporal; explicar por qué una secuencia ordenada exige temporalidad. No presentar GRU, Teacher–Student ni transferencia como ejecutados.

Presentar configuración, épocas, criterio de selección, curva y las dos matrices. Mostrar los checkpoints seleccionados y los últimos sin confundirlos. La comparación con referencias alcanza macro-F1 0,6057 y la comparación sin referencias 0,6291; no se demuestra beneficio de las referencias. [Nuevo análisis reproducible](../entrenamiento/analizar_errores_validacion.py): métricas por clase, por ID candidato y modalidad, Brier y ECE descriptivos; valida concordancia con las predicciones guardadas. No cambia pesos ni usa test.

Pendiente para una afirmación más sólida: varias semillas, fuentes verificadas, evaluación independiente con el protocolo congelado y distintos generadores. No se realizó una búsqueda exhaustiva de hiperparámetros. Documentar esa limitación en lugar de atribuir una optimización no ejecutada.

## Impacto social y ético, 5 puntos

Utilizar [ficha del modelo](FICHA_MODELO.md), [ficha de datos](FICHA_DATOS.md) y el cuadro de riesgos del informe. Conectar el contexto peruano con utilidad y daño posible. Explicar cómo un falso señalamiento afecta la reputación y por qué el ejemplo base de Andrés Wiese es un error relevante.

Medidas comprobadas: datos y pesos fuera de Git, etiquetas experimentales, limpieza temporal en pruebas de carga, clave en API, HTTPS público y origen restringido. No publicar claves en el repositorio. No afirmar permisos, identidad, equidad demográfica ni autenticidad que no estén documentados. Las 34 fichas con alertas y las aprobaciones humanas continúan pendientes; una comprobación técnica no es consentimiento ni verificación de identidad.

La sostenibilidad se aborda limitando recursos de la demostración y apagando EC2 automáticamente. No se midieron consumo energético ni huella de carbono: no afirmar reducciones cuantificadas.

## Herramientas y reproducibilidad, 5 puntos

Mostrar el notebook, configuración YAML, historiales completos, versiones, huellas y resultados agregados. La semilla no garantiza igualdad entre todos los entornos. Para repetir entrenamiento hacen falta las entradas y pesos entregados por separado.

Comprobaciones de esta revisión: diez pruebas web con pesos reales y una prueba de gradientes/fusión aprobadas. La publicación AWS tiene comprobantes locales de HTTP 200/401/422 y la inferencia CPU sintética se probó en el contenedor. Los comprobantes son evidencias de ejecución, no métricas científicas.

### Recalcular el diagnóstico de errores

Desde la raíz, con los archivos locales del experimento disponibles:

```powershell
.venv\Scripts\python.exe entrenamiento/analizar_errores_validacion.py --con recopilacion/data/deepfakes_neuronales/lote_PERU_PROVISIONAL_20261211_022342/fusion_referencias_corregida/evaluacion_val_neuronal.json --sin recopilacion/data/deepfakes_neuronales/lote_PERU_PROVISIONAL_20261211_022342/fusion_referencias_corregida/ablacion_sin_referencias/evaluacion_val_neuronal.json --salida docs/resultados/ampliacion_peruana
```

El programa rechaza evaluaciones que no sean val o que declaren uso de test. Los resultados públicos agregados no requieren distribuir los medios ni publicar identidades inferidas.

## Orden de la demostración

1. Mostrar la portada y seis apartados del informe.
2. Explicar los 404 train, 88 val, cuatro condiciones y separación del test.
3. Mostrar configuración, 50 épocas, checkpoint seleccionado y ablación.
4. Presentar matrices, el error de la base y el intervalo de la comparación.
5. Abrir la aplicación, usar las mismas referencias y cambiar solo el video base por el doblado. Descargar ambos reportes.
6. Explicar uso responsable, limitaciones y siguientes experimentos. Si AWS está apagado, usar la app local y decirlo expresamente.

## Cierre de validación pendiente

Registrar evidencia y responsable de revisión de fuentes y referencias; documentar condiciones de uso; fijar un protocolo con varias semillas sin consultar test; congelar configuración y pesos; ejecutar la prueba final una sola vez. No reutilizar el test para elegir arquitectura, umbral o ejemplos de exhibición. La exposición puede defender un piloto funcional y sus hallazgos, pero no un detector general ya validado.

## Capturas incorporadas al Word

Se añadieron cinco imágenes de fragmentos reales, con archivo, líneas y explicación. La procedencia está en `docs/capturas_codigo/procedencia.json`.

| Captura | Evidencia para la rúbrica |
|---|---|
| Preparación de rostro y boca | Arquitectura: formación de entradas y controles. |
| CNN, fusión y Transformer | Arquitectura: componentes implementados y adaptación. |
| Bucle de entrenamiento | Herramientas: pérdida, gradientes y optimización con PyTorch. |
| Selección del checkpoint | Validación: selección por pérdida val y conservación del mejor modelo. |
| Inferencia y softmax | Herramientas: tipos, dimensiones, ejecución sin gradientes y puntuaciones. |

El criterio ético se desarrolla en el cuadro de riesgos, con medidas comprobadas y revisión humana pendiente; las capturas no sustituyen ese análisis.
