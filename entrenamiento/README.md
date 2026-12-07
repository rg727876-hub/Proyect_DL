# Entrenamiento local con la RTX 5060

La entrada recomendada es `../notebooks/01_entrenamiento_local.ipynb`, con el kernel `C:\DEEPLEARNINGOFICIAL\.venv\Scripts\python.exe`. Todos los scripts usan rutas relativas a esta carpeta.

## Requisitos y entorno

Esta copia incluye un entorno independiente de Python 3.13, con el PyTorch CUDA ya comprobado en esta PC. No se necesita reinstalar PyTorch para abrir el notebook. La configuración inicial usa lote 4 y dos trabajadores de carga en Windows.

```powershell
& ..\.venv\Scripts\python.exe ..\verificar_gpu.py
& ..\.venv\Scripts\python.exe verificar_ejecucion.py
```

Estas pruebas usan datos sintéticos, sin actualizar pesos entrenados. El primer comando usa la configuración real del modelo en CUDA con un informe corto. El segundo comprueba carga con `spawn` de Windows y una red pequeña en CPU.

## Pipeline

1. Exportar la base aceptada desde recopilación e importarla con `00_importar_dataset_v3.py --dataset ../recopilacion/data/dataset75_validado`.
2. Ejecutar `verificar_fugas.py`.
3. Generar diez muestras con `01_generar_falsos.py --limite 10`, revisar transformaciones y etiquetas; después generar las restantes y repetir `verificar_fugas.py --hash`.
4. Crear informes con `02_construir_informes.py`.
5. Preparar entradas con `03_preparar_entradas.py --aumentos 2`. La aumentación solo se aplica a entrenamiento.
6. Ejecutar un piloto con `04_entrenar.py --estrategia desde_cero --epocas 3 --limite 200`.
7. Tras revisar resultados, entrenar con la configuración de hasta 30 épocas y parada anticipada.
8. Usar `05_evaluar.py --modelo salidas/<corrida> --split val` para comparar. Reservar `--split test` para la evaluación final, sin elegir parámetros con esos resultados.

Las entradas están en `datos/caracteristicas`; los resultados se guardan en `salidas/<corrida>/`. Las bases pendientes de recopilación no se usan directamente para entrenar.

## Comparación de estrategias

`desde_cero` entrena toda la red. Para `congelado`, `ajuste_fino`, `sin_referencias`, `sin_aumentacion` y `solo_clasificador`, primero hay que ejecutar `03b_preentrenar.py`. Después se entrena una corrida independiente por estrategia con el mismo protocolo de datos y se comparan sus resultados usando `06_comparar.py`.

## Modelo y límites

Se conserva la arquitectura del repositorio: CNN de rostro, boca y audio, Transformer temporal y decodificador de texto. No se implementó una GRU ni Teacher–Student en esta reorganización. Las probabilidades de cuatro clases son una salida auxiliar; el objetivo principal es el informe en español.

Las copias de `--simular` se rechazan al generar informes, entrenar y evaluar. El entrenamiento se detiene si faltan entradas de entrenamiento o validación. Los informes solo afirman sincronía cuando existe una anotación explícita; no deducen clonación de cualquier edición de audio.
