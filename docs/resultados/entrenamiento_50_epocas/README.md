# Entrenamiento neuronal local de 50 épocas

Se entrenó desde cero la arquitectura del repositorio en una NVIDIA RTX 5060, con lote de 4 y parada anticipada desactivada. Las 50 épocas se completaron. La ejecución anterior de cinco épocas se conservó por separado.

## Datos utilizados

El experimento utilizó 38 clips base del dataset peruano provisional, con cuatro versiones por clip: sin intervención añadida, intercambio facial neuronal, doblaje neuronal y ambas intervenciones. Se obtuvieron 120 ejemplos de train y 32 de val. Dos de los 40 clips inicialmente seleccionados se excluyeron porque la transcripción automática no produjo texto útil. Test no se utilizó.

El intercambio facial se generó con InSwapper 128 mediante FaceFusion. El doblaje se generó con Piper a partir de una transcripción automática; utiliza una voz genérica y no clona a los participantes. El protocolo y los generadores están descritos en [Dataset neuronal local](../../DATASET_NEURONAL_LOCAL.md).

Una base sin intervención añadida no equivale a un video auténtico certificado. Las identidades, los hablantes y la autenticidad de las fuentes siguen pendientes de revisión. Las etiquetas de este experimento describen las modificaciones añadidas.

## Resultados de validación

| Pesos | Época | Exactitud de intervenciones | Macro-F1 |
|---|---:|---:|---:|
| Seleccionados por menor pérdida de validación | 30 | 56,25% | 0,560 |
| Última época solicitada | 50 | 68,75% | 0,683 |

La menor pérdida no implica necesariamente mayor exactitud: las predicciones equivocadas con alta confianza penalizan más la pérdida. La curva de entrenamiento siguió bajando mientras la de validación aumentó al final, lo que indica sobreajuste. Estos resultados se limitan a 32 ejemplos de validación y a los generadores utilizados.

![Curvas de las 50 épocas](curvas_50_epocas.png)

## Evidencia incluida

- [Historial de las 50 épocas](historial.csv).
- [Evaluación del modelo seleccionado por pérdida](evaluacion_mejor.json).
- [Evaluación de la época 50](evaluacion_ultimo.json).
- [Configuración del experimento](config.yaml).

Los JSON incluyen las matrices de confusión. Sus filas son las clases registradas y sus columnas las predichas, en el orden indicado en cada archivo.

## Reproducir el entrenamiento

Primero deben estar generados los informes y tensores del lote local, siguiendo la guía del dataset neuronal. No se incluyen en Git. La configuración publicada apunta a la estructura del lote de referencia; ajusta esas rutas si tu carpeta de generación tiene otra fecha.

Desde la raíz del proyecto:

```powershell
& .\.venv\Scripts\python.exe -u entrenamiento/04_entrenar.py --estrategia desde_cero --config docs/resultados/entrenamiento_50_epocas/config.yaml --epocas 50 --exigir-cuda --sin-parada-anticipada
```

El entrenador conserva `mejor.pt`, elegido por pérdida total de validación, y `ultimo.pt`, de la época final. Los pesos, los medios y el entorno no forman parte del repositorio. La reproducción puede variar con las versiones de las bibliotecas y la plataforma; la semilla del experimento es 42.
