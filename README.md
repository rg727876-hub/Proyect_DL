# Detección explicable de deepfakes audiovisuales (Grupo 7, Deep Learning)

Red propia que analiza un segmento de 2 s de video de una figura pública peruana, junto con una
foto y 3 s de voz auténticos de esa persona, y redacta en español un informe de autenticidad:
si el rostro fue manipulado, si la voz fue cambiada, si los labios coinciden con el audio y una
conclusión.

Todo el modelo, el preentrenamiento y los falsos de entrenamiento son código propio del grupo.

## Estructura

| Carpeta | Qué contiene |
|---|---|
| `recopilacion/` | Construcción del dataset: descarga de videos públicos, filtrado de ventanas, referencias, partición por persona y EDA |
| `entrenamiento/` | Kit de entrenamiento: falsos propios, informes, preparación de entradas, preentrenamiento, 6 estrategias, evaluación y comparación |
| `docs/` | Propuesta del proyecto y guía de defensa |

## Para entrenar (compañero con GPU)

```bash
git clone https://github.com/rg727876-hub/Proyect_DL.git
cd Proyect_DL/entrenamiento
```

Luego sigue `entrenamiento/README.md`: preparar el entorno, descargar `dataset_v3.zip` desde
Drive y correr los pasos 00 a 06.

**Dataset (Google Drive):** [ENLACE PENDIENTE]

## Qué no está en el repositorio

Videos, clips, audios, falsos generados, pesos entrenados y modelos `.onnx`. El dataset se
descarga aparte desde Drive y los modelos de recorte de rostro se descargan solos la primera vez.

## Ética

Solo figuras públicas y uso académico. Los falsos se generan únicamente para entrenar y evaluar
el detector y no se publican.
