# dataset_v3: paquete para la máquina de entrenamiento

Esta carpeta es autocontenida: se copia completa (USB o disco) a la máquina con
GPU. No hace falta el resto del proyecto ni los videos originales.

## Contenido

| Archivo / carpeta | Qué es |
|---|---|
| `clips/<split>/<persona_id>/*.mp4` | Ventanas de 2 s: 25 fps, H.264, ≤720p, audio AAC mono 16 kHz |
| `manifest.csv` | Una fila por clip: `ruta, split, persona_id, video_id, inicio_s, fin_s, etiqueta, clase, origen, ratio_habla, sim_identidad` |
| `particion.csv` / `particion_resumen.json` | Qué persona está en train, val o test, cuántas ventanas tiene y el desbalance |
| `personas.csv` | Nombre, categoría y `deepfake_reportado` de cada persona |
| `referencias/` | 3 fotos y 3 s de voz por persona, sacadas de un video que **no** está en los clips |
| `metadatos.csv` | URL, canal y fecha de acceso de cada video fuente (trazabilidad) |
| `resumen_limpieza.json`, `eda_resumen.json` | Cifras del filtrado y del EDA |
| `cargar_dataset.py` | Ejemplo de `Dataset` de PyTorch |

## Reglas que no hay que romper

1. **La partición es por persona.** Ninguna identidad aparece en dos splits. No
   mezclar ni re-particionar por clip, porque eso infla las métricas.
2. **Hoy todo es clase real (`etiqueta = 0`).** Para entrenar un detector faltan los
   falsos (`etiqueta = 1`). Tienen que generarse a partir de las personas de
   **train** para train, y de val/test para val/test. Los deepfakes reales en
   circulación (`fuentes_deepfakes.csv`) van **solo a test**.
3. Train ya tiene un tope de 300 ventanas por persona. Val y test no se recortaron.
4. Las personas con menos de 20 ventanas están solo en train.

## En la máquina con GPU

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install av pandas
python cargar_dataset.py .        # prueba: imprime nº de clips y la forma de un ejemplo
```

(Usa la URL de PyTorch que corresponda a la versión de CUDA de esa máquina;
la de arriba es para CUDA 12.4.)
