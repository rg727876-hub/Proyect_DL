# Recopilación del dataset local

Pipeline para construir el dataset de figuras públicas peruanas (sección 2 del informe).

```
personas.csv ──► scraper.py ──► data/raw/<persona>/<video>.mp4 + data/metadatos.csv
fuentes_deepfakes.csv ──► scraper.py --deepfakes ──► data/deepfakes_wild/...
scraper.py --max-por-persona 3 ──► muestra de N videos por persona
referencias.py ──► data/referencias/<persona>/ref_1..3.jpg + voz.wav, data/videos_referencia.csv
filtrar.py ──► data/ventanas.csv + data/resumen_limpieza.json (+ ventanas_diagnostico.csv)
particion.py ──► data/particion.csv (train/val/test por identidad, estratificada por deepfake_reportado)
              └─► data/ventanas_balanceadas.csv (tope de ventanas por persona en train)
eda.py ──► data/eda/resumen.json + gráficos PNG (después de particion.py)
```

## Uso

```bash
pip install -r requirements.txt          # ffmpeg viene en imageio-ffmpeg (no hace falta instalarlo)
pip install silero-vad --no-deps         # solo se usa su modelo ONNX (sin torch)
# Modelos de rostro (opencv_zoo) en data/modelos/:
#   face_detection_yunet_2023mar.onnx, face_recognition_sface_2021dec.onnx
# 1. Llenar personas.csv (nombre y consultas separadas por "|")
python scraper.py --por-consulta 5 --solo-metadatos   # ver qué encontraría, sin descargar
python scraper.py --por-consulta 5                    # descargar (máx. 720p)
python scraper.py --max-por-persona 3                 # o solo una muestra (prefiere 2-15 min)
# 2. Referencias automáticas (o poner 2-3 fotos a mano en data/referencias/<persona_id>/)
python scraper.py --exigir-nombre --por-consulta 8 --solo-metadatos   # solo títulos con el apellido
python scraper.py --exigir-nombre --max-por-persona 4 --solo-preferidos # 4 videos de 2-15 min
python referencias.py --procesos 8                    # video de referencia por persona + hoja_referencias.jpg
python filtrar.py --procesos 12                       # ventanas válidas de 2 s
python particion.py --tope 300                        # partición por identidad + ventanas_balanceadas.csv
python eda.py                                         # cifras y gráficos
# 3. Deepfakes en circulación: registrarlos a mano en fuentes_deepfakes.csv
python scraper.py --deepfakes
```

`filtrar.py` imprime al final cuántas ventanas se descartaron por cada motivo
(poca habla, varios rostros, otra identidad...). Esa tabla va directo a la
sección 2.3 del informe.

## Pendiente

- Diarización con pyannote para descartar ventanas con dos voces (marcado `TODO` en `filtrar.py`).
- La generación de falsos controlados ya no está aquí: es el paso `01_generar_falsos.py`
  de `entrenamiento/`, con código propio del grupo.

## Ética

Solo figuras públicas y uso académico. Los falsos generados por el grupo no se
publican ni se suben a ninguna plataforma. Se guarda la URL y la fecha de acceso
de cada video para poder retirar material si se solicita.
