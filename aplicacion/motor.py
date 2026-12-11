"""Inferencia y preparación de entradas. No entrena ni identifica personas."""
import importlib
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault('OPENCV_IO_MAX_IMAGE_PIXELS', '20000000')
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'entrenamiento'))
from comun import Rostros, ffmpeg_exe, imagenes_de_video
from modelo import InformePropio, TokenizadorPropio

LABELS = ['Sin intervención añadida', 'Intercambio facial', 'Doblaje sintético', 'Intercambio facial y doblaje']
SHAPES = {'rostro_img': (16, 3, 96, 96), 'boca': (16, 3, 96, 96), 'audio_crudo': (32000,),
          'ref_rostro_img': (3, 96, 96), 'ref_voz_crudo': (48000,)}


def ejecutar_ffmpeg(*args):
    # Las entradas son archivos temporales locales; no se aceptan URL ni protocolos de red.
    try:
        return subprocess.run([ffmpeg_exe(), '-nostdin', '-v', 'error', '-threads', '2', '-filter_threads', '1',
                               '-protocol_whitelist', 'file,pipe', '-format_whitelist', 'mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,wav,mp3,aac', *map(str, args)],
                              capture_output=True, check=True, timeout=40).stdout
    except (subprocess.SubprocessError, OSError) as exc:
        raise ValueError('No se pudo leer el medio. Usa MP4 con audio, una foto JPG/PNG y una voz WAV/MP3/M4A legibles.') from exc


def pcm(path, segundos, inicio=0):
    raw = ejecutar_ffmpeg('-ss', inicio, '-i', path, '-t', segundos, '-vn', '-ac', '1', '-ar', '16000', '-f', 's16le', 'pipe:1')
    x = np.frombuffer(raw, dtype='<i2').copy()
    if len(x) < 8000 or np.sqrt(np.mean((x.astype(np.float32)/32768)**2)) < 0.0005:
        raise ValueError('Audio vacío, demasiado corto o casi silencioso; utiliza una grabación con habla clara.')
    return x


class Motor:
    def __init__(self, carpeta):
        self.folder = Path(carpeta)
        manifest = json.loads((self.folder/'sha256.json').read_text(encoding='utf-8'))
        required = {'modelo.pt', 'config_modelo.json', 'vocabulario.json', 'modelos/face_detection_yunet_2023mar.onnx'}
        if not required.issubset(manifest): raise ValueError('Manifiesto de modelo incompleto.')
        for relative, expected in manifest.items():
            path = (self.folder/relative).resolve()
            if not path.is_relative_to(self.folder.resolve()): raise ValueError('Ruta de modelo no válida.')
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected: raise ValueError('Archivo de modelo alterado: '+relative)
        self.config = json.loads((self.folder/'config_modelo.json').read_text(encoding='utf-8'))
        torch.set_num_threads(2); cv2.setNumThreads(1)
        self.tokenizer = TokenizadorPropio.cargar(self.folder/'vocabulario.json')
        self.model = InformePropio(self.tokenizer, self.config['modelo'], 16, usar_referencias=self.config.get('usar_referencias', True))
        weights = torch.load(self.folder/'modelo.pt', map_location='cpu', weights_only=True)
        if not all(torch.isfinite(v).all() for v in weights.values()): raise ValueError('Pesos no finitos.')
        self.model.load_state_dict(weights, strict=True); self.model.eval()
        self.detector = Rostros(self.folder/'modelos', solo_deteccion=True)

    def preparar(self, video, foto, voz, inicio, temporal):
        if not math.isfinite(inicio) or not 0 <= inicio <= 3600:
            raise ValueError('El inicio debe estar entre 0 y 3600 segundos.')
        normalized = Path(temporal)/'normalizado.mp4'
        ejecutar_ffmpeg('-y', '-ss', inicio, '-i', video, '-t', 2, '-vf', 'scale=640:-2', '-r', 25,
                        '-c:v', 'libx264', '-crf', 23, '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-ar', 16000, '-ac', 1, normalized)
        # OpenCV solo recibe el MP4 que acabamos de normalizar; no abre medios originales con formatos o listas arbitrarios.
        cap = cv2.VideoCapture(str(normalized))
        try:
            fps, total = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if not cap.isOpened() or not math.isfinite(fps) or fps <= 0 or total/fps < 2 - 0.02:
                raise ValueError('El video debe cubrir los dos segundos completos del fragmento seleccionado.')
        finally:
            cap.release()
        frames = imagenes_de_video(normalized, 16, 2.)
        if len(frames) != 16: raise ValueError('No se pudieron extraer las 16 imágenes requeridas.')
        for frame in frames:
            if len(self.detector.detectar(frame)) > 1:
                raise ValueError('Aparecen varios rostros. Selecciona un fragmento donde aparezca una sola persona.')
        processor = importlib.import_module('03_preparar_entradas')
        crops = processor.recortes_clip(frames, self.detector, 16, 96)
        if crops is None or int(crops[2].sum()) < 12:
            raise ValueError('Rostro insuficiente: debe ser visible en al menos 12 de las 16 imágenes.')
        image = cv2.imread(str(foto))
        if image is None or image.shape[0] < 64 or image.shape[1] < 64:
            raise ValueError('La foto no es legible o es demasiado pequeña; utiliza al menos 64 × 64 píxeles.')
        faces = self.detector.detectar(image)
        if len(faces) != 1: raise ValueError('La foto de referencia debe contener un solo rostro detectable.')
        ref = self.detector.recortes(image, faces[0], tam_rostro=96, tam_boca=96)[0]
        signal, reference = pcm(normalized, 2), pcm(voz, 3)
        if len(signal) != 32000: raise ValueError('El video no contiene dos segundos completos de audio.')
        sample = dict(rostro_img=processor.a_tensor_img(crops[0]), boca=processor.a_tensor_img(crops[1]),
                      audio_crudo=torch.from_numpy(signal), ref_rostro_img=processor.a_tensor_img(ref),
                      ref_voz_crudo=processor.a_int16(np.pad(reference[:48000], (0, max(0, 48000-len(reference)))).astype(np.float32)/32768))
        quality = dict(imagenes_con_rostro=int(crops[2].sum()), imagenes=16, segundos_audio=2,
                       segundos_voz_utilizados=round(min(len(reference), 48000)/16000, 3), inicio=inicio,
                       identidad_verificada=False, autenticidad_referencias_verificada=False)
        return sample, quality

    def predecir(self, sample):
        for key, shape in SHAPES.items():
            x = sample.get(key)
            dtype = torch.int16 if key in ('audio_crudo', 'ref_voz_crudo') else torch.uint8
            if not isinstance(x, torch.Tensor) or tuple(x.shape) != shape or x.dtype != dtype:
                raise ValueError('Entrada preparada incompatible: '+key)
        with torch.inference_mode():
            x = {k: sample[k].unsqueeze(0) for k in SHAPES}
            logits = self.model.av(x)[1]
            if not torch.isfinite(logits).all(): raise ValueError('El modelo produjo una salida no válida.')
            probabilities = logits.softmax(-1)[0].tolist()
        winner = int(np.argmax(probabilities))
        descriptions = [
            'El patrón del fragmento se aproxima a las bases sin intervención añadida de nuestro experimento. Esto no demuestra que el video sea auténtico.',
            'El patrón del fragmento se aproxima a los ejemplos de intercambio facial de nuestro experimento. El resultado necesita revisión humana.',
            'El patrón del fragmento se aproxima a los ejemplos de doblaje sintético de nuestro experimento. El resultado necesita revisión humana.',
            'El patrón del fragmento se aproxima a los ejemplos con intercambio facial y doblaje sintético de nuestro experimento. El resultado necesita revisión humana.'
        ]
        return dict(clase=winner, etiqueta=LABELS[winner], probabilidades=probabilities, clases=LABELS,
                    descripcion=descriptions[winner], tipo_descripcion='Resumen mediante plantilla de la predicción, no descripción libre validada',
                    provisional=True, modelo=self.config.get('nombre', 'Piloto neuronal peruano'),
                    alcance=self.config['alcance'])
