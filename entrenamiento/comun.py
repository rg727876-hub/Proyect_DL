"""Utilidades compartidas por los scripts del kit."""

from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ---------- configuración y archivos ----------

def cargar_config(ruta: str | Path = RAIZ / "config.yaml") -> dict:
    import yaml
    with open(ruta, encoding="utf-8") as f:
        return yaml.safe_load(f)


def ruta(cfg: dict, clave: str) -> Path:
    p = Path(cfg["rutas"][clave])
    return p if p.is_absolute() else RAIZ / p


def leer_csv(p: Path) -> list[dict]:
    """CSV con coma o punto y coma (Excel en español usa ';')."""
    texto = Path(p).read_text(encoding="utf-8-sig")
    lineas = texto.splitlines()
    if not lineas:
        return []
    delim = ";" if lineas[0].count(";") > lineas[0].count(",") else ","
    return list(csv.DictReader(io.StringIO(texto), delimiter=delim))


def escribir_csv(p: Path, filas: list[dict], campos: list[str] | None = None) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    campos = campos or (list(filas[0]) if filas else [])
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)


def leer_jsonl(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def escribir_jsonl(p: Path, filas: list[dict]) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in filas:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------- audio ----------

def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def ffmpeg(*args: str) -> None:
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", *args], check=True)


def leer_wav(p: Path, sr: int = 16000) -> np.ndarray:
    """WAV mono 16 bits -> float32 en [-1, 1]. Re-muestrea con ffmpeg si hace falta."""
    with wave.open(str(p), "rb") as w:
        if w.getframerate() != sr or w.getnchannels() != 1 or w.getsampwidth() != 2:
            tmp = Path(p).with_suffix(".16k.wav")
            ffmpeg("-i", str(p), "-ac", "1", "-ar", str(sr), "-sample_fmt", "s16", str(tmp))
            return leer_wav(tmp, sr)
        datos = w.readframes(w.getnframes())
    return np.frombuffer(datos, dtype=np.int16).astype(np.float32) / 32768.0


def escribir_wav(p: Path, audio: np.ndarray, sr: int = 16000) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())


def audio_de_video(video: Path, sr: int = 16000) -> np.ndarray:
    tmp = Path(video).with_suffix(".tmp.wav")
    ffmpeg("-i", str(video), "-ac", "1", "-ar", str(sr), "-sample_fmt", "s16", str(tmp))
    a = leer_wav(tmp, sr)
    tmp.unlink(missing_ok=True)
    return a


def ajustar_largo(a: np.ndarray, n: int) -> np.ndarray:
    return a[:n] if len(a) >= n else np.pad(a, (0, n - len(a)))


# ---------- rostro (OpenCV YuNet + SFace) ----------

URL_YUNET = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
URL_SFACE = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"


class Rostros:
    """Detector YuNet y reconocedor SFace opcional; la web usa solo detección y recorte."""

    def __init__(self, carpeta_modelos: Path, solo_deteccion: bool = False):
        import urllib.request
        import cv2
        carpeta_modelos.mkdir(parents=True, exist_ok=True)
        rutas = {}
        modelos = (("yunet", URL_YUNET),) if solo_deteccion else (("yunet", URL_YUNET), ("sface", URL_SFACE))
        for nombre, url in modelos:
            p = carpeta_modelos / Path(url).name
            if not p.exists():
                print(f"descargando {p.name} ...")
                urllib.request.urlretrieve(url, p)
            rutas[nombre] = str(p)
        self.cv2 = cv2
        self.det = cv2.FaceDetectorYN.create(rutas["yunet"], "", (320, 320), 0.7, 0.3, 5000)
        self.rec = None if solo_deteccion else cv2.FaceRecognizerSF.create(rutas["sface"], "")

    def detectar(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        self.det.setInputSize((w, h))
        _, caras = self.det.detect(img)
        return caras if caras is not None else np.zeros((0, 15), np.float32)

    def principal(self, img: np.ndarray):
        caras = self.detectar(img)
        if len(caras) == 0:
            return None
        return max(caras, key=lambda c: c[2] * c[3])

    def embedding(self, img: np.ndarray, cara) -> np.ndarray:
        if self.rec is None:
            raise RuntimeError('Este detector se abrió solo para recortar imágenes.')
        alineada = self.rec.alignCrop(img, cara)
        e = self.rec.feature(alineada).flatten().astype(np.float32)
        return e / (np.linalg.norm(e) + 1e-8)

    def recortes(self, img: np.ndarray, cara, tam_rostro=224, tam_boca=96):
        """Recorte cuadrado del rostro (con margen) y de la boca (comisuras de los labios)."""
        cv2 = self.cv2
        h, w = img.shape[:2]
        x, y, cw, ch = cara[:4]
        lado = max(cw, ch) * 1.3
        cx, cy = x + cw / 2, y + ch / 2
        rostro = _recorte(img, cx, cy, lado, tam_rostro, cv2)
        # landmarks YuNet: 4-5 ojo der, 6-7 ojo izq, 8-9 nariz, 10-11 boca der, 12-13 boca izq
        bx = (cara[10] + cara[12]) / 2
        by = (cara[11] + cara[13]) / 2
        ancho_boca = max(abs(cara[12] - cara[10]) * 1.8, cw * 0.35)
        boca = _recorte(img, bx, by, ancho_boca, tam_boca, cv2)
        return rostro, boca


def _recorte(img, cx, cy, lado, tam, cv2):
    h, w = img.shape[:2]
    x0, y0 = int(round(cx - lado / 2)), int(round(cy - lado / 2))
    x1, y1 = x0 + int(round(lado)), y0 + int(round(lado))
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    return cv2.resize(img[y0:y1, x0:x1], (tam, tam), interpolation=cv2.INTER_AREA)


def imagenes_de_video(video: Path, n: int, segundos: float) -> list[np.ndarray]:
    """n imágenes equiespaciadas en los primeros `segundos` del clip (BGR)."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or int(fps * segundos)
    idxs = [min(total - 1, int((i + 0.5) * segundos / n * fps)) for i in range(n)]
    salida, pos, ultima = [], 0, None
    for idx in idxs:
        while pos < idx:
            cap.grab()
            pos += 1
        ok, img = cap.read()
        pos += 1
        if ok:
            ultima = img
        if ultima is not None:
            salida.append(ultima)
    cap.release()
    return salida


# ---------- etiquetas ----------

CLASES = ["auténtico", "rostro manipulado", "audio manipulado", "rostro y audio manipulados"]


def clase_auxiliar(meta: dict) -> int:
    return int(bool(meta["rostro_manipulado"])) + 2 * int(bool(meta["audio_manipulado"]))
