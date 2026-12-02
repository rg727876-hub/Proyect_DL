"""Filtrado automático: de videos descargados a ventanas válidas de 2 segundos.

Paso 2 del pipeline. Para cada video de data/metadatos.csv con archivo descargado
(excepto los videos de referencia listados en data/videos_referencia.csv):
  1. Extrae el audio a WAV mono 16 kHz (ffmpeg empaquetado en imageio-ffmpeg).
  2. Detecta habla con Silero VAD (modelo ONNX del paquete silero-vad, ejecutado
     con onnxruntime; no requiere torch).
  3. Recorre el video en ventanas de 2 s y, en 4 imágenes por ventana, detecta
     rostros con YuNet (cv2.FaceDetectorYN) y compara su embedding SFace
     (cv2.FaceRecognizerSF) con las fotos de referencia de la persona
     (data/referencias/<persona_id>/*.jpg).
  4. Acepta la ventana si hay suficiente habla, un solo rostro grande y ese
     rostro es la persona buscada (no el entrevistador).
  5. Descarta rostros estáticos (fotos fijas en pantalla): si el recorte del rostro
     casi no cambia entre la 1.a y la 4.a imagen de la ventana -> "rostro_estatico".
     Si en un video la mayoría de ventanas de la persona son estáticas, las pocas que
     pasaron también se descartan -> "video_foto_fija".
  6. Escribe data/ventanas.csv, data/ventanas_diagnostico.csv (similitud de todas
     las ventanas con un solo rostro, aceptadas o no) y data/resumen_limpieza.json
     con los motivos de descarte (tabla de limpieza del informe, sección 2.3).

Nota: InsightFace no instala en Python 3.14 sin compilador; por eso se usa
OpenCV puro. El umbral de identidad por defecto (0.363) es el recomendado
para la similitud coseno de SFace.

Las fotos de referencia deben salir de un video DISTINTO a los evaluados
(las genera referencias.py).

Ejemplo:
  python filtrar.py --umbral-identidad 0.363 --min-habla 0.6
  python filtrar.py --procesos 12      # varios videos en paralelo (mismo resultado)
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
import wave
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import onnxruntime as ort

RAIZ = Path(__file__).resolve().parent
DATA = RAIZ / "data"
MODELOS = DATA / "modelos"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
VENTANA_S = 2.0
SR = 16000
ANCHO_DETECCION = 640  # las imágenes se reducen a este ancho antes de detectar
CAMPOS_VENTANA = ["persona_id", "video_id", "inicio_s", "fin_s", "ratio_habla", "sim_identidad", "origen"]


# ---------- utilidades ----------

def leer_csv(ruta: Path) -> list[dict]:
    with ruta.open(encoding="utf-8-sig") as f:
        texto = f.read()
    primera = texto.splitlines()[0]
    delim = ";" if primera.count(";") > primera.count(",") else ","
    return list(csv.DictReader(texto.splitlines(), delimiter=delim))


def videos_referencia() -> set[str]:
    ruta = DATA / "videos_referencia.csv"
    return {f["video_id"] for f in leer_csv(ruta)} if ruta.exists() else set()


# ---------- audio ----------

def extraer_audio(video: Path, wav: Path) -> None:
    wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", str(SR), str(wav)],
        check=True,
    )


def leer_wav(wav: Path) -> np.ndarray:
    with wave.open(str(wav), "rb") as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
        datos = w.readframes(w.getnframes())
    return np.frombuffer(datos, dtype=np.int16).astype(np.float32) / 32768.0


def ruta_modelo_vad() -> Path:
    """Ubica el .onnx del paquete silero-vad sin importarlo (su __init__ importa torch)."""
    import importlib.util
    spec = importlib.util.find_spec("silero_vad")
    return Path(spec.submodule_search_locations[0]) / "data" / "silero_vad.onnx"


def cargar_vad():
    """Silero VAD v5 en ONNX (sin torch). Bloques de 512 muestras + 64 de contexto a 16 kHz."""
    opciones = ort.SessionOptions()
    opciones.inter_op_num_threads = 1
    opciones.intra_op_num_threads = 1
    return ort.InferenceSession(str(ruta_modelo_vad()), sess_options=opciones,
                                providers=["CPUExecutionProvider"])


def probabilidades_habla(audio: np.ndarray, vad) -> np.ndarray:
    """Probabilidad de habla por bloque de 512 muestras (32 ms)."""
    n = len(audio) // 512
    estado = np.zeros((2, 1, 128), dtype=np.float32)
    contexto = np.zeros((1, 64), dtype=np.float32)
    sr = np.array(SR, dtype=np.int64)
    probs = np.zeros(n, dtype=np.float32)
    for i in range(n):
        x = audio[i * 512:(i + 1) * 512][None, :]
        entrada = np.concatenate([contexto, x], axis=1)
        salida, estado = vad.run(None, {"input": entrada, "state": estado, "sr": sr})
        contexto = entrada[:, -64:]
        probs[i] = salida[0, 0]
    return probs


def mascara_habla(wav: Path, vad, umbral: float = 0.5, min_habla_ms: int = 250,
                  min_silencio_ms: int = 100, pad_ms: int = 30) -> np.ndarray:
    """Vector booleano por muestra: True donde hay habla (misma lógica que get_speech_timestamps)."""
    audio = leer_wav(wav)
    probs = probabilidades_habla(audio, vad)
    neg = max(umbral - 0.15, 0.01)
    segmentos, en_habla, inicio, ultimo_alto = [], False, 0, 0
    for i, p in enumerate(probs):
        if p >= umbral:
            ultimo_alto = i
            if not en_habla:
                en_habla, inicio = True, i
        elif en_habla and p < neg and (i - ultimo_alto) * 32 >= min_silencio_ms:
            segmentos.append((inicio, ultimo_alto + 1))
            en_habla = False
    if en_habla:
        segmentos.append((inicio, len(probs)))
    mascara = np.zeros(len(audio), dtype=bool)
    pad = pad_ms * SR // 1000
    for a, b in segmentos:
        if (b - a) * 32 < min_habla_ms:
            continue
        mascara[max(a * 512 - pad, 0):min(b * 512 + pad, len(audio))] = True
    return mascara


# ---------- rostro ----------

class Rostros:
    """YuNet (detección) + SFace (embedding) de opencv_zoo."""

    def __init__(self, score: float = 0.8):
        self.det = cv2.FaceDetectorYN.create(
            str(MODELOS / "face_detection_yunet_2023mar.onnx"), "", (320, 320), score, 0.3, 5000)
        self.rec = cv2.FaceRecognizerSF.create(str(MODELOS / "face_recognition_sface_2021dec.onnx"), "")

    @staticmethod
    def reducir(imagen: np.ndarray) -> np.ndarray:
        h, w = imagen.shape[:2]
        if w <= ANCHO_DETECCION:
            return imagen
        escala = ANCHO_DETECCION / w
        return cv2.resize(imagen, (ANCHO_DETECCION, int(round(h * escala))), interpolation=cv2.INTER_AREA)

    def detectar(self, imagen: np.ndarray) -> np.ndarray:
        """Filas [x, y, w, h, 10 landmarks, score] sobre la imagen dada."""
        h, w = imagen.shape[:2]
        self.det.setInputSize((w, h))
        _, caras = self.det.detect(imagen)
        return caras if caras is not None else np.zeros((0, 15), dtype=np.float32)

    def embedding(self, imagen: np.ndarray, cara: np.ndarray) -> np.ndarray:
        alineada = self.rec.alignCrop(imagen, cara)
        e = self.rec.feature(alineada).flatten().astype(np.float32)
        return e / (np.linalg.norm(e) + 1e-9)


def cargar_detector() -> Rostros:
    return Rostros()


def embeddings_referencia(rostros: Rostros, persona_id: str) -> np.ndarray | None:
    embs = []
    for foto in sorted((DATA / "referencias" / persona_id).glob("*.jpg")):
        imagen = rostros.reducir(cv2.imread(str(foto)))
        caras = rostros.detectar(imagen)
        if len(caras):
            mayor = max(caras, key=lambda c: c[2] * c[3])
            embs.append(rostros.embedding(imagen, mayor))
    if not embs:
        return None
    m = np.mean(embs, axis=0)
    return m / np.linalg.norm(m)


def analizar_imagen(rostros: Rostros, imagen, ref: np.ndarray, area_min: float):
    """Devuelve (n_rostros_grandes, similitud_con_referencia o None, (imagen_reducida, caja) o None)."""
    imagen = rostros.reducir(imagen)
    h, w = imagen.shape[:2]
    grandes = [c for c in rostros.detectar(imagen) if c[2] * c[3] >= area_min * h * w]
    if len(grandes) != 1:
        return len(grandes), None, None
    return 1, float(np.dot(rostros.embedding(imagen, grandes[0]), ref)), (imagen, grandes[0][:4])


def movimiento_rostro(a, b) -> float:
    """Diferencia media absoluta (0-255) del recorte del rostro entre dos imágenes.

    Sirve para descartar fotos fijas (p. ej. RPP muestra una foto del invitado junto al estudio):
    en video real el valor típico es 10-50; en una foto fija es ~0.
    """
    (img_a, caja), (img_b, _) = a, b
    x, y, w, h = [int(max(0, v)) for v in caja]
    ra, rb = img_a[y:y + h, x:x + w], img_b[y:y + h, x:x + w]
    if ra.size == 0 or ra.shape != rb.shape:
        return float("inf")
    return float(np.abs(ra.astype(np.int16) - rb.astype(np.int16)).mean())


# ---------- ventanas ----------

def procesar_video(fila: dict, rostros: Rostros, vad, args, motivos: Counter, diag: list) -> list[dict]:
    video = RAIZ / fila["archivo"]
    ref = embeddings_referencia(rostros, fila["persona_id"])
    if ref is None:
        motivos["sin_foto_referencia"] += 1
        return []
    wav = DATA / "audio" / fila["persona_id"] / f"{fila['video_id']}.wav"
    if not wav.exists():
        extraer_audio(video, wav)
    habla = mascara_habla(wav, vad)

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duracion = n_frames / fps
    aceptadas = []
    motivos_video: Counter = Counter()
    pos = 0  # índice del próximo frame que devolverá grab()
    inicio = 0.0
    while inicio + VENTANA_S <= duracion:
        a, b = int(inicio * SR), int((inicio + VENTANA_S) * SR)
        ratio = float(habla[a:b].mean()) if b <= len(habla) else 0.0
        if ratio < args.min_habla:
            motivos["poca_habla"] += 1
            inicio += VENTANA_S
            continue
        objetivos = [int(t * fps) for t in inicio + (np.arange(4) + 0.5) * VENTANA_S / 4]
        sims, recortes, ok, motivo = [], [], True, None
        for idx in objetivos:
            # lectura secuencial (mucho más rápida que cap.set en H.264)
            while pos < idx:
                cap.grab()
                pos += 1
            leido, imagen = cap.read()
            pos += 1
            if not leido:
                motivo = "imagen_ilegible"
                break
            n, sim, recorte = analizar_imagen(rostros, imagen, ref, args.area_min)
            if n != 1:
                motivo = "cero_o_varios_rostros"
                break
            sims.append(sim)
            recortes.append(recorte)
        if motivo is None:
            diag.append({"aceptada": int(min(sims) >= args.umbral_identidad), "persona_id": fila["persona_id"], "video_id": fila["video_id"],
                         "inicio_s": round(inicio, 2), "sim_min": round(min(sims), 4),
                         "sim_media": round(float(np.mean(sims)), 4)})
            mov = movimiento_rostro(recortes[0], recortes[-1])
            diag[-1]["movimiento"] = round(mov, 2)
            if min(sims) < args.umbral_identidad:
                motivo = "otra_identidad"
            elif mov < args.min_movimiento:
                motivo = "rostro_estatico"
                diag[-1]["aceptada"] = 0
        if motivo:
            motivos[motivo] += 1
            motivos_video[motivo] += 1
            ok = False
        if ok:
            # TODO: diarización (pyannote) para descartar ventanas con dos hablantes.
            aceptadas.append({
                "persona_id": fila["persona_id"], "video_id": fila["video_id"],
                "inicio_s": round(inicio, 2), "fin_s": round(inicio + VENTANA_S, 2),
                "ratio_habla": round(ratio, 3), "sim_identidad": round(float(np.mean(sims)), 3),
                "origen": fila["origen"],
            })
            motivos["aceptada"] += 1
        inicio += VENTANA_S
    cap.release()
    # Regla por video: si la mayoría de las ventanas con la identidad correcta tienen el rostro
    # estático, el video muestra una FOTO de la persona (p. ej. RPP "La Rotativa del Aire").
    # Las pocas ventanas que pasaron (zoom, transiciones, compresión) tampoco son video real.
    estaticas = motivos_video["rostro_estatico"]
    if aceptadas and estaticas / (estaticas + len(aceptadas)) > args.max_frac_estatico:
        motivos["aceptada"] -= len(aceptadas)
        motivos["video_foto_fija"] += len(aceptadas)
        for d in diag:
            if d["video_id"] == fila["video_id"]:
                d["aceptada"] = 0
        aceptadas = []
    return aceptadas


_W = {}


def _iniciar_worker() -> None:
    cv2.setNumThreads(1)
    _W["rostros"], _W["vad"] = cargar_detector(), cargar_vad()


def _procesar_video_worker(trabajo):
    """Procesa un video en un proceso aparte; devuelve (ventanas, motivos del video, diagnóstico, segundos)."""
    fila, args = trabajo
    motivos: Counter = Counter()
    diag: list = []
    t = time.time()
    ventanas = procesar_video(fila, _W["rostros"], _W["vad"], args, motivos, diag)
    return ventanas, motivos, diag, time.time() - t


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--umbral-identidad", type=float, default=0.363, help="similitud coseno SFace mínima")
    ap.add_argument("--min-habla", type=float, default=0.6, help="fracción mínima de habla en la ventana")
    ap.add_argument("--area-min", type=float, default=0.02, help="área mínima del rostro (fracción de la imagen)")
    ap.add_argument("--min-movimiento", type=float, default=2.0,
                    help="movimiento mínimo del rostro entre la 1.a y la 4.a imagen (descarta fotos fijas)")
    ap.add_argument("--max-frac-estatico", type=float, default=0.5,
                    help="si más de esta fracción de ventanas de la persona es estática, se descarta el video entero")
    ap.add_argument("--personas", nargs="*", help="persona_id a procesar (por defecto todas)")
    ap.add_argument("--procesos", type=int, default=1, help="videos en paralelo (procesos)")
    args = ap.parse_args()

    excluidos = videos_referencia()
    todas = [f for f in leer_csv(DATA / "metadatos.csv") if f["archivo"] and (RAIZ / f["archivo"]).exists()]
    if args.personas:
        todas = [f for f in todas if f["persona_id"] in args.personas]
    filas = [f for f in todas if f["video_id"] not in excluidos]
    motivos: Counter = Counter()
    por_video = {}
    diag: list[dict] = []
    t0 = time.time()
    trabajos = [(fila, args) for fila in filas]
    if args.procesos > 1:
        pool = Pool(args.procesos, initializer=_iniciar_worker)
        resultados = pool.imap(_procesar_video_worker, trabajos, chunksize=1)  # conserva el orden
    else:
        pool = None
        _iniciar_worker()
        resultados = map(_procesar_video_worker, trabajos)
    with (DATA / "ventanas.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS_VENTANA)
        w.writeheader()
        for fila, (ventanas, delta, diag_video, seg) in zip(filas, resultados):
            w.writerows(ventanas)
            f.flush()
            motivos.update(delta)
            diag.extend(diag_video)
            por_video[fila["video_id"]] = {"persona_id": fila["persona_id"], **dict(delta)}
            print(f"{fila['persona_id']} / {fila['video_id']}: {len(ventanas)} aceptadas "
                  f"{dict(delta)} ({seg:.0f}s)", flush=True)
    if pool is not None:
        pool.close()
        pool.join()

    with (DATA / "ventanas_diagnostico.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["persona_id", "video_id", "inicio_s", "sim_min", "sim_media", "movimiento", "aceptada"])
        w.writeheader()
        w.writerows(diag)

    total = sum(v for k, v in motivos.items() if k != "sin_foto_referencia")
    resumen = {
        "parametros": {"ventana_s": VENTANA_S, "umbral_identidad_sface_coseno": args.umbral_identidad,
                       "min_habla": args.min_habla, "area_min": args.area_min,
                       "min_movimiento_rostro": args.min_movimiento,
                       "max_frac_estatico_por_video": args.max_frac_estatico,
                       "detector": "YuNet 2023mar (cv2.FaceDetectorYN)",
                       "reconocedor": "SFace 2021dec (cv2.FaceRecognizerSF)",
                       "vad": "Silero VAD v5 (ONNX, onnxruntime)", "imagenes_por_ventana": 4,
                       "diarizacion": "no aplicada (pendiente)"},
        "videos_procesados": len(filas),
        "videos_de_referencia_excluidos": sorted(excluidos),
        "ventanas_evaluadas": total,
        "motivos": dict(motivos.most_common()),
        "porcentajes": {k: round(100 * v / total, 2) for k, v in motivos.items()
                        if total and k != "sin_foto_referencia"},
        "por_video": por_video,
        "tiempo_s": round(time.time() - t0, 1),
    }
    (DATA / "resumen_limpieza.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nResumen para la tabla de limpieza (sección 2.3):")
    for motivo, n in motivos.most_common():
        print(f"  {motivo:24s} {n}")


if __name__ == "__main__":
    main()
