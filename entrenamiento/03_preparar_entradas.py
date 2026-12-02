"""Paso 3: prepara las entradas de la red propia, una sola vez por clip.

Por cada clip guarda datos/caracteristicas/<clip_id>.pt con:
  rostro_img     [16, 3, T, T] uint8  recortes del rostro (16 imágenes equiespaciadas en 2 s; T = 96)
  boca           [16, 3, 96, 96] uint8  recortes de la boca
  audio_crudo    [32000] int16        audio del clip (2 s a 16 kHz)
  ref_rostro_img [3, T, T] uint8      rostro de la foto de referencia de la persona reclamada
  ref_voz_crudo  [48000] int16        3 s de voz de referencia
  rostro_valido  [16] bool            imágenes donde se detectó rostro

No se aplica ninguna red: solo detección y recorte. YuNet (OpenCV) ubica el rostro y sus
5 puntos; es el mismo detector usado en la limpieza de datos, como preprocesamiento citado.
La red propia (modelo.py) aprende todo lo demás desde estos recortes y el audio crudo.

Aumentación (solo train, --aumentos K): además del original guarda K versiones
<clip_id>__aug<k>.pt con transformaciones aplicadas a las imágenes y al audio:
  volteo horizontal (p=0,5, el mismo en las 16 imágenes), brillo/contraste ±20 %,
  re-compresión JPEG calidad 60–95 (p=0,5), ruido en el audio con SNR 15–30 dB (p=0,3)
  y ganancia ±3 dB. Val y test nunca se aumentan. En cada época el paso 4 elige al azar
  una de las versiones disponibles de cada clip.

Uso:
  python 03_preparar_entradas.py --aumentos 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from comun import (RAIZ, Rostros, ajustar_largo, audio_de_video, cargar_config, imagenes_de_video,
                   leer_jsonl, leer_wav, ruta)


def aumentar(imgs: list, audio: np.ndarray, rng: np.random.Generator):
    """Transformaciones de entrenamiento, iguales en todas las imágenes del clip."""
    import cv2
    voltear = rng.random() < 0.5
    alfa, beta = rng.uniform(0.8, 1.2), rng.uniform(-20, 20)
    calidad = int(rng.integers(60, 96)) if rng.random() < 0.5 else None
    salida = []
    for img in imgs:
        x = cv2.convertScaleAbs(img, alpha=alfa, beta=beta)
        if voltear:
            x = x[:, ::-1].copy()
        if calidad:
            x = cv2.imdecode(cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, calidad])[1], cv2.IMREAD_COLOR)
        salida.append(x)
    a = audio * 10 ** (rng.uniform(-3, 3) / 20)
    if rng.random() < 0.3:
        snr = rng.uniform(15, 30)
        potencia = np.mean(a ** 2) + 1e-10
        a = a + rng.normal(0, np.sqrt(potencia / 10 ** (snr / 10)), a.shape)
    return salida, np.clip(a, -1, 1).astype(np.float32)


def a_tensor_img(arr: np.ndarray) -> torch.Tensor:
    """[...,H,W,3] BGR uint8 -> [...,3,H,W] RGB uint8."""
    arr = np.ascontiguousarray(arr[..., ::-1])
    return torch.from_numpy(arr).movedim(-1, -3).contiguous()


def a_int16(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy((np.clip(a, -1, 1) * 32767).astype(np.int16))


def recortes_clip(imgs: list, rostros: Rostros, n: int, tam: int):
    caras, bocas, validos, ultimo = [], [], [], None
    for img in imgs:
        c = rostros.principal(img)
        if c is not None:
            ultimo = rostros.recortes(img, c, tam_rostro=tam, tam_boca=96)
        validos.append(c is not None)
        if ultimo is not None:
            caras.append(ultimo[0])
            bocas.append(ultimo[1])
    if not caras:
        return None
    while len(caras) < n:  # rellenar al inicio si las primeras imágenes no tenían rostro
        caras.insert(0, caras[0])
        bocas.insert(0, bocas[0])
    return np.stack(caras[:n]), np.stack(bocas[:n]), np.array(validos[:n])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rehacer", action="store_true")
    ap.add_argument("--aumentos", type=int, default=2, help="versiones aumentadas por clip de train")
    args = ap.parse_args()

    cfg = cargar_config()
    n, seg, sr = cfg["ventana"]["imagenes"], cfg["ventana"]["segundos"], cfg["ventana"]["sr"]
    tam = cfg["modelo"]["tam_rostro"]
    destino = ruta(cfg, "caracteristicas")
    destino.mkdir(parents=True, exist_ok=True)
    rostros = Rostros(ruta(cfg, "modelos_opencv"))
    refs = ruta(cfg, "referencias")

    cache_ref = {}

    def referencia(pid: str):
        if pid not in cache_ref:
            import cv2
            crop = None
            for f in sorted((refs / pid).glob("ref_*.jpg")):
                img = cv2.imread(str(f))
                c = rostros.principal(img) if img is not None else None
                if c is not None:
                    crop = rostros.recortes(img, c, tam_rostro=tam)[0]
                    break
            if crop is None:
                print(f"  ! {pid}: sin rostro en las fotos de referencia")
                crop = np.zeros((tam, tam, 3), np.uint8)
            voz = ajustar_largo(leer_wav(refs / pid / "voz.wav", sr), int(3 * sr))
            cache_ref[pid] = (a_tensor_img(crop), a_int16(voz))
        return cache_ref[pid]

    muestras = {}
    for s in leer_jsonl(ruta(cfg, "informes")):
        muestras.setdefault(s["clip_id"], s)
    hechos = sin_rostro = 0
    rng = np.random.default_rng(cfg["entrenamiento"]["semilla"])
    for i, (cid, s) in enumerate(muestras.items()):
        video = RAIZ / s["ruta"]
        versiones = [("", False)] + ([(f"__aug{k}", True) for k in range(1, args.aumentos + 1)]
                                     if s["split"] == "train" else [])
        imgs0 = audio0 = None
        for sufijo, aumentada in versiones:
            out = destino / f"{cid}{sufijo}.pt"
            if out.exists() and not args.rehacer:
                continue
            if imgs0 is None:
                imgs0 = imagenes_de_video(video, n, seg)
                audio0 = ajustar_largo(audio_de_video(video, sr), int(seg * sr))
            imgs, audio = aumentar(imgs0, audio0, rng) if aumentada else (imgs0, audio0)
            r = recortes_clip(imgs, rostros, n, tam)
            if r is None:
                if not aumentada:
                    sin_rostro += 1
                    break
                continue
            caras, bocas, validos = r
            ref_img, ref_voz = referencia(s["persona_reclamada"])
            torch.save({"rostro_img": a_tensor_img(caras), "boca": a_tensor_img(bocas), "audio_crudo": a_int16(audio),
                        "ref_rostro_img": ref_img, "ref_voz_crudo": ref_voz,
                        "rostro_valido": torch.from_numpy(validos)}, out)
            hechos += 1
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(muestras)}")
    print(f"Archivos guardados: {hechos}; clips sin rostro detectable: {sin_rostro}")


if __name__ == "__main__":
    main()
