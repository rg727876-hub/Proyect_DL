"""Referencias de identidad: 3 imágenes de rostro + 3 s de voz por persona.

Paso intermedio entre scraper.py y filtrar.py. Para cada persona:
  1. Toma sus videos descargados (orden de data/metadatos.csv) y muestrea una
     imagen cada --paso segundos. Guarda las imágenes con UN solo rostro grande
     (YuNet) y su embedding SFace. Se descartan rostros estáticos (fotos
     fijas en pantalla): el recorte casi no cambia 1 s después.
  2. En el video candidato a referencia agrupa los rostros por identidad
     (coseno SFace >= 0.363). El grupo elegido es el que más aparece en los
     OTROS videos de la misma persona: el entrevistador cambia de un video a
     otro, la persona buscada no. Si el primer video no tiene un grupo que se
     repita en otro video (p. ej. el rostro principal es otro conductor), se
     prueba el siguiente video y se anota.
  3. Guarda 3 imágenes (distintos momentos, rostros más grandes) en
     data/referencias/<persona_id>/ref_1..3.jpg y 3 s de habla continua
     (Silero VAD) en un momento en que ese rostro está solo en pantalla, en
     data/referencias/<persona_id>/voz.wav.
  4. Registra el video usado en data/videos_referencia.csv: filtrar.py NO lo
     usa para ventanas.

Limitación: que el rostro esté solo en pantalla no garantiza que sea quien
habla (puede ser un plano de escucha). Conviene escuchar voz.wav y mirar las
imágenes antes de usar las referencias en el informe.

Ejemplo:
  python referencias.py
  python referencias.py --personas p003 --forzar
  python referencias.py --procesos 8          # varias personas en paralelo
  python referencias.py --solo-hoja           # solo la hoja de verificación visual
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import wave
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from filtrar import (DATA, RAIZ, SR, cargar_detector, cargar_vad, extraer_audio, leer_csv,
                     mascara_habla, movimiento_rostro)

UMBRAL = 0.363
MIN_MOVIMIENTO = 2.0  # igual que filtrar.py: descarta fotos fijas
CAMPOS = ["persona_id", "video_id", "orden_en_persona", "n_videos_persona", "tam_grupo",
          "videos_con_apoyo", "sim_media_otros_videos", "imagenes_t_s", "voz_inicio_s",
          "voz_ratio_habla", "verificar_manual", "notas"]


def muestrear(video: Path, rostros, paso: float, area_min: float, score_min: float) -> list[dict]:
    """Imágenes con un único rostro grande: [{t, frame, emb, area}]."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    salida, pos = [], 0
    for idx in np.arange(fps * paso / 2, n, fps * paso).astype(int):
        while pos < idx:
            cap.grab()
            pos += 1
        ok, img = cap.read()
        pos += 1
        if not ok:
            break
        chica = rostros.reducir(img)
        h, w = chica.shape[:2]
        caras = [c for c in rostros.detectar(chica) if c[2] * c[3] >= 0.02 * h * w]
        if len(caras) != 1:
            continue
        c = caras[0]
        if c[2] * c[3] < area_min * h * w or c[14] < score_min:
            continue
        # descartar fotos fijas: comparar el recorte del rostro con la imagen 1 s después
        siguiente = idx + int(fps)
        while pos < siguiente:
            cap.grab()
            pos += 1
        ok2, img2 = cap.read()
        pos += 1
        if not ok2 or movimiento_rostro((chica, c[:4]), (rostros.reducir(img2), c[:4])) < MIN_MOVIMIENTO:
            continue
        salida.append({"t": idx / fps, "frame": int(idx), "emb": rostros.embedding(chica, c),
                       "area": float(c[2] * c[3] / (h * w))})
    cap.release()
    return salida


def agrupar(muestras: list[dict]) -> list[list[int]]:
    """Agrupamiento voraz por centroide (coseno >= UMBRAL)."""
    grupos, centroides = [], []
    for i, m in enumerate(muestras):
        sims = [float(np.dot(m["emb"], c / np.linalg.norm(c))) for c in centroides]
        if sims and max(sims) >= UMBRAL:
            j = int(np.argmax(sims))
            grupos[j].append(i)
            centroides[j] = centroides[j] + m["emb"]
        else:
            grupos.append([i])
            centroides.append(m["emb"].copy())
    return grupos


def centroide(muestras, idxs):
    c = np.mean([muestras[i]["emb"] for i in idxs], axis=0)
    return c / np.linalg.norm(c)


def evaluar_candidato(vid: str, por_video: dict[str, list[dict]], min_grupo: int):
    """Mejor grupo del video vid según su presencia en los demás videos de la persona."""
    muestras = por_video[vid]
    mejor = None
    for g in agrupar(muestras):
        if len(g) < min_grupo:
            continue
        c = centroide(muestras, g)
        apoyo, sims_otros = 0, []
        for otro, ms in por_video.items():
            if otro == vid or not ms:
                continue
            s = np.array([float(np.dot(m["emb"], c)) for m in ms])
            if (s >= UMBRAL).sum() >= 3:
                apoyo += 1
                sims_otros.append(float(s[s >= UMBRAL].mean()))
        clave = (apoyo, len(g))
        if mejor is None or clave > mejor["clave"]:
            mejor = {"clave": clave, "grupo": g, "centroide": c, "apoyo": apoyo,
                     "sim_otros": float(np.mean(sims_otros)) if sims_otros else None}
    return mejor


def elegir_imagenes(muestras, grupo, c, k=3) -> list[dict]:
    """k imágenes en distintos tercios del video, priorizando rostro grande y parecido al centroide."""
    miembros = sorted((muestras[i] for i in grupo), key=lambda m: m["t"])
    tramos = np.array_split(np.arange(len(miembros)), k)
    elegidas = []
    for tramo in tramos:
        if len(tramo) == 0:
            continue
        cand = [miembros[i] for i in tramo]
        elegidas.append(max(cand, key=lambda m: m["area"] * float(np.dot(m["emb"], c))))
    return elegidas


def guardar_imagenes(video: Path, elegidas: list[dict], destino: Path) -> None:
    cap = cv2.VideoCapture(str(video))
    for i, m in enumerate(elegidas, 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, m["frame"])
        ok, img = cap.read()
        if ok:
            cv2.imwrite(str(destino / f"ref_{i}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cap.release()


def elegir_voz(video: Path, wav: Path, vad, muestras, grupo, rostros, c, dur: float = 3.0):
    """3 s con habla continua centrados en un momento con el rostro de la persona solo en pantalla."""
    from filtrar import leer_wav
    mascara = mascara_habla(wav, vad)
    audio = leer_wav(wav)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    candidatos = []
    for i in grupo:
        t = muestras[i]["t"]
        a, b = int((t - dur / 2) * SR), int((t + dur / 2) * SR)
        if a < 0 or b > len(mascara):
            continue
        candidatos.append((float(mascara[a:b].mean()), t))
    medio = (len(mascara) / SR) / 2  # a igual habla, preferir el centro del video (evita intros/outros)
    candidatos.sort(key=lambda x: (-x[0], abs(x[1] - medio)))
    for ratio, t in candidatos[:15]:
        if ratio < 0.9:
            break
        # comprobar que la persona sigue sola en pantalla al inicio y al final del tramo
        bien = True
        for tt in (t - dur / 2 + 0.2, t + dur / 2 - 0.2):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(tt * fps))
            ok, img = cap.read()
            if not ok:
                bien = False
                break
            chica = rostros.reducir(img)
            h, w = chica.shape[:2]
            caras = [x for x in rostros.detectar(chica) if x[2] * x[3] >= 0.02 * h * w]
            if len(caras) != 1 or float(np.dot(rostros.embedding(chica, caras[0]), c)) < UMBRAL:
                bien = False
                break
        if bien:
            cap.release()
            a = int((t - dur / 2) * SR)
            return audio[a:a + int(dur * SR)], t - dur / 2, ratio
    cap.release()
    if candidatos:  # sin comprobación visual completa: se usa el mejor tramo y se marca
        ratio, t = candidatos[0]
        a = int((t - dur / 2) * SR)
        return audio[a:a + int(dur * SR)], t - dur / 2, ratio
    return None, None, None


def escribir_wav(ruta: Path, audio: np.ndarray) -> None:
    with wave.open(str(ruta), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())


_W = {}


def _iniciar_worker() -> None:
    cv2.setNumThreads(1)
    _W["rostros"], _W["vad"] = cargar_detector(), cargar_vad()


def _procesar_persona_worker(trabajo):
    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()
    with redirect_stdout(buf):
        fila, c = procesar_persona(*trabajo, _W["rostros"], _W["vad"])
    return fila, c, buf.getvalue().rstrip()


def procesar_persona(pid: str, videos: list[dict], args, rostros, vad):
    """Elige el video de referencia de una persona y guarda imágenes y voz. Devuelve (fila_csv, centroide)."""
    print(f"[{pid}] {len(videos)} videos; muestreando cada {args.paso}s ...")
    por_video = {v["video_id"]: muestrear(RAIZ / v["archivo"], rostros, args.paso, args.area_min,
                                          args.score_min) for v in videos}
    for vid, ms in por_video.items():
        print(f"   {vid}: {len(ms)} imágenes con un rostro grande")
    elegido, notas = None, []
    for orden, v in enumerate(videos, 1):
        r = evaluar_candidato(v["video_id"], por_video, args.min_grupo)
        if r and (r["apoyo"] >= 1 or len(videos) == 1):
            elegido = (orden, v, r)
            break
        notas.append(f"video {v['video_id']} descartado como referencia: "
                     + ("sin grupo de rostro suficiente" if not r else "su rostro principal no aparece en otros videos"))
    verificar = False
    if elegido is None:  # nada se repite entre videos: usar el primero con grupo, y marcar
        for orden, v in enumerate(videos, 1):
            r = evaluar_candidato(v["video_id"], por_video, args.min_grupo)
            if r:
                elegido, verificar = (orden, v, r), True
                notas.append("ningún rostro se repite entre videos: identidad NO confirmada")
                break
    if elegido is None:
        print(f"   ! sin referencia posible para {pid}")
        return {"persona_id": pid, "video_id": "", "n_videos_persona": len(videos),
                "verificar_manual": 1, "notas": "; ".join(notas + ["sin rostro usable"])}, None
    orden, v, r = elegido
    if orden > 1:
        notas.append(f"se usó el video n.º {orden} en lugar del primero")
    destino = DATA / "referencias" / pid
    if destino.exists():
        shutil.rmtree(destino)
    destino.mkdir(parents=True)
    muestras = por_video[v["video_id"]]
    elegidas = elegir_imagenes(muestras, r["grupo"], r["centroide"])
    guardar_imagenes(RAIZ / v["archivo"], elegidas, destino)
    wav = DATA / "audio" / pid / f"{v['video_id']}.wav"
    if not wav.exists():
        extraer_audio(RAIZ / v["archivo"], wav)
    voz, t_voz, ratio = elegir_voz(RAIZ / v["archivo"], wav, vad, muestras, r["grupo"], rostros, r["centroide"])
    if voz is not None:
        escribir_wav(destino / "voz.wav", voz)
    else:
        notas.append("no se encontró tramo de 3 s de habla con el rostro en pantalla")
        verificar = True
    fila = {
        "persona_id": pid, "video_id": v["video_id"], "orden_en_persona": orden,
        "n_videos_persona": len(videos), "tam_grupo": len(r["grupo"]),
        "videos_con_apoyo": r["apoyo"],
        "sim_media_otros_videos": round(r["sim_otros"], 3) if r["sim_otros"] else "",
        "imagenes_t_s": " ".join(f"{m['t']:.1f}" for m in elegidas),
        "voz_inicio_s": round(t_voz, 2) if t_voz is not None else "",
        "voz_ratio_habla": round(ratio, 3) if ratio is not None else "",
        "verificar_manual": int(verificar), "notas": "; ".join(notas),
    }
    print(f"   -> referencia {v['video_id']} (grupo {len(r['grupo'])} imgs, apoyo en "
          f"{r['apoyo']}/{len(videos) - 1} otros videos); voz desde {t_voz}")
    return fila, r["centroide"]


def hoja_referencias(previas: dict, columnas: int = 6, lado: int = 220) -> Path | None:
    """Cuadrícula con ref_1.jpg de cada persona y 'persona_id nombre' debajo (verificación visual rápida).

    Recorta alrededor del rostro (YuNet) para que se vea grande. Las personas con verificar_manual=1
    llevan el texto en rojo y la marca 'VERIFICAR'.
    """
    from PIL import Image, ImageDraw, ImageFont
    nombres = {p["persona_id"]: p["nombre"] for p in leer_csv(RAIZ / "personas.csv")}
    pids = sorted(nombres)
    rostros = cargar_detector()
    try:
        fuente = ImageFont.truetype("arial.ttf", 15)
        fuente_b = ImageFont.truetype("arialbd.ttf", 15)
    except OSError:
        fuente = fuente_b = ImageFont.load_default()
    alto_txt = 44
    filas_n = (len(pids) + columnas - 1) // columnas
    hoja = Image.new("RGB", (columnas * lado, filas_n * (lado + alto_txt)), "white")
    d = ImageDraw.Draw(hoja)
    for i, pid in enumerate(pids):
        x0, y0 = (i % columnas) * lado, (i // columnas) * (lado + alto_txt)
        ruta = DATA / "referencias" / pid / "ref_1.jpg"
        verificar = str(previas.get(pid, {}).get("verificar_manual", "")) == "1"
        if ruta.exists():
            img = cv2.imread(str(ruta))
            h, w = img.shape[:2]
            caras = rostros.detectar(img)
            if len(caras):
                x, y, cw, ch = max(caras, key=lambda c: c[2] * c[3])[:4]
                cx, cy, m = x + cw / 2, y + ch / 2, max(cw, ch) * 1.8
                a, b = int(max(cx - m / 2, 0)), int(max(cy - m / 2, 0))
                img = img[b:int(min(cy + m / 2, h)), a:int(min(cx + m / 2, w))]
            img = cv2.resize(img, (lado - 8, lado - 8))
            hoja.paste(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), (x0 + 4, y0 + 4))
        else:
            d.rectangle([x0 + 4, y0 + 4, x0 + lado - 4, y0 + lado - 4], outline="#bbbbbb")
            d.text((x0 + 60, y0 + lado // 2 - 8), "sin referencia", fill="#888888", font=fuente)
        color = "#c0392b" if verificar or not ruta.exists() else "#191919"
        d.text((x0 + 6, y0 + lado + 2), f"{pid}" + ("  VERIFICAR" if verificar else ""), fill=color, font=fuente_b)
        d.text((x0 + 6, y0 + lado + 21), nombres[pid], fill=color, font=fuente)
    destino = DATA / "referencias" / "hoja_referencias.jpg"
    hoja.save(destino, quality=92)
    return destino


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--personas", nargs="*")
    ap.add_argument("--paso", type=float, default=3.0, help="segundos entre imágenes muestreadas")
    ap.add_argument("--area-min", type=float, default=0.04, help="área mínima del rostro para referencia")
    ap.add_argument("--score-min", type=float, default=0.9, help="confianza mínima de YuNet")
    ap.add_argument("--min-grupo", type=int, default=5, help="imágenes mínimas del grupo elegido")
    ap.add_argument("--forzar", action="store_true", help="rehacer aunque ya existan referencias")
    ap.add_argument("--procesos", type=int, default=1, help="personas en paralelo")
    ap.add_argument("--solo-hoja", action="store_true", help="solo regenerar data/referencias/hoja_referencias.jpg")
    args = ap.parse_args()

    filas = [f for f in leer_csv(DATA / "metadatos.csv") if f["archivo"] and (RAIZ / f["archivo"]).exists()]
    personas = sorted({f["persona_id"] for f in filas})
    if args.personas:
        personas = [p for p in personas if p in args.personas]
    ruta_csv = DATA / "videos_referencia.csv"
    previas = {f["persona_id"]: f for f in leer_csv(ruta_csv)} if ruta_csv.exists() else {}
    if args.solo_hoja:
        print(f"Escrita {hoja_referencias(previas).relative_to(RAIZ)}")
        return

    pendientes = []
    for pid in personas:
        if pid in previas and previas[pid].get("video_id") and not args.forzar:
            print(f"[{pid}] ya tiene referencia ({previas[pid]['video_id']}); usa --forzar para rehacer")
            continue
        pendientes.append((pid, [f for f in filas if f["persona_id"] == pid]))
    centroides = {}
    trabajos = [(pid, videos, args) for pid, videos in pendientes]
    if args.procesos > 1 and len(trabajos) > 1:
        with Pool(min(args.procesos, len(trabajos)), initializer=_iniciar_worker) as pool:
            resultados = pool.map(_procesar_persona_worker, trabajos, chunksize=1)
    else:
        _iniciar_worker()
        resultados = [_procesar_persona_worker(t) for t in trabajos]
    for (pid, _, _), (fila, c, log) in zip(trabajos, resultados):
        print(log, flush=True)
        previas[pid] = fila
        if c is not None:
            centroides[pid] = c

    # conflicto entre personas: dos referencias que parecen la misma cara
    # (se comparan TODAS las referencias guardadas, no solo las de esta corrida)
    from filtrar import embeddings_referencia
    rostros = cargar_detector()
    for pid in previas:
        if pid not in centroides and (DATA / "referencias" / pid).exists():
            e = embeddings_referencia(rostros, pid)
            if e is not None:
                centroides[pid] = e
    pids = sorted(centroides)
    for i in range(len(pids)):
        for j in range(i + 1, len(pids)):
            s = float(np.dot(centroides[pids[i]], centroides[pids[j]]))
            if s >= UMBRAL:
                for p in (pids[i], pids[j]):
                    if f"(cos {s:.2f})" in previas[p].get("notas", ""):
                        continue
                    previas[p]["verificar_manual"] = 1
                    previas[p]["notas"] = (previas[p].get("notas", "") + f"; referencia parecida a la de "
                                           f"{pids[j] if p == pids[i] else pids[i]} (cos {s:.2f})").strip("; ")
                print(f"   ! {pids[i]} y {pids[j]} tienen referencias parecidas (cos {s:.2f})")

    with ruta_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        w.writeheader()
        for pid in sorted(previas):
            w.writerow({k: previas[pid].get(k, "") for k in CAMPOS})
    print(f"\nEscrito {ruta_csv.relative_to(RAIZ)}")
    print(f"Escrita {hoja_referencias(previas).relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
