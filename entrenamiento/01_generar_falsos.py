"""Paso 1: genera falsos controlados a partir de los clips reales, con código PROPIO del grupo.

No usa herramientas ni modelos de terceros para fabricar los falsos: solo OpenCV (operaciones
de imagen clásicas), numpy y ffmpeg. Variantes, elegidas al azar por clip (con semilla):

  rostro_pegado         el rostro de la foto de referencia de OTRA persona del mismo split se
                        alinea con los 5 puntos faciales del clip (transformación de similitud),
                        se iguala el color (LAB) y se mezcla con clonación de Poisson
                        (cv2.seamlessClone) en cada imagen. La persona reclamada es la otra;
                        la voz sigue siendo la original (no coincide con la reclamada).
  voz_sustituida        el audio se reemplaza por el de un clip real de OTRA persona del mismo
                        split; los labios quedan desincronizados.
  audio_desfasado       el audio de la misma persona se desplaza 0,4–1,0 s (rotación circular):
                        la voz es real, pero no corresponde a lo que se ve.
  suplantacion_propia   rostro pegado de otra persona + audio tomado de OTRO clip real de esa
                        misma persona: se suplanta rostro y voz (rostro y audio manipulados).

Cada falso hereda el split de su clip y la otra persona siempre es del mismo split, para que
no haya fuga entre train/val/test. Las etiquetas exactas (qué, con qué método y de quién)
quedan en la columna `meta` y son la base de los informes de referencia (paso 2).

Recodificación común: cada falso y cada clip real pasan por la MISMA recodificación final
(H.264, CRF y fps de config.yaml, audio AAC mono 16 kHz). Los reales recodificados quedan en
datos/reales_norm/ y el paso 2 los usa. Así el modelo no puede separar reales de falsos por el códec.

Uso:
  python 01_generar_falsos.py                    # todo el manifiesto
  python 01_generar_falsos.py --limite 20        # prueba rápida
  python 01_generar_falsos.py --simular          # copia los clips y solo escribe etiquetas
                                                 # (para probar el kit; NUNCA para entrenar)
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from comun import (RAIZ, Rostros, ajustar_largo, audio_de_video, cargar_config, escribir_csv, escribir_wav,
                   ffmpeg, leer_csv, ruta)

VARIANTES = ["rostro_pegado", "voz_sustituida", "audio_desfasado", "suplantacion_propia"]


def pegar_rostro(rostros: Rostros, img_fuente: Path, video: Path, salida_sin_audio: Path) -> int:
    """Montaje propio: pega el rostro de img_fuente sobre el rostro de cada imagen del video.

    Devuelve cuántas imágenes se modificaron (0 = no se detectó rostro)."""
    import cv2
    src = cv2.imread(str(img_fuente))
    cs = rostros.principal(src)
    if cs is None:
        raise RuntimeError(f"sin rostro en {img_fuente}")
    pts_src = cs[4:14].reshape(5, 2).astype(np.float32)  # ojos, nariz y comisuras
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(str(salida_sin_audio), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    hechas = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        c = rostros.principal(img)
        if c is not None:
            pts = c[4:14].reshape(5, 2).astype(np.float32)
            M, _ = cv2.estimateAffinePartial2D(pts_src, pts, method=cv2.LMEDS)
            if M is not None:
                pegado = cv2.warpAffine(src, M, (w, h), borderMode=cv2.BORDER_REFLECT)
                x, y, cw, ch = [float(v) for v in c[:4]]
                centro = (int(np.clip(x + cw / 2, 2, w - 3)), int(np.clip(y + ch * 0.55, 2, h - 3)))
                ejes = (max(2, int(cw * 0.40)), max(2, int(ch * 0.50)))
                mascara = np.zeros((h, w), np.uint8)
                cv2.ellipse(mascara, centro, ejes, 0, 0, 360, 255, -1)
                # corrección de color: igualar media y desviación en LAB dentro de la máscara
                lab_p = cv2.cvtColor(pegado, cv2.COLOR_BGR2LAB).astype(np.float32)
                lab_i = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
                m = mascara > 0
                for k in range(3):
                    mp, sp = lab_p[..., k][m].mean(), lab_p[..., k][m].std() + 1e-5
                    mi, si = lab_i[..., k][m].mean(), lab_i[..., k][m].std() + 1e-5
                    lab_p[..., k] = (lab_p[..., k] - mp) * (si / sp) + mi
                pegado = cv2.cvtColor(np.clip(lab_p, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
                ys, xs = np.nonzero(mascara)
                cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2  # centro del recuadro
                try:
                    img = cv2.seamlessClone(pegado, img, mascara, (int(cx), int(cy)), cv2.NORMAL_CLONE)
                    hechas += 1
                except cv2.error:
                    pass
        out.write(img)
    cap.release()
    out.release()
    return hechas


class Generador:
    def __init__(self, cfg: dict, simular: bool):
        self.cfg, self.simular = cfg, simular
        self.sr, self.seg = cfg["ventana"]["sr"], cfg["ventana"]["segundos"]
        self._rostros = None

    def _rostros_(self) -> Rostros:
        if self._rostros is None:
            self._rostros = Rostros(ruta(self.cfg, "modelos_opencv"))
        return self._rostros

    def reemplazar_audio(self, video: Path, audio: Path, salida: Path) -> None:
        ffmpeg("-i", str(video), "-i", str(audio), "-map", "0:v", "-map", "1:a",
               "-c:v", "copy", "-c:a", "aac", "-ar", str(self.sr), "-ac", "1", "-shortest", str(salida))

    def rostro_pegado(self, img_fuente: Path, video: Path, salida: Path) -> None:
        if self.simular:
            shutil.copy2(video, salida)
            return
        sin_audio = salida.with_suffix(".sinaudio.mp4")
        if pegar_rostro(self._rostros_(), img_fuente, video, sin_audio) == 0:
            raise RuntimeError("no se detectó rostro en el clip")
        ffmpeg("-i", str(sin_audio), "-i", str(video), "-map", "0:v", "-map", "1:a", "-c:v", "libx264",
               "-crf", "18", "-c:a", "aac", "-shortest", str(salida))
        sin_audio.unlink(missing_ok=True)

    def audio_de_otro_clip(self, video: Path, video_otro: Path, wav: Path, salida: Path) -> None:
        if self.simular:
            shutil.copy2(video, salida)
            return
        escribir_wav(wav, ajustar_largo(audio_de_video(video_otro, self.sr), int(self.seg * self.sr)))
        self.reemplazar_audio(video, wav, salida)

    def audio_desfasado(self, video: Path, wav: Path, salida: Path, rng: random.Random) -> float:
        corrimiento = rng.uniform(0.4, 1.0)
        if self.simular:
            shutil.copy2(video, salida)
            return corrimiento
        a = ajustar_largo(audio_de_video(video, self.sr), int(self.seg * self.sr))
        escribir_wav(wav, np.roll(a, int(corrimiento * self.sr)))
        self.reemplazar_audio(video, wav, salida)
        return corrimiento

    def normalizar(self, entrada: Path, salida: Path) -> None:
        """Recodificación común para reales y falsos (evita el atajo por compresión)."""
        r = self.cfg["falsos"]["recodificacion"]
        salida.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg("-i", str(entrada), "-c:v", "libx264", "-crf", str(r["crf"]), "-preset", "veryfast",
               "-r", str(r["fps"]), "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", str(self.sr), "-ac", "1",
               "-t", f"{self.seg:.3f}", str(salida))


def meta_base(pid: str) -> dict:
    return {"rostro_manipulado": False, "audio_manipulado": False, "metodo_rostro": None,
            "metodo_audio": None, "region_rostro": None, "labios_resincronizados": False,
            "persona_reclamada": pid, "persona_rostro": pid, "persona_voz": pid}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limite", type=int, default=0, help="procesar solo N clips reales")
    ap.add_argument("--simular", action="store_true", help="probar el kit sin generar falsos (no entrenar con esto)")
    args = ap.parse_args()

    cfg = cargar_config()
    rng = random.Random(cfg["falsos"]["semilla"])
    refs = ruta(cfg, "referencias")
    destino = ruta(cfg, "falsos")
    reales = [m for m in leer_csv(ruta(cfg, "manifiesto")) if m["origen"] == "real"]
    personas_split, clips_por_persona = defaultdict(set), defaultdict(list)
    for m in reales:  # con todo el manifiesto, aunque se use --limite
        personas_split[m["split"]].add(m["persona_id"])
        clips_por_persona[m["persona_id"]].append(m)
    if args.limite:
        reales = reales[: args.limite]

    g = Generador(cfg, args.simular)
    salida_csv = RAIZ / "datos" / "manifiesto_falsos.csv"
    hechos = {f["clip_id"]: f for f in leer_csv(salida_csv)} if salida_csv.exists() else {}
    cuenta, fallos = Counter(), Counter()
    tmp = destino / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)

    for i, m in enumerate(reales):
        pid, split, clip = m["persona_id"], m["split"], RAIZ / m["ruta"]
        otras = sorted(personas_split[split] - {pid})
        elegir = [v for v, p in cfg["falsos"]["variantes"].items() if rng.random() < p]
        if not otras:
            elegir = [v for v in elegir if v == "audio_desfasado"]
        otra = rng.choice(otras) if otras else None
        real_norm = RAIZ / "datos" / "reales_norm" / split / f"{m['clip_id']}.mp4"
        if not real_norm.exists():
            g.normalizar(clip, real_norm)
        for var in elegir:
            fid = f"{m['clip_id']}__{var}"
            if fid in hechos:
                continue
            final = destino / split / f"{fid}.mp4"
            final.parent.mkdir(parents=True, exist_ok=True)
            out = tmp / f"{fid}_crudo.mp4"
            meta = meta_base(pid)
            try:
                if var == "rostro_pegado":
                    g.rostro_pegado(refs / otra / "ref_1.jpg", clip, out)
                    meta.update(rostro_manipulado=True, region_rostro="rostro completo",
                                metodo_rostro="pegado de rostro con mezcla de Poisson (propio)",
                                persona_reclamada=otra, persona_rostro=otra)
                elif var == "voz_sustituida":
                    otro = rng.choice(clips_por_persona[otra])
                    g.audio_de_otro_clip(clip, RAIZ / otro["ruta"], tmp / f"{fid}.wav", out)
                    meta.update(audio_manipulado=True, persona_voz=otra, clip_voz=otro["clip_id"],
                                metodo_audio="sustitución por la voz de otra persona (propio)")
                elif var == "audio_desfasado":
                    corr = g.audio_desfasado(clip, tmp / f"{fid}.wav", out, rng)
                    meta.update(audio_manipulado=True, metodo_audio="desfase del audio (propio)",
                                desfase_s=round(corr, 3))
                elif var == "suplantacion_propia":
                    cara = tmp / f"{fid}_cara.mp4"
                    g.rostro_pegado(refs / otra / "ref_1.jpg", clip, cara)
                    otro = rng.choice(clips_por_persona[otra])
                    g.audio_de_otro_clip(cara, RAIZ / otro["ruta"], tmp / f"{fid}.wav", out)
                    cara.unlink(missing_ok=True)
                    meta.update(rostro_manipulado=True, audio_manipulado=True, region_rostro="rostro completo",
                                metodo_rostro="pegado de rostro con mezcla de Poisson (propio)",
                                metodo_audio="audio de otra grabación de la persona suplantada (propio)",
                                persona_reclamada=otra, persona_rostro=otra, persona_voz=otra,
                                clip_voz=otro["clip_id"])
                g.normalizar(out, final)
                out.unlink(missing_ok=True)
            except Exception as e:  # noqa: BLE001
                fallos[var] += 1
                print(f"  ! {fid}: {e}")
                continue
            if args.simular:
                meta["simulado"] = True
            hechos[fid] = {
                "clip_id": fid, "persona_id": meta["persona_reclamada"], "split": split, "origen": var,
                "fuente": "B", "video_id": m["video_id"], "inicio_s": m["inicio_s"], "clip_base": m["clip_id"],
                "ruta": final.relative_to(RAIZ).as_posix(), "meta": json.dumps(meta, ensure_ascii=False),
            }
            cuenta[var] += 1
        if (i + 1) % 50 == 0:
            escribir_csv(salida_csv, list(hechos.values()))
            print(f"  {i + 1}/{len(reales)} clips reales procesados; {dict(cuenta)}")

    escribir_csv(salida_csv, list(hechos.values()))
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nFalsos generados en esta corrida: {dict(cuenta)}; fallos: {dict(fallos)}")
    print(f"Total en {salida_csv.name}: {len(hechos)}")


if __name__ == "__main__":
    main()
