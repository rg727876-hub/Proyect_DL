"""Paso 0 (en la laptop, sin GPU): exporta las ventanas válidas como clips de 2 s.

Lee los resultados del pipeline de recopilación y deja en entrenamiento/datos/:
  clips/<split>/<persona_id>/<clip_id>.mp4   (2 s, H.264 + AAC, máx. 720p)
  referencias/<persona_id>/ref_*.jpg, voz.wav
  manifiesto.csv   (una fila por clip real, con su split y sus etiquetas)
  personas.csv     (copia con nombre y si tiene deepfake reportado)

Después se copia la carpeta entrenamiento/ completa a la máquina con GPU.

Uso:
  python 00_exportar_clips.py --recopilacion ../recopilacion
  python 00_exportar_clips.py --recopilacion ../recopilacion --max-por-persona 300
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from comun import RAIZ, cargar_config, escribir_csv, ffmpeg, leer_csv, ruta


def split_por_persona(data: Path) -> dict[str, str]:
    """Lee particion.csv (columnas persona_id + split/particion/conjunto)."""
    filas = leer_csv(data / "particion.csv")
    if not filas:
        raise SystemExit("data/particion.csv está vacío: corre primero particion.py")
    col = next((c for c in ("split", "particion", "conjunto", "partition") if c in filas[0]), None)
    if col is None:
        raise SystemExit(f"particion.csv no tiene columna de split; columnas: {list(filas[0])}")
    normal = {"train": "train", "entrenamiento": "train", "val": "val", "validacion": "val",
              "validación": "val", "test": "test", "prueba": "test"}
    return {f["persona_id"]: normal.get(f[col].strip().lower(), f[col].strip().lower())
            for f in filas if f.get(col)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recopilacion", required=True, help="carpeta recopilacion/ del pipeline")
    ap.add_argument("--max-por-persona", type=int, default=300,
                    help="tope de clips por persona en train (val/test sin tope)")
    ap.add_argument("--semilla", type=int, default=42)
    args = ap.parse_args()

    cfg = cargar_config()
    rec = Path(args.recopilacion).resolve()
    data = rec / "data"
    if (data/'preparacion_75/manifiesto_provisional.csv').exists():
        raise SystemExit('Exporta primero dataset75_validado con las revisiones y usa 00_importar_dataset_v3.py; esta alternativa no activa clips pendientes de la ampliación.')
    destino_clips = ruta(cfg, "clips")
    destino_refs = ruta(cfg, "referencias")
    seg = cfg["ventana"]["segundos"]

    splits = split_por_persona(data)
    videos = {f["video_id"]: f for f in leer_csv(data / "metadatos.csv")}
    ventanas = leer_csv(data / "ventanas.csv")
    personas = {p["persona_id"]: p for p in leer_csv(rec / "personas.csv")}

    # tope por persona en train (aleatorio, reproducible)
    rng = random.Random(args.semilla)
    por_persona = defaultdict(list)
    for v in ventanas:
        if v["persona_id"] in splits:
            por_persona[v["persona_id"]].append(v)
    elegidas = []
    for pid, vs in sorted(por_persona.items()):
        if splits[pid] == "train" and len(vs) > args.max_por_persona:
            vs = rng.sample(vs, args.max_por_persona)
        elegidas.extend(vs)

    manifiesto, errores = [], 0
    for i, v in enumerate(sorted(elegidas, key=lambda x: (x["persona_id"], x["video_id"], float(x["inicio_s"])))):
        pid, vid = v["persona_id"], v["video_id"]
        inicio = float(v["inicio_s"])
        split = splits[pid]
        clip_id = f"{pid}_{vid}_{int(round(inicio * 100)):07d}"
        salida = destino_clips / split / pid / f"{clip_id}.mp4"
        fuente = rec / videos[vid]["archivo"]
        if not salida.exists():
            salida.parent.mkdir(parents=True, exist_ok=True)
            try:
                ffmpeg("-ss", f"{inicio:.3f}", "-i", str(fuente), "-t", f"{seg:.3f}",
                       "-vf", "scale=-2:'min(720,ih)'", "-r", "25",
                       "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
                       "-c:a", "aac", "-ar", "16000", "-ac", "1", str(salida))
            except Exception as e:  # noqa: BLE001
                errores += 1
                print(f"  ! {clip_id}: {e}")
                continue
        meta = {"rostro_manipulado": False, "audio_manipulado": False, "metodo_rostro": None,
                "metodo_audio": None, "region_rostro": None, "labios_resincronizados": False,
                "persona_reclamada": pid, "persona_rostro": pid, "persona_voz": pid}
        manifiesto.append({
            "clip_id": clip_id, "persona_id": pid, "split": split, "origen": "real",
            "fuente": "A", "video_id": vid, "inicio_s": inicio, "clip_base": clip_id,
            "ruta": salida.relative_to(RAIZ).as_posix(), "meta": json.dumps(meta, ensure_ascii=False),
        })
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(elegidas)} clips")

    # referencias de las personas con split
    for pid in splits:
        o = data / "referencias" / pid
        if o.exists():
            d = destino_refs / pid
            d.mkdir(parents=True, exist_ok=True)
            for f in o.iterdir():
                if f.suffix.lower() in (".jpg", ".png", ".wav"):
                    shutil.copy2(f, d / f.name)

    escribir_csv(ruta(cfg, "manifiesto"), manifiesto)
    escribir_csv(RAIZ / "datos" / "personas.csv",
                 [dict(personas.get(p, {"persona_id": p}), split=s) for p, s in sorted(splits.items())])
    cuenta = Counter(m["split"] for m in manifiesto)
    print(f"\nClips exportados: {len(manifiesto)} ({dict(cuenta)}); errores: {errores}")
    print(f"Personas por split: {dict(Counter(splits.values()))}")


if __name__ == "__main__":
    main()
