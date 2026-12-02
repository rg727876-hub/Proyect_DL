"""Verifica que no haya fuga de datos ni duplicados entre train, val y test.

Comprueba, sobre los clips reales y los falsos:
  1. Cada persona aparece en un solo split.
  2. Cada video fuente aparece en un solo split (y en una sola persona).
  3. El video de referencia de cada persona no se usa para clips.
  4. Las ventanas de un mismo video no se solapan en el tiempo.
  5. Cada falso está en el mismo split que su clip original, y la otra persona usada
     (rostro o voz) también es de ese split.
  6. (--hash) No hay clips casi idénticos entre splits: hash perceptual (dHash 64 bits)
     de la imagen central; distancia de Hamming <= 4 se reporta como duplicado.

Escribe datos/verificacion_fugas.json. Sale con código 1 si encuentra problemas.

Uso:
  python verificar_fugas.py
  python verificar_fugas.py --hash --referencias datos/dataset_v3/videos_referencia.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from comun import RAIZ, cargar_config, leer_csv, ruta


def dhash(video: Path) -> int | None:
    import cv2
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n // 2))
    ok, img = cap.read()
    cap.release()
    if not ok:
        return None
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 8))
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hash", action="store_true", help="buscar clips casi idénticos entre splits")
    ap.add_argument("--referencias", help="videos_referencia.csv (por defecto el de dataset_v3 si existe)")
    args = ap.parse_args()

    cfg = cargar_config()
    reales = leer_csv(ruta(cfg, "manifiesto"))
    p_falsos = RAIZ / "datos" / "manifiesto_falsos.csv"
    falsos = leer_csv(p_falsos) if p_falsos.exists() else []
    problemas = defaultdict(list)
    for k in ("persona_en_varios_splits", "video_en_varios_splits", "video_en_varias_personas",
              "video_de_referencia_usado_en_clips", "ventanas_solapadas",
              "falso_en_otro_split_que_su_original", "falso_usa_persona_de_otro_split"):
        problemas[k] = []
    if args.hash:
        problemas["clips_casi_identicos_entre_splits"] = []

    split_persona, split_video, persona_video = defaultdict(set), defaultdict(set), defaultdict(set)
    for m in reales:
        split_persona[m["persona_id"]].add(m["split"])
        split_video[m["video_id"]].add(m["split"])
        persona_video[m["video_id"]].add(m["persona_id"])
    problemas["persona_en_varios_splits"] = [p for p, s in split_persona.items() if len(s) > 1]
    problemas["video_en_varios_splits"] = [v for v, s in split_video.items() if len(s) > 1]
    problemas["video_en_varias_personas"] = [v for v, s in persona_video.items() if len(s) > 1]

    ref_csv = Path(args.referencias) if args.referencias else RAIZ / "datos" / "dataset_v3" / "videos_referencia.csv"
    if ref_csv.exists():
        refs = {f["video_id"] for f in leer_csv(ref_csv) if f.get("video_id")}
        problemas["video_de_referencia_usado_en_clips"] = sorted(refs & set(split_video))
    else:
        print(f"(sin {ref_csv.name}: no se verificó el punto 3)")

    por_video = defaultdict(list)
    for m in reales:
        por_video[m["video_id"]].append(float(m["inicio_s"]))
    seg = cfg["ventana"]["segundos"]
    for v, ts in por_video.items():
        ts.sort()
        for a, b in zip(ts, ts[1:]):
            if b - a < seg - 1e-6:
                problemas["ventanas_solapadas"].append(f"{v}@{a}-{b}")

    split_de_persona = {p: next(iter(s)) for p, s in split_persona.items()}
    split_de_clip = {m["clip_id"]: m["split"] for m in reales}
    for f in falsos:
        meta = json.loads(f["meta"])
        if split_de_clip.get(f["clip_base"]) != f["split"]:
            problemas["falso_en_otro_split_que_su_original"].append(f["clip_id"])
        for clave in ("persona_rostro", "persona_voz", "persona_reclamada"):
            if split_de_persona.get(meta[clave], f["split"]) != f["split"]:
                problemas["falso_usa_persona_de_otro_split"].append(f"{f['clip_id']} ({clave}={meta[clave]})")

    if args.hash:
        # caché: se puede cortar y volver a correr sin recalcular los hashes ya hechos
        p_cache = RAIZ / "datos" / "cache_dhash.json"
        cache = json.loads(p_cache.read_text(encoding="utf-8")) if p_cache.exists() else {}
        hashes = []
        for i, m in enumerate(reales):
            if m["clip_id"] not in cache:
                cache[m["clip_id"]] = dhash(RAIZ / m["ruta"])
                if i % 200 == 0:
                    p_cache.write_text(json.dumps(cache), encoding="utf-8")
                    print(f"  hash {i}/{len(reales)}", flush=True)
            h = cache[m["clip_id"]]
            if h is not None:
                hashes.append((h, m["split"], m["clip_id"]))
        p_cache.write_text(json.dumps(cache), encoding="utf-8")
        for i in range(len(hashes)):
            for j in range(i + 1, len(hashes)):
                if hashes[i][1] != hashes[j][1] and bin(hashes[i][0] ^ hashes[j][0]).count("1") <= 4:
                    problemas["clips_casi_identicos_entre_splits"].append(f"{hashes[i][2]} ~ {hashes[j][2]}")

    resumen = {k: {"n": len(v), "ejemplos": v[:10]} for k, v in problemas.items()}
    resumen["_totales"] = {"clips_reales": len(reales), "falsos": len(falsos), "personas": len(split_persona),
                           "videos": len(split_video), "hash_revisado": args.hash}
    (RAIZ / "datos" / "verificacion_fugas.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")
    hay = sum(len(v) for v in problemas.values())
    for k, v in problemas.items():
        print(f"{'OK ' if not v else '!! '} {k}: {len(v)}")
    print("Sin fugas detectadas." if hay == 0 else f"\n{hay} problemas: ver datos/verificacion_fugas.json")
    sys.exit(1 if hay else 0)


if __name__ == "__main__":
    main()
