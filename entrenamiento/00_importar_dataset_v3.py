"""Paso 0 (alternativa a 00_exportar_clips.py): usa el paquete dataset_v3 ya exportado.

dataset_v3 lo genera la laptop (recopilacion/data/dataset_v3). Cópialo dentro de
entrenamiento/datos/dataset_v3 y corre:

  python 00_importar_dataset_v3.py --dataset datos/dataset_v3

Escribe datos/manifiesto.csv y datos/personas.csv con el formato del kit y copia las
referencias a datos/referencias/. No vuelve a cortar los clips.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from comun import RAIZ, cargar_config, escribir_csv, leer_csv, ruta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="carpeta dataset_v3")
    args = ap.parse_args()

    cfg = cargar_config()
    ds = Path(args.dataset)
    ds = (ds if ds.is_absolute() else RAIZ / ds).resolve()
    filas = leer_csv(ds / "manifest.csv")
    particion = {p["persona_id"]: p for p in leer_csv(ds / "particion.csv")}
    personas = {p["persona_id"]: p for p in leer_csv(ds / "personas.csv")}

    manifiesto = []
    for f in filas:
        pid = f["persona_id"]
        clip_id = f"{pid}_{f['video_id']}_{int(round(float(f['inicio_s']) * 100)):07d}"
        meta = {"rostro_manipulado": False, "audio_manipulado": False, "metodo_rostro": None,
                "metodo_audio": None, "region_rostro": None, "labios_resincronizados": False,
                "persona_reclamada": pid, "persona_rostro": pid, "persona_voz": pid}
        manifiesto.append({
            "clip_id": clip_id, "persona_id": pid, "split": f["split"], "origen": "real", "fuente": "A",
            "video_id": f["video_id"], "inicio_s": f["inicio_s"], "clip_base": clip_id,
            "ruta": Path(os.path.relpath(ds / f["ruta"], RAIZ)).as_posix(),
            "meta": json.dumps(meta, ensure_ascii=False),
        })
    escribir_csv(ruta(cfg, "manifiesto"), manifiesto)

    splits = {f["persona_id"]: f["split"] for f in filas}
    escribir_csv(RAIZ / "datos" / "personas.csv",
                 [dict(personas.get(p, {"persona_id": p}), split=s,
                       nombre=personas.get(p, particion.get(p, {})).get("nombre", p))
                  for p, s in sorted(splits.items())])

    destino = ruta(cfg, "referencias")
    for pid in splits:
        o = ds / "referencias" / pid
        if o.exists():
            (destino / pid).mkdir(parents=True, exist_ok=True)
            for a in o.iterdir():
                if a.suffix.lower() in (".jpg", ".png", ".wav"):
                    shutil.copy2(a, destino / pid / a.name)
        else:
            print(f"  ! {pid} no tiene referencias en el paquete")
    print(f"Clips: {len(manifiesto)} {dict(Counter(m['split'] for m in manifiesto))}")
    print(f"Personas por split: {dict(Counter(splits.values()))}")


if __name__ == "__main__":
    main()
