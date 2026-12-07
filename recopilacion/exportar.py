"""Paquete portable para entrenar en otra máquina (con GPU).

Corta cada ventana de data/ventanas_balanceadas.csv en un clip de 2 s (video +
audio) y arma una carpeta autocontenida que se copia tal cual a la máquina de
entrenamiento:

  data/dataset_v3/
    clips/<split>/<persona_id>/<video_id>_<inicio>.mp4   2 s, 25 fps, H.264, audio AAC mono 16 kHz
    manifest.csv            ruta, split, persona_id, video_id, inicio_s, fin_s, etiqueta (0 = real), ...
    personas.csv, particion.csv, particion_resumen.json, resumen_limpieza.json, eda_resumen.json
    referencias/<persona_id>/ref_1..3.jpg, voz.wav
    README_ENTRENAMIENTO.md (se copia desde recopilacion/README_ENTRENAMIENTO.md)
    cargar_dataset.py       ejemplo de Dataset de PyTorch (no se ejecuta aquí)

Las ventanas se cortan con re-codificación (corte exacto, no por keyframe) y
fps/audio homogéneos, para que el modelo no aprenda diferencias de formato.

Ejemplo:
  python exportar.py --procesos 12
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imageio_ffmpeg
import pandas as pd

RAIZ = Path(__file__).resolve().parent
DATA = RAIZ / "data"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def cortar(trabajo) -> tuple[str, bool, str]:
    origen, destino, inicio, dur = trabajo
    if destino.exists() and destino.stat().st_size > 0:
        return str(destino), True, "ya existía"
    destino.parent.mkdir(parents=True, exist_ok=True)
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-ss", f"{inicio:.3f}", "-i", str(origen), "-t", f"{dur:.3f}",
           "-r", "25", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "64k", "-ac", "1", "-ar", "16000", "-movflags", "+faststart", str(destino)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return str(destino), r.returncode == 0, r.stderr.strip()[:200]


def main() -> None:
    if (DATA/'preparacion_75/manifiesto_provisional.csv').exists():
        raise SystemExit('La ampliación de 75 personas se exporta con exportar_dataset75_validado.py y sus revisiones; este exportador heredado no aprueba candidatos como reales.')
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--procesos", type=int, default=8)
    ap.add_argument("--salida", default=str(DATA / "dataset_v3"))
    args = ap.parse_args()
    salida = Path(args.salida)

    v = pd.read_csv(DATA / "ventanas_balanceadas.csv")
    meta = pd.read_csv(DATA / "metadatos.csv", dtype=str).fillna("")
    archivo = dict(zip(meta["video_id"], meta["archivo"]))
    trabajos, filas = [], []
    for r in v.itertuples():
        rel = Path("clips") / r.particion / r.persona_id / f"{r.video_id}_{r.inicio_s:07.2f}.mp4"
        trabajos.append((RAIZ / archivo[r.video_id], salida / rel, float(r.inicio_s), float(r.fin_s - r.inicio_s)))
        filas.append({"ruta": rel.as_posix(), "split": r.particion, "persona_id": r.persona_id,
                      "video_id": r.video_id, "inicio_s": r.inicio_s, "fin_s": r.fin_s,
                      "etiqueta": 0, "clase": "real", "origen": r.origen,
                      "ratio_habla": r.ratio_habla, "sim_identidad": r.sim_identidad})
    print(f"Cortando {len(trabajos)} clips con {args.procesos} procesos ffmpeg ...", flush=True)
    errores = []
    with ThreadPoolExecutor(args.procesos) as ex:
        for i, (ruta, ok, msg) in enumerate(ex.map(cortar, trabajos), 1):
            if not ok:
                errores.append((ruta, msg))
            if i % 250 == 0:
                print(f"  {i}/{len(trabajos)}", flush=True)
    malos = {Path(e[0]) for e in errores}
    filas = [f for f in filas if salida / f["ruta"] not in malos]
    with (salida / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)

    for origen, destino in [(RAIZ / "personas.csv", "personas.csv"), (DATA / "particion.csv", "particion.csv"),
                            (DATA / "particion_resumen.json", "particion_resumen.json"),
                            (DATA / "resumen_limpieza.json", "resumen_limpieza.json"),
                            (DATA / "eda" / "resumen.json", "eda_resumen.json"),
                            (DATA / "videos_referencia.csv", "videos_referencia.csv"),
                            (DATA / "metadatos.csv", "metadatos.csv"),
                            (RAIZ / "README_ENTRENAMIENTO.md", "README_ENTRENAMIENTO.md"),
                            (RAIZ / "cargar_dataset.py", "cargar_dataset.py")]:
        if origen.exists():
            shutil.copy2(origen, salida / destino)
    if (salida / "referencias").exists():
        shutil.rmtree(salida / "referencias")
    shutil.copytree(DATA / "referencias", salida / "referencias")

    m = pd.DataFrame(filas)
    resumen = {"clips": len(m), "errores": len(errores), "por_split": m.groupby("split").size().to_dict(),
               "personas_por_split": m.groupby("split")["persona_id"].nunique().to_dict(),
               "mb": round(sum(p.stat().st_size for p in (salida / "clips").rglob("*.mp4")) / 2**20, 1)}
    (salida / "exportacion.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(resumen, indent=2, ensure_ascii=False))
    for e in errores[:10]:
        print("  ! error:", e)


if __name__ == "__main__":
    main()
