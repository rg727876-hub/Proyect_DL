"""Paso 6: tabla comparativa de estrategias (para la sección de resultados del informe).

Lee salidas/*/metricas_<split>.json y estrategia.json, y escribe:
  salidas/comparacion_<split>.csv y .md   (una fila por corrida)
  salidas/comparacion_<split>.png         (exactitud factual y alucinación por estrategia)

Uso:
  python 06_comparar.py --split val
"""

from __future__ import annotations

import argparse
import json

from comun import RAIZ, cargar_config, escribir_csv

COLUMNAS = ["exactitud_factual", "tasa_alucinacion", "cobertura", "exactitud_conclusion",
            "exactitud_auxiliar", "rouge_l"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    args = ap.parse_args()
    cfg = cargar_config()
    base = RAIZ / cfg["rutas"]["salida_entrenamiento"]
    filas = []
    for m in sorted(base.glob(f"*/metricas_{args.split}.json")):
        met = json.loads(m.read_text(encoding="utf-8"))
        info_p = m.parent / "estrategia.json"
        info = json.loads(info_p.read_text(encoding="utf-8")) if info_p.exists() else {}
        g = met["global"]
        fila = {"corrida": m.parent.name, "estrategia": met.get("estrategia", info.get("estrategia", "?")),
                "param_entrenables_M": round(info.get("parametros_entrenables", 0) / 1e6, 2), "muestras": g["muestras"]}
        fila.update({c: (round(g[c], 4) if isinstance(g.get(c), float) else g.get(c)) for c in COLUMNAS})
        if "fuente_C" in met:
            fila["exactitud_factual_fuente_C"] = round(met["fuente_C"]["exactitud_factual"], 4)
        filas.append(fila)
    if not filas:
        raise SystemExit(f"No hay metricas_{args.split}.json en {base}")
    campos = list(dict.fromkeys(k for f in filas for k in f))
    escribir_csv(base / f"comparacion_{args.split}.csv", filas, campos)
    md = ["| " + " | ".join(campos) + " |", "|" + "---|" * len(campos)]
    md += ["| " + " | ".join(str(f.get(c, "")) for c in campos) + " |" for f in filas]
    (base / f"comparacion_{args.split}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        x = np.arange(len(filas))
        fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(filas)), 3.8))
        ax.bar(x - 0.2, [f["exactitud_factual"] for f in filas], 0.4, label="exactitud factual")
        ax.bar(x + 0.2, [f["tasa_alucinacion"] for f in filas], 0.4, label="tasa de alucinación")
        ax.set_xticks(x, [f["estrategia"] for f in filas]); ax.set_ylim(0, 1); ax.legend()
        ax.set_title(f"Comparación de estrategias ({args.split})")
        fig.tight_layout(); fig.savefig(base / f"comparacion_{args.split}.png", dpi=150)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
