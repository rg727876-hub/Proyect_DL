"""Partición por identidad: cada persona va entera a train, val o test.

~70/15/15 de PERSONAS (no de ventanas), para que el modelo se evalúe con
rostros y voces que no vio al entrenar. Solo entran las personas con ventanas
aceptadas; las demás se listan como "sin_ventanas".

Estratificación (por deepfake_reportado de personas.csv):
  - val y test tienen al menos una persona con deepfake_reportado = "sí..."
    (sus deepfakes reales en circulación irán a test más adelante), y la
    proporción sí/no de cada split se acerca a la global.
  - Entre todas las asignaciones aleatorias (semilla 42) que cumplen eso, se
    elige la que deja val y test con ~15 % de las ventanas cada una y con la
    menor participación de la persona más grande dentro del split (que ninguno
    quede dominado por una sola persona).

Personas con menos de --min-ventanas-eval ventanas (20 por defecto) van siempre a
train: con tan pocas ventanas no sirven para evaluar.

Tope en train: como máximo --tope ventanas por persona (muestreo aleatorio con
semilla 42). val y test no se recortan. Resultado en data/ventanas_balanceadas.csv
(columnas de ventanas.csv + particion).

Escribe data/particion.csv, data/particion_resumen.json y data/ventanas_balanceadas.csv.

Ejemplo:
  python particion.py
  python particion.py --tope 300 --semilla 42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent
DATA = RAIZ / "data"


def leer_personas() -> pd.DataFrame:
    p = pd.read_csv(RAIZ / "personas.csv", sep=None, engine="python", dtype=str, encoding="utf-8-sig").fillna("")
    p["deepfake_si"] = p["deepfake_reportado"].str.strip().str.lower().str.startswith("sí") | \
        p["deepfake_reportado"].str.strip().str.lower().str.startswith("si")
    return p.set_index("persona_id")


def desbalance(conteo: pd.Series) -> dict:
    c = conteo[conteo > 0]
    if not len(c):
        return {}
    return {"personas": int(len(c)), "ventanas": int(c.sum()), "max": int(c.max()), "min": int(c.min()),
            "max_sobre_min": round(float(c.max() / c.min()), 2),
            "coef_variacion": round(float(c.std(ddof=0) / c.mean()), 3),
            "participacion_max_pct": round(float(100 * c.max() / c.sum()), 1),
            "persona_max": str(c.idxmax())}


def puntaje(asign: dict, conteo: pd.Series) -> float:
    total = conteo.sum()
    p = 0.0
    for split in ("val", "test"):
        ids = [k for k, v in asign.items() if v == split]
        n = conteo[ids].sum()
        p += abs(n / total - 0.15)                 # ~15 % de las ventanas
        p += 0.5 * (conteo[ids].max() / n)         # que no lo domine una sola persona
    return p


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tope", type=int, default=300, help="máximo de ventanas por persona en train")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--min-ventanas-eval", type=int, default=20,
                    help="personas con menos ventanas que esto van solo a train (muy pocas para evaluar)")
    ap.add_argument("--intentos", type=int, default=20000, help="asignaciones aleatorias a evaluar")
    args = ap.parse_args()

    personas = leer_personas()
    v = pd.read_csv(DATA / "ventanas.csv")
    conteo_todas = v.groupby("persona_id").size().reindex(personas.index, fill_value=0)
    conteo = conteo_todas[conteo_todas > 0]
    pocas = [p for p in conteo.index if conteo[p] < args.min_ventanas_eval]  # solo train
    n = len(conteo)
    n_val = max(1, round(0.15 * n))
    n_test = max(1, round(0.15 * n))
    si = [p for p in conteo.index if personas.loc[p, "deepfake_si"] and p not in pocas]
    no = [p for p in conteo.index if not personas.loc[p, "deepfake_si"] and p not in pocas]
    # cupos por estrato (proporcionales; al menos 1 "sí" en val y en test)
    frac_si = len(si) / (len(si) + len(no))
    si_val = min(max(1, round(n_val * frac_si)), len(si) // 2)
    si_test = min(max(1, round(n_test * frac_si)), len(si) - si_val)
    no_val, no_test = n_val - si_val, n_test - si_test
    if si_val < 1 or si_test < 1 or no_val + no_test > len(no):
        sys.exit("No hay suficientes personas con deepfake_reportado = sí (o sin él) para estratificar.")

    rng = np.random.default_rng(args.semilla)
    mejor, mejor_p = None, np.inf
    for _ in range(args.intentos):
        a_si, a_no = rng.permutation(si), rng.permutation(no)
        asign = {p: "train" for p in conteo.index}
        for p in a_si[:si_val]:
            asign[p] = "val"
        for p in a_si[si_val:si_val + si_test]:
            asign[p] = "test"
        for p in a_no[:no_val]:
            asign[p] = "val"
        for p in a_no[no_val:no_val + no_test]:
            asign[p] = "test"
        pt = puntaje(asign, conteo)
        if pt < mejor_p:
            mejor, mejor_p = asign, pt

    # tope por persona en train
    v["particion"] = v["persona_id"].map(mejor)
    partes = []
    for pid, g in v.groupby("persona_id", sort=True):
        if mejor[pid] == "train" and len(g) > args.tope:
            g = g.sample(n=args.tope, random_state=args.semilla).sort_values(["video_id", "inicio_s"])
        partes.append(g)
    bal = pd.concat(partes)
    bal.to_csv(DATA / "ventanas_balanceadas.csv", index=False)
    conteo_bal = bal.groupby("persona_id").size().reindex(conteo.index, fill_value=0)

    filas = []
    for pid in personas.index:
        filas.append({"persona_id": pid, "nombre": personas.loc[pid, "nombre"],
                      "deepfake_reportado": personas.loc[pid, "deepfake_reportado"],
                      "particion": mejor.get(pid, "sin_ventanas"),
                      "ventanas": int(conteo_todas[pid]),
                      "ventanas_balanceadas": int(conteo_bal.get(pid, 0))})
    df = pd.DataFrame(filas)
    df.to_csv(DATA / "particion.csv", index=False)

    resumen = {"parametros": {"tope_train_por_persona": args.tope, "semilla": args.semilla,
                              "intentos": args.intentos, "personas_con_ventanas": n,
                              "min_ventanas_eval": args.min_ventanas_eval, "solo_train_por_pocas_ventanas": pocas,
                              "cupos": {"val": {"si": si_val, "no": no_val}, "test": {"si": si_test, "no": no_test}}},
               "splits": {}}
    for split in ("train", "val", "test", "sin_ventanas"):
        d = df[df["particion"] == split]
        dd = d[d["ventanas"] > 0]
        info = {"personas": d["persona_id"].tolist(), "n_personas": int(len(d)),
                "personas_deepfake_si": [p for p in d["persona_id"] if personas.loc[p, "deepfake_si"]],
                "ventanas": int(d["ventanas"].sum()), "ventanas_balanceadas": int(d["ventanas_balanceadas"].sum())}
        if len(dd):
            info["participacion_max_pct"] = round(float(100 * dd["ventanas"].max() / dd["ventanas"].sum()), 1)
            info["persona_max"] = str(dd.loc[dd["ventanas"].idxmax(), "persona_id"])
        resumen["splits"][split] = info
    tot, tot_b = df["ventanas"].sum(), df["ventanas_balanceadas"].sum()
    for split in ("train", "val", "test"):
        s = resumen["splits"][split]
        s["pct_ventanas"] = round(100 * s["ventanas"] / tot, 1)
        s["pct_ventanas_balanceadas"] = round(100 * s["ventanas_balanceadas"] / tot_b, 1)
    train_ids = [p for p in conteo.index if mejor[p] == "train"]
    resumen["desbalance"] = {
        "antes_tope_todas": desbalance(conteo), "despues_tope_todas": desbalance(conteo_bal),
        "antes_tope_train": desbalance(conteo[train_ids]), "despues_tope_train": desbalance(conteo_bal[train_ids]),
    }
    (DATA / "particion_resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(df.to_string(index=False))
    print(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
