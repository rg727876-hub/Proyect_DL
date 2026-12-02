"""Paso 3b: preentrenamiento PROPIO de las CNN de rostro, boca y audio con tareas auxiliares.

Usa solo clips REALES de train (fuente A); no usa etiquetas de manipulación ni datos de terceros.
Tareas, con pérdida binaria (entropía cruzada) cada una:
  1. Sincronía: ¿el audio corresponde al video?
       positivo = el audio del clip;
       negativos = el audio de otro clip del lote, o el mismo audio desplazado 0,4–1,0 s.
  2. Identidad del rostro: ¿el rostro del clip es de la misma persona que la foto de referencia?
  3. Identidad de la voz: ¿la voz del clip es de la misma persona que la voz de referencia?
       positivo = la referencia de su persona; negativo = la referencia de otra persona del lote.

Así las CNN aprenden rasgos útiles (labios que siguen la voz, rasgos de identidad) antes de
ver un solo falso. El paso 4 usa estos pesos en las estrategias "congelado" (capas
congeladas: extracción de características) y "ajuste_fino" (se siguen entrenando).

Salida: datos/preentreno/codificadores.pt (pesos de boca, cnn_rostro y cnn_audio),
historial_preentreno.csv y curvas_preentreno.png en la misma carpeta.

Uso:
  python 03b_preentrenar.py
  python 03b_preentrenar.py --epocas 2 --limite 200   # prueba rápida
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from comun import cargar_config, leer_jsonl, ruta
from modelo import CODIFICADORES, Audiovisual, Preentreno

CLAVES = ("rostro_img", "boca", "audio_crudo", "ref_rostro_img", "ref_voz_crudo")


class Reales(Dataset):
    def __init__(self, filas, carpeta: Path, aumentar: bool):
        self.filas = [f for f in filas if (carpeta / f"{f['clip_id']}.pt").exists()]
        self.carpeta, self.versiones = carpeta, {}
        if aumentar:
            for p in carpeta.glob("*__aug*.pt"):
                self.versiones.setdefault(p.name.split("__aug")[0], []).append(p.name)

    def __len__(self):
        return len(self.filas)

    def __getitem__(self, i):
        f = self.filas[i]
        x = torch.load(self.carpeta / random.choice([f"{f['clip_id']}.pt"] + self.versiones.get(f["clip_id"], [])),
                       weights_only=False)
        return f["persona_reclamada"], {k: x[k] for k in CLAVES}


def colate(lote):
    personas, xs = zip(*lote)
    return list(personas), {k: torch.stack([x[k] for x in xs]) for k in CLAVES}


def perdidas(pre: Preentreno, personas, x, disp, rng: random.Random):
    av = pre.av
    x = {k: v.to(disp) for k, v in x.items()}
    b = len(personas)
    r, bo, a = av.codificar(x)
    # 1) sincronía: positivo, audio de otro clip, audio desplazado
    otro = torch.roll(a, 1, 0)
    corr = [int(rng.uniform(0.4, 1.0) * 16000) for _ in range(b)]
    desplazado = torch.stack([torch.roll(x["audio_crudo"][i], corr[i]) for i in range(b)])
    a_desp = av.cnn_audio(desplazado)
    logits = torch.cat([pre.logit_sincronia(r, bo, a), pre.logit_sincronia(r, bo, otro),
                        pre.logit_sincronia(r, bo, a_desp)])
    etq = torch.cat([torch.ones(b), torch.zeros(2 * b)]).to(disp)
    l_sinc = F.binary_cross_entropy_with_logits(logits, etq)
    acc_sinc = ((logits > 0).float() == etq).float().mean()
    # 2-3) identidad: referencia propia (1) frente a la referencia de otra persona del lote (0)
    misma = torch.tensor([personas[i] == personas[(i - 1) % b] for i in range(b)], device=disp)
    e_r, ref_r = r.mean(1), av.cnn_rostro(x["ref_rostro_img"])
    e_v, ref_v = a.mean(1), av.cnn_audio(x["ref_voz_crudo"]).mean(1)
    l_id, acc_id = 0.0, []
    for e, ref in ((e_r, ref_r), (e_v, ref_v)):
        pos = pre.logit_identidad(e, ref)
        neg = pre.logit_identidad(e, torch.roll(ref, 1, 0))
        etq_neg = misma.float()  # si por azar es la misma persona, la etiqueta es 1
        lg = torch.cat([pos, neg])
        et = torch.cat([torch.ones(b, device=disp), etq_neg])
        l_id = l_id + F.binary_cross_entropy_with_logits(lg, et)
        acc_id.append(((lg > 0).float() == et).float().mean())
    return l_sinc + l_id, {"sincronia": acc_sinc.item(), "id_rostro": acc_id[0].item(), "id_voz": acc_id[1].item()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epocas", type=int)
    ap.add_argument("--limite", type=int, default=0)
    args = ap.parse_args()
    cfg = cargar_config()
    cp, cm = cfg["preentreno"], cfg["modelo"]
    semilla = cfg["entrenamiento"]["semilla"]
    random.seed(semilla); np.random.seed(semilla); torch.manual_seed(semilla)
    rng = random.Random(semilla)
    disp = "cuda" if torch.cuda.is_available() else "cpu"

    filas = [f for f in leer_jsonl(ruta(cfg, "informes"))
             if f.get("fuente", "A") == "A" and f.get("origen", "real") == "real" and f["redaccion"] == 0]
    carpeta = ruta(cfg, "caracteristicas")
    tr = Reales([f for f in filas if f["split"] == "train"], carpeta, aumentar=True)
    va = Reales([f for f in filas if f["split"] == "val"], carpeta, aumentar=False)
    if args.limite:
        tr.filas = tr.filas[: args.limite]
    print(f"Preentrenamiento con clips reales: train {len(tr)}, val {len(va)}")
    dl_tr = DataLoader(tr, cp["lote"], shuffle=True, collate_fn=colate, drop_last=len(tr) > cp["lote"])
    dl_va = DataLoader(va, cp["lote"], shuffle=False, collate_fn=colate)

    pre = Preentreno(Audiovisual(cm, cfg["ventana"]["imagenes"]), cm["dim"]).to(disp)
    # se entrenan las tres CNN y las cabezas de las tareas auxiliares (no el resto de la red)
    params = [p for n, p in pre.named_parameters()
              if not n.startswith("av.") or n.split(".")[1] in CODIFICADORES]
    opt = torch.optim.AdamW(params, lr=cp["lr"], weight_decay=0.01)
    salida = ruta(cfg, "preentreno")
    salida.mkdir(parents=True, exist_ok=True)
    historial, mejor = [], float("inf")
    for ep in range(1, (args.epocas or cp["epocas"]) + 1):
        t0 = time.time()
        pre.train()
        tot, n = 0.0, 0
        for personas, x in dl_tr:
            if len(personas) < 2:
                continue
            perd, _ = perdidas(pre, personas, x, disp, rng)
            opt.zero_grad(); perd.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
            tot, n = tot + perd.item(), n + 1
        pre.eval()
        v_tot, v_n, accs = 0.0, 0, {"sincronia": 0.0, "id_rostro": 0.0, "id_voz": 0.0}
        with torch.no_grad():
            for personas, x in dl_va:
                if len(personas) < 2:
                    continue
                perd, acc = perdidas(pre, personas, x, disp, random.Random(0))
                v_tot, v_n = v_tot + perd.item(), v_n + 1
                for k in accs:
                    accs[k] += acc[k]
        fila = {"epoca": ep, "perdida_train": tot / max(n, 1), "perdida_val": v_tot / max(v_n, 1),
                **{f"exactitud_{k}_val": v / max(v_n, 1) for k, v in accs.items()}, "segundos": round(time.time() - t0, 1)}
        historial.append(fila)
        print(" | ".join(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}" for k, v in fila.items()), flush=True)
        if fila["perdida_val"] < mejor or not v_n:
            mejor = fila["perdida_val"]
            torch.save({k: getattr(pre.av, k).state_dict() for k in CODIFICADORES}, salida / "codificadores.pt")
            print("   -> pesos guardados")
    with open(salida / "historial_preentreno.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(historial[0]))
        w.writeheader(); w.writerows(historial)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        e = [h["epoca"] for h in historial]
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        ax[0].plot(e, [h["perdida_train"] for h in historial], "o-", label="train")
        ax[0].plot(e, [h["perdida_val"] for h in historial], "o-", label="val")
        ax[0].set_title("Pérdida del preentrenamiento"); ax[0].legend()
        for k in ("sincronia", "id_rostro", "id_voz"):
            ax[1].plot(e, [h[f"exactitud_{k}_val"] for h in historial], "o-", label=k)
        ax[1].set_title("Exactitud de las tareas auxiliares (val)"); ax[1].set_ylim(0, 1); ax[1].legend()
        fig.tight_layout(); fig.savefig(salida / "curvas_preentreno.png", dpi=150)
    except ImportError:
        pass
    print(f"Pesos en {salida / 'codificadores.pt'}")


if __name__ == "__main__":
    main()
