"""Paso 4: entrena la red propia que redacta el informe.

Estrategias (--estrategia), todas con el mismo modelo propio (modelo.py), los mismos datos y la
misma semilla; cambia solo lo indicado:
  desde_cero         todos los pesos aleatorios; se entrena toda la red.
  desde_cero_sin_referencias  pesos aleatorios y referencias desactivadas.
  congelado          CNN de rostro, boca y audio con los pesos del preentrenamiento propio (paso 3b)
                     y CONGELADAS (extracción de características); se entrena el resto.
  ajuste_fino        mismos pesos preentrenados, pero las CNN se siguen entrenando con una tasa
                     de aprendizaje 10 veces menor (fine-tuning).
  sin_referencias    como ajuste_fino, pero sin la foto ni la voz de referencia (aporte de la identidad).
  sin_aumentacion    como ajuste_fino, pero sin las versiones aumentadas de train (aporte de la aumentación).
  solo_clasificador  como ajuste_fino, pero solo con la cabeza de 4 clases; el informe sale de
                     plantillas (línea base: ¿aporta algo generar texto frente a clasificar?).

Early stopping sobre la pérdida de validación (texto, o clasificación en solo_clasificador).
Salida en salidas/<fecha>_<estrategia>/: mejor.pt, vocabulario.json, estrategia.json,
historial.csv y curvas.png.

Uso:
  python 04_entrenar.py --estrategia ajuste_fino
  python 04_entrenar.py --estrategia desde_cero --epocas 3 --limite 200   # prueba rápida
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from comun import RAIZ, cargar_config, leer_jsonl, ruta
from modelo import CODIFICADORES, InformePropio, TokenizadorPropio
from lotes import CLAVES, PreparadorLote, texto_objetivo

ESTRATEGIAS = ("desde_cero", "desde_cero_sin_referencias", "congelado", "ajuste_fino", "sin_referencias", "sin_aumentacion", "solo_clasificador")
USAN_PREENTRENO = ("congelado", "ajuste_fino", "sin_referencias", "sin_aumentacion", "solo_clasificador")


class Muestras(Dataset):
    """Si aumentar=True, en cada acceso elige al azar el original o una versión __aug<k>."""

    def __init__(self, filas: list[dict], carpeta: Path, aumentar: bool = False):
        self.filas = [f for f in filas if (carpeta / f"{f['clip_id']}.pt").exists()]
        self.carpeta = carpeta
        self.faltan = len(filas) - len(self.filas)
        self.versiones = {}
        if aumentar:
            for p in carpeta.glob("*__aug*.pt"):
                self.versiones.setdefault(p.name.split("__aug")[0], []).append(p.name)

    def __len__(self):
        return len(self.filas)

    def __getitem__(self, i):
        f = self.filas[i]
        opciones = [f"{f['clip_id']}.pt"] + self.versiones.get(f["clip_id"], [])
        return f, torch.load(self.carpeta / random.choice(opciones), weights_only=True)


def preparar_lote(tok: TokenizadorPropio, max_tokens: int):
    return PreparadorLote(tok,max_tokens)


def a_disp(x: dict, disp: str) -> dict:
    return {k: v.to(disp) for k, v in x.items()}


def paso(red, x, o, c, disp, peso_aux, estrategia):
    x, c = a_disp(x, disp), c.to(disp)
    if estrategia == "solo_clasificador":
        logits = red.clasificar(x)
        pa = torch.nn.functional.cross_entropy(logits.float(), c, weight=red.pesos_clase)
        return pa, pa.detach(), pa.detach(), logits
    return red(x, o, c, peso_aux)


def evaluar(red, cargador, disp, peso_aux, estrategia):
    red.eval()
    tot, tex, aux, ok, n = 0.0, 0.0, 0.0, 0, 0
    with torch.no_grad():
        for _, x, o, c in cargador:
            perd, pt, pa, logits = paso(red, x, o, c, disp, peso_aux, estrategia)
            b = len(o)
            tot, tex, aux = tot + perd.item() * b, tex + pt.item() * b, aux + pa.item() * b
            ok += (logits.argmax(-1).cpu() == c).sum().item()
            n += b
    red.train()
    return tot / n, tex / n, aux / n, ok / n


def cargar_preentreno(red: InformePropio, p: Path) -> None:
    if not p.exists():
        raise SystemExit(f"Falta {p}. Corre primero: python 03b_preentrenar.py")
    pesos = torch.load(p, weights_only=False)
    for k in CODIFICADORES:
        getattr(red.av, k).load_state_dict(pesos[k])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estrategia", default="ajuste_fino", choices=ESTRATEGIAS)
    ap.add_argument("--epocas", type=int)
    ap.add_argument("--config",type=Path,help="Configuración de un experimento aislado")
    ap.add_argument("--exigir-cuda",action="store_true")
    ap.add_argument("--sin-parada-anticipada",action="store_true",help="Completar las épocas solicitadas conservando también el mejor modelo de validación")
    ap.add_argument("--limite", type=int, default=0, help="usar solo N muestras de train (prueba)")
    args = ap.parse_args()

    cfg = cargar_config(args.config) if args.config else cargar_config()
    ce, cm = cfg["entrenamiento"], cfg["modelo"]
    est = args.estrategia
    random.seed(ce["semilla"]); np.random.seed(ce["semilla"]); torch.manual_seed(ce["semilla"])
    disp = "cuda" if torch.cuda.is_available() else "cpu"
    if args.exigir_cuda and disp!='cuda':raise SystemExit('CUDA requerida; no se inició un entrenamiento en CPU.')
    torch.set_num_threads(4)

    filas = leer_jsonl(ruta(cfg, "informes"))
    for fila in filas:
        meta=fila.get('meta',{})
        if isinstance(meta,str):meta=json.loads(meta)
        if meta.get('simulado'):raise SystemExit('Hay muestras de --simular. No contienen las manipulaciones indicadas; no se entrenó.')
    if not any(f['split']=='train' for f in filas):raise SystemExit('Faltan informes de entrenamiento.')
    feats = ruta(cfg, "caracteristicas")
    tr = Muestras([f for f in filas if f["split"] == "train"], feats, aumentar=est != "sin_aumentacion")
    va = Muestras([f for f in filas if f["split"] == "val" and f["redaccion"] == 0], feats)
    if not len(tr):raise SystemExit('No hay entradas preparadas de entrenamiento; ejecuta el paso 03 con datos validados.')
    if not len(va):raise SystemExit('No hay entradas de validación; no se puede seleccionar un mejor modelo con una pérdida ficticia de cero.')
    tok = TokenizadorPropio.construir([texto_objetivo(f) for f in filas if f["split"] == "train"])
    red = InformePropio(tok, cm, cfg["ventana"]["imagenes"], usar_referencias=est not in ("sin_referencias","desde_cero_sin_referencias")).to(disp)
    if est in USAN_PREENTRENO:
        cargar_preentreno(red, ruta(cfg, "preentreno") / "codificadores.pt")
    if est == "congelado":
        red.congelar(CODIFICADORES)
    if est == "solo_clasificador":  # nada del lado del lenguaje se entrena
        for n_, p_ in red.named_parameters():
            if not n_.startswith("av.") or n_.startswith(("av.ref_rostro.", "av.ref_voz.")):
                p_.requires_grad = False

    if args.limite:
        tr.filas = tr.filas[: args.limite]

    # Desbalance de clases: pesos inversos a la frecuencia en train (n / (4 · n_c))
    conteo = np.bincount([int(f["clase"]) for f in tr.filas], minlength=4).astype(float)
    pesos = np.where(conteo > 0, conteo.sum() / (4 * np.maximum(conteo, 1)), 0.0)
    red.pesos_clase = torch.tensor(pesos, dtype=torch.float32, device=disp)

    entrenables = sum(p.numel() for p in red.parameters() if p.requires_grad)
    total = sum(p.numel() for p in red.parameters())
    print(f"Estrategia: {est}")
    print(f"Parámetros: {total / 1e6:.2f} M totales, {entrenables / 1e6:.2f} M entrenables")
    print(f"train: {len(tr)} (sin entradas: {tr.faltan}; clips con aumentación: {len(tr.versiones)}); val: {len(va)}")
    print(f"Clases en train {conteo.astype(int).tolist()} -> pesos {np.round(pesos, 3).tolist()}")

    col = preparar_lote(tok, cm["max_tokens_informe"])
    trab = ce["trabajadores"] if disp == "cuda" else 0
    dl_tr = DataLoader(tr, ce["lote"], shuffle=True, collate_fn=col, num_workers=trab)
    dl_va = DataLoader(va, ce["lote"], shuffle=False, collate_fn=col, num_workers=trab)

    cnn = [p for n, p in red.named_parameters() if p.requires_grad and n.split(".")[:2][-1] in CODIFICADORES]
    resto = [p for n, p in red.named_parameters() if p.requires_grad and n.split(".")[:2][-1] not in CODIFICADORES]
    lr = ce["lr"]
    lr_cnn = lr * ce["factor_lr_ajuste"] if est in USAN_PREENTRENO else lr
    grupos = [g for g in ({"params": cnn, "lr": lr_cnn}, {"params": resto, "lr": lr}) if g["params"]]
    opt = torch.optim.AdamW(grupos, weight_decay=ce["peso_decay"])
    epocas = args.epocas or ce["epocas"]
    pasos = max(1, epocas * len(dl_tr) // ce["acumulacion"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in grupos], total_steps=pasos + 1, pct_start=0.05)

    salida = RAIZ / cfg["rutas"]["salida_entrenamiento"] / f"{datetime.now():%Y%m%d_%H%M%S}_{est}"
    salida.mkdir(parents=True, exist_ok=True)
    tok.guardar(salida / "vocabulario.json")
    (salida / "estrategia.json").write_text(json.dumps({
        "estrategia": est, "parametros_totales": total, "parametros_entrenables": entrenables,
        "congeladas": list(red.congelados), "preentreno_propio": est in USAN_PREENTRENO,
        "lr": lr, "lr_cnn": lr_cnn, "vocabulario": len(tok), "train": len(tr), "val": len(va),
        "clases_train": conteo.astype(int).tolist(), "pesos_clase": np.round(pesos, 4).tolist(),
        "experimento":cfg.get('experimento',{}),"datos_provisionales":bool(cfg.get('experimento',{}).get('provisional')),
        "codigo_sha256":{name:hashlib.sha256((RAIZ/name).read_text(encoding='utf-8').encode('utf-8')).hexdigest() for name in ('modelo.py','04_entrenar.py','lotes.py','comun.py')},
        "informes_sha256":hashlib.sha256(ruta(cfg,'informes').read_bytes()).hexdigest(),
        "entorno":{"torch":torch.__version__,"cuda_torch":torch.version.cuda,"dispositivo":disp,"gpu":torch.cuda.get_device_name(0) if disp=='cuda' else None},
        "epocas_solicitadas":epocas,"parada_anticipada":not args.sin_parada_anticipada},
        indent=2, ensure_ascii=False), encoding="utf-8")

    params = cnn + resto
    historial, mejor, paciencia, mejor_epoca = [], float("inf"), 0, 0
    for ep in range(1, epocas + 1):
        t0, acum, n = time.time(), 0.0, 0
        red.train()
        for i, (_, x, o, c) in enumerate(dl_tr):
            perd, _, _, _ = paso(red, x, o, c, disp, cm["peso_auxiliar"], est)
            if not torch.isfinite(perd):raise RuntimeError('Pérdida no finita; entrenamiento detenido.')
            (perd / ce["acumulacion"]).backward()
            if (i + 1) % ce["acumulacion"] == 0 or i + 1 == len(dl_tr):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); opt.zero_grad()
                if sched.last_epoch < pasos:
                    sched.step()
            acum, n = acum + perd.item(), n + 1
            if (i+1)%25==0 or i+1==len(dl_tr):print(f'Época {ep}/{epocas} | lote {i+1}/{len(dl_tr)} | pérdida {acum/n:.4f}',flush=True)
        v_tot, v_tex, v_aux, v_acc = evaluar(red, dl_va, disp, cm["peso_auxiliar"], est) if len(va) else (0, 0, 0, 0)
        if not np.isfinite([v_tot,v_tex,v_aux,v_acc]).all():raise RuntimeError('Métricas de validación no finitas; entrenamiento detenido.')
        fila = {"epoca": ep, "perdida_train": acum / max(n, 1), "perdida_val": v_tot, "texto_val": v_tex,
                "aux_val": v_aux, "exactitud_aux_val": v_acc, "segundos": round(time.time() - t0, 1)}
        historial.append(fila)
        with (salida/'historial.csv').open('w',newline='',encoding='utf-8') as out:
            writer=csv.DictWriter(out,fieldnames=list(historial[0]));writer.writeheader();writer.writerows(historial)
        print(" | ".join(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}" for k, v in fila.items()), flush=True)
        seleccion=v_tot if ce.get('seleccion')=='perdida_total' else v_tex
        if seleccion < mejor:
            mejor, paciencia = seleccion, 0
            mejor_epoca=ep
            torch.save(red.state_dict(), salida / "mejor.pt")
            print(f"   -> mejor modelo guardado (época {ep})")
        else:
            paciencia += 1
            if not args.sin_parada_anticipada and paciencia >= ce["paciencia"]:
                print("Early stopping.")
                break

    torch.save(red.state_dict(),salida/'ultimo.pt')
    (salida/'finalizacion.json').write_text(json.dumps(dict(epocas_completadas=len(historial),epocas_solicitadas=epocas,mejor_epoca=mejor_epoca,criterio_seleccion=ce.get('seleccion','perdida_texto'),mejor_valor=mejor,dispositivo=disp,datos_provisionales=bool(cfg.get('experimento',{}).get('provisional'))),ensure_ascii=False,indent=2),encoding='utf-8')
    with open(salida / "historial.csv", "w", newline="", encoding="utf-8") as f:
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
        ax[0].set_title(f"Pérdida total ({est})"); ax[0].legend()
        ax[1].plot(e, [h["exactitud_aux_val"] for h in historial], "o-")
        ax[1].set_title("Exactitud de la cabeza de 4 clases (val)"); ax[1].set_ylim(0, 1)
        fig.tight_layout(); fig.savefig(salida / "curvas.png", dpi=150)
    except ImportError:
        pass
    print(f"\nResultados en {salida}")


if __name__ == "__main__":
    main()
