"""Paso 5: contrasta informes de val/test con las etiquetas disponibles.

Métricas (por split y por fuente: A reales, B falsos controlados, C deepfakes en circulación):
  exactitud_factual   afirmaciones verificables del informe que coinciden con las etiquetas
  tasa_alucinacion    afirmaciones que contradicen las etiquetas / afirmaciones hechas
  cobertura           afirmaciones esperadas que el informe sí hizo
  exactitud_conclusion  la clase que dice la "Conclusión:" frente a la real
  exactitud_auxiliar  la cabeza auxiliar (4 clases)
  rouge_l             solapamiento con el informe de referencia (implementación propia)

Las afirmaciones se extraen con reglas sobre el vocabulario de los informes (ver
02_construir_informes.py). 
Además: matriz de confusión (conclusión del informe y cabeza auxiliar), desglose por
tipo de falso (origen) y un gráfico matriz_confusion_<split>.png.
Si el modelo es de la estrategia solo_clasificador, el informe se arma con las
plantillas del paso 2 a partir de la clase predicha (línea base).

Uso:
  python 05_evaluar.py --modelo salidas/<fecha>_<estrategia> --split test
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from comun import CLASES, RAIZ, cargar_config, escribir_jsonl, leer_jsonl, ruta

REGLAS = {
    # afirmación: [(patrón, valor)], se evalúan en orden y gana el primero que aparece
    "rostro_manipulado": [
        (r"rostro no muestra señales|no se observan alteraciones en el rostro|rostro parece auténtico", False),
        (r"reemplazad|intercambio de rostro|rostro completo es sintético|cara que aparece fue generada|"
         r"boca fue regenerada|labios fueron modificados|boca generada|fue pegado|montaje|superpuesta|modificación del rostro", True),
    ],
    "audio_manipulado": [
        (r"voz es natural|no muestra signos de síntesis|suena auténtica|voz real|no es sintética", False),
        (r"voz es sintética|voz clonada|síntesis de voz|audio fue reemplazado|se sustituyó la voz|"
         r"voz fue cambiada|desplazado en el tiempo|desfasada respecto|movido en el tiempo|"
         r"otra grabación|pista de audio fue modificada", True),
    ],
    "desincronizado": [
        (r"no coincide con el audio|desincron|no corresponde al movimiento", True),
        (r"están sincronizados|coincide con lo que se escucha|buena sincronía|labios siguen", False),
    ],
}
CONCLUSIONES = [
    (r"conclusión:[^.]*parece auténtico|conclusión:[^.]*no se encontraron", 0),
    (r"conclusión:[^.]*(rostro manipulado y audio auténtico|manipulación visual)", 1),
    (r"conclusión:[^.]*(audio manipulado|voz fue falsificada|pista de audio fue modificada)", 2),
    (r"conclusión:[^.]*(rostro y voz manipulados|audiovisual completa)", 3),
]


def afirmaciones(texto: str) -> dict:
    t = texto.lower()
    out = {}
    for clave, reglas in REGLAS.items():
        for patron, valor in reglas:
            if re.search(patron, t):
                out[clave] = valor
                break
    for patron, clase in CONCLUSIONES:
        if re.search(patron, t):
            out["clase"] = clase
            break
    return out


def esperado(meta: dict) -> dict:
    if meta.get('simulado'):raise ValueError('No se evalúa contra etiquetas de copias simuladas')
    result={"rostro_manipulado": bool(meta["rostro_manipulado"]),
            "audio_manipulado": bool(meta["audio_manipulado"]),
            "clase": int(meta["rostro_manipulado"]) + 2 * int(meta["audio_manipulado"])}
    if meta.get('sincronia_labial_verificada') is True and meta.get('sincronia_labial') in ['sincronizado','desincronizado']:
        result['desincronizado']=meta['sincronia_labial']=='desincronizado'
    return result


def rouge_l(a: str, b: str) -> float:
    x, y = a.lower().split(), b.lower().split()
    if not x or not y:
        return 0.0
    dp = [[0] * (len(y) + 1) for _ in range(len(x) + 1)]
    for i in range(len(x)):
        for j in range(len(y)):
            dp[i + 1][j + 1] = dp[i][j] + 1 if x[i] == y[j] else max(dp[i][j + 1], dp[i + 1][j])
    lcs = dp[-1][-1]
    p, r = lcs / len(x), lcs / len(y)
    return 0.0 if lcs == 0 else 2 * p * r / (p + r)


def resumir(preds: list[dict]) -> dict:
    bien = mal = hechas = esperadas = conc_ok = conc_n = aux_ok = sin_respaldo = afirmadas = 0
    rl = []
    for p in preds:
        exp, af = esperado(p["meta"]), p["afirmaciones"]
        sin_respaldo+=len(set(af)-set(exp));afirmadas+=len(af)
        for k, v in exp.items():
            esperadas += 1
            if k in af:
                hechas += 1
                bien += af[k] == v
                mal += af[k] != v
        conc_n += 1
        conc_ok += af.get("clase") == exp["clase"]
        aux_ok += p["clase_auxiliar"] == exp["clase"]
        rl.append(rouge_l(p["generado"], p["informe"]))
    n = max(len(preds), 1)
    return {"muestras": len(preds), "exactitud_factual": bien / max(hechas, 1),
            "tasa_alucinacion": mal / max(hechas, 1), "cobertura": hechas / max(esperadas, 1),
            "afirmaciones_sin_etiqueta_verificable":sin_respaldo,"tasa_sin_respaldo":sin_respaldo/max(afirmadas,1),
            "exactitud_conclusion": conc_ok / max(conc_n, 1), "exactitud_auxiliar": aux_ok / n,
            "rouge_l": sum(rl) / n}


def matriz(preds: list[dict], clave: str) -> list[list[int]]:
    m = [[0] * 4 for _ in range(4)]
    for p in preds:
        pred = p["afirmaciones"].get("clase") if clave == "conclusion" else p["clase_auxiliar"]
        if pred is not None:
            m[esperado(p["meta"])["clase"]][pred] += 1
    return m


def graficar_matriz(m: list[list[int]], titulo: str, salida: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(m, cmap="Blues")
    etiquetas = ["auténtico", "rostro", "audio", "ambos"]
    ax.set_xticks(range(4), etiquetas); ax.set_yticks(range(4), etiquetas)
    ax.set_xlabel("predicho"); ax.set_ylabel("real"); ax.set_title(titulo)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, m[i][j], ha="center", va="center")
    fig.tight_layout(); fig.savefig(salida, dpi=150); plt.close(fig)


def main() -> None:
    from importlib import import_module
    ent = import_module("04_entrenar")
    from modelo import InformePropio, TokenizadorPropio

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", required=True, help="carpeta salidas/<fecha>_<estrategia> del paso 4")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--limite", type=int, default=0)
    args = ap.parse_args()

    cfg = cargar_config()
    cm, ce = cfg["modelo"], cfg["entrenamiento"]
    disp = "cuda" if torch.cuda.is_available() else "cpu"
    carpeta = Path(args.modelo)
    if not carpeta.is_absolute():
        carpeta = RAIZ / carpeta
    info = json.loads((carpeta / "estrategia.json").read_text(encoding="utf-8"))
    est = info["estrategia"]
    tok = TokenizadorPropio.cargar(carpeta / "vocabulario.json")
    red = InformePropio(tok, cm, cfg["ventana"]["imagenes"], usar_referencias=est != "sin_referencias")
    red.load_state_dict(torch.load(carpeta / "mejor.pt", weights_only=False))
    red = red.to(disp).eval()

    filas = [f for f in leer_jsonl(ruta(cfg, "informes")) if f["split"] == args.split and f["redaccion"] == 0]
    for fila in filas:esperado(fila['meta'])
    ds = ent.Muestras(filas, ruta(cfg, "caracteristicas"))
    if args.limite:
        ds.filas = ds.filas[: args.limite]
    if not len(ds):raise SystemExit('No hay muestras preparadas para evaluar; no se guardan métricas vacías.')
    dl = DataLoader(ds, ce["lote"], collate_fn=ent.preparar_lote(tok, cm["max_tokens_informe"]))
    import random
    inf = import_module("02_construir_informes")
    preds = []
    for filas_b, x, _, _ in dl:
        xd = ent.a_disp(x, disp)
        if est == "solo_clasificador":
            with torch.no_grad():
                probs = red.clasificar(xd).softmax(-1)
            textos = []
            for f, pr in zip(filas_b, probs):  # informe por plantilla a partir de la clase predicha
                c = int(pr.argmax())
                pid = f["persona_reclamada"]
                meta = {"rostro_manipulado": bool(c & 1), "audio_manipulado": bool(c & 2),
                        "metodo_rostro": "rostro pegado" if c & 1 else None,
                        "metodo_audio": "sustitución de voz" if c & 2 else None, "labios_resincronizados": False,
                        "persona_reclamada": pid, "persona_rostro": pid, "persona_voz": pid}
                textos.append(inf.redactar(meta, {pid: f["nombre"]}, random.Random(0)))
        else:
            textos, probs = red.redactar(xd, max_new_tokens=cfg["evaluacion"]["max_nuevos_tokens"])
            textos = [t.replace("<nombre>", f["nombre"]) for f, t in zip(filas_b, textos)]
        for f, t, pr in zip(filas_b, textos, probs):
            preds.append({"clip_id": f["clip_id"], "fuente": f.get("fuente", "A"), "origen": f.get("origen", "real"),
                          "meta": f["meta"], "informe": f["informe"], "generado": t, "afirmaciones": afirmaciones(t),
                          "clase_auxiliar": int(pr.argmax()), "prob_auxiliar": [round(float(v), 4) for v in pr]})

    metricas = {"global": resumir(preds)}
    por_fuente = defaultdict(list)
    for p in preds:
        por_fuente[p["fuente"]].append(p)
    for fu, ps in sorted(por_fuente.items()):
        metricas[f"fuente_{fu}"] = resumir(ps)
    por_origen = defaultdict(list)
    for p in preds:
        por_origen[p["origen"]].append(p)
    metricas["por_origen"] = {o: resumir(ps) for o, ps in sorted(por_origen.items())}
    metricas["estrategia"] = est
    metricas["matriz_conclusion"] = matriz(preds, "conclusion")
    metricas["matriz_auxiliar"] = matriz(preds, "auxiliar")
    graficar_matriz(metricas["matriz_conclusion"], f"Conclusión del informe ({args.split}, {est})",
                    carpeta / f"matriz_confusion_{args.split}.png")
    escribir_jsonl(carpeta / f"predicciones_{args.split}.jsonl", preds)
    (carpeta / f"metricas_{args.split}.json").write_text(json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metricas, ensure_ascii=False, indent=2))
    if preds:
        print("\nEjemplo generado:\n" + preds[0]["generado"])
    print("\nClases:", ", ".join(f"{i}={c}" for i, c in enumerate(CLASES)))


if __name__ == "__main__":
    main()
