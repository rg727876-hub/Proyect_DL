"""Análisis exploratorio del dataset filtrado (sección 2 del informe).

Lee data/ventanas.csv, data/ventanas_diagnostico.csv, data/resumen_limpieza.json,
data/metadatos.csv y los videos descargados, y genera en data/eda/:
  resumen.json                    cifras clave
  ventanas_por_persona.png        ventanas aceptadas por persona
  minutos_habla_por_persona.png   minutos de habla válida (dentro de ventanas aceptadas)
  similitud_identidad.png         histograma de similitud SFace (ventanas con un solo rostro)
  videos_resolucion_fps_duracion.png
  descartes_por_motivo.png
  desbalance_tope_train.png       ventanas por persona antes y después del tope de train, por split
  distribucion_categoria_deepfake.png  personas y ventanas por categoría y por deepfake_reportado

Todas las ventanas son de la clase AUTÉNTICA por ahora (aún no hay falsos).

Ejemplo:
  python eda.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RAIZ = Path(__file__).resolve().parent
DATA = RAIZ / "data"
EDA = DATA / "eda"
VENTANA_S = 2.0

AZUL, NARANJA, VERDE = "#257de0", "#f47230", "#00b894"
TINTA, TINTA2, REJILLA = "#191919", "#666666", "#e6e6e6"


def estilo(ax, titulo, xlabel="", ylabel=""):
    ax.set_title(titulo, loc="left", color=TINTA, fontsize=12)
    ax.set_xlabel(xlabel, color=TINTA2)
    ax.set_ylabel(ylabel, color=TINTA2)
    ax.tick_params(colors=TINTA2, length=0)
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.grid(axis="y", color=REJILLA, linewidth=0.8)
    ax.set_axisbelow(True)


def barras(serie: pd.Series, titulo: str, ylabel: str, archivo: str, fmt="{:.0f}"):
    fig, ax = plt.subplots(figsize=(max(7, 0.38 * len(serie) + 2), 4.2), dpi=150)
    ax.bar(serie.index, serie.values, color=AZUL, width=0.6, edgecolor="white", linewidth=1)
    for x, y in zip(serie.index, serie.values):
        ax.text(x, y, fmt.format(y), ha="center", va="bottom", color=TINTA, fontsize=7)
    estilo(ax, titulo, "persona", ylabel)
    ax.tick_params(axis="x", labelrotation=90, labelsize=8)
    fig.tight_layout()
    fig.savefig(EDA / archivo)
    plt.close(fig)


def categoria_gruesa(cat: str) -> str:
    c = cat.lower()
    if "médic" in c or "medic" in c:
        return "salud"
    if "polític" in c or "bcrp" in c or "premier" in c or "president" in c:
        return "política/economía"
    if "empresari" in c:
        return "empresa"
    if any(k in c for k in ("cantante", "actor", "comediante", "modelo")):
        return "espectáculo (música, actuación, humor)"
    return "periodismo/conducción"


def info_video(ruta: Path) -> dict:
    cap = cv2.VideoCapture(str(ruta))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    d = {"ancho": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "alto": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
         "fps": round(fps, 2), "duracion_s": round(n / fps, 1) if fps else None,
         "tamano_mb": round(ruta.stat().st_size / 2**20, 1)}
    cap.release()
    return d


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    EDA.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(DATA / "metadatos.csv", dtype=str).fillna("")
    tabla_personas = pd.read_csv(RAIZ / "personas.csv", sep=None, engine="python", dtype=str,
                                 encoding="utf-8-sig").fillna("").set_index("persona_id")
    personas = sorted(tabla_personas.index)
    ref = pd.read_csv(DATA / "videos_referencia.csv", dtype=str).fillna("") \
        if (DATA / "videos_referencia.csv").exists() else pd.DataFrame(columns=["video_id"])
    vids_ref = set(ref["video_id"]) - {""}
    v = pd.read_csv(DATA / "ventanas.csv")
    diag = pd.read_csv(DATA / "ventanas_diagnostico.csv") if (DATA / "ventanas_diagnostico.csv").exists() else None
    limpieza = json.loads((DATA / "resumen_limpieza.json").read_text(encoding="utf-8"))

    # --- videos descargados ---
    desc = meta[meta["archivo"] != ""].copy()
    filas = []
    for _, f in desc.iterrows():
        ruta = RAIZ / f["archivo"]
        if ruta.exists():
            filas.append({"persona_id": f["persona_id"], "video_id": f["video_id"],
                          "uso": "referencia" if f["video_id"] in vids_ref else "ventanas", **info_video(ruta)})
    if not filas:
        sys.exit("No hay videos descargados.")
    videos = pd.DataFrame(filas)
    videos.to_csv(EDA / "videos.csv", index=False)

    # --- ventanas por persona ---
    n_vent = v.groupby("persona_id").size().reindex(personas, fill_value=0)
    min_ventanas = n_vent * VENTANA_S / 60
    min_habla = (v.assign(h=v["ratio_habla"] * VENTANA_S).groupby("persona_id")["h"].sum() / 60) \
        .reindex(personas, fill_value=0)
    barras(n_vent, "Ventanas de 2 s aceptadas por persona (clase auténtica)", "ventanas",
           "ventanas_por_persona.png")
    barras(min_habla, "Minutos de habla válida por persona (dentro de ventanas aceptadas)", "minutos",
           "minutos_habla_por_persona.png", "{:.1f}")

    con_datos = n_vent[n_vent > 0]
    desbalance = float(con_datos.max() / con_datos.min()) if len(con_datos) else None

    # --- similitud de identidad ---
    sim = {}
    if diag is not None and len(diag):
        umbral = limpieza["parametros"]["umbral_identidad_sface_coseno"]
        fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
        bins = [i / 50 for i in range(-10, 51)]
        grupos = [
            (diag["aceptada"] == 1, AZUL, "aceptada"),
            (diag["sim_min"] < umbral, NARANJA, "otra identidad (bajo umbral)"),
            ((diag["aceptada"] == 0) & (diag["sim_min"] >= umbral), VERDE, "rostro estático / foto fija"),
        ]
        ax.hist([diag.loc[m, "sim_min"] for m, _, _ in grupos], bins=bins, stacked=True,
                color=[c for _, c, _ in grupos], label=[l for _, _, l in grupos], edgecolor="white", linewidth=0.8)
        ax.axvline(umbral, color=TINTA2, linestyle="--", linewidth=1.2)
        ax.text(umbral + 0.01, ax.get_ylim()[1] * 0.92, f"umbral {umbral}", color=TINTA2, fontsize=9)
        estilo(ax, "Similitud SFace con la referencia (mín. de 4 imágenes/ventana)",
               "similitud", "ventanas con un solo rostro")
        ax.legend(frameon=False, labelcolor=TINTA2)
        fig.tight_layout()
        fig.savefig(EDA / "similitud_identidad.png")
        plt.close(fig)
        acept = diag.loc[diag["aceptada"] == 1, "sim_min"]
        sim = {"ventanas_un_rostro": int(len(diag)),
               "media_aceptadas_sim_min": round(float(acept.mean()), 3) if len(acept) else None,
               "mediana_todas_sim_min": round(float(diag["sim_min"].median()), 3),
               "p05_aceptadas_sim_min": round(float(acept.quantile(0.05)), 3) if len(acept) else None,
               "frac_bajo_umbral": round(float((diag["sim_min"] < umbral).mean()), 3),
               "media_sim_identidad_ventanas_aceptadas_por_persona":
                   v.groupby("persona_id")["sim_identidad"].mean().round(3).to_dict()}

    # --- videos: resolución, fps, duración ---
    if len(videos):
        fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), dpi=150)
        res = videos.apply(lambda r: f"{r['ancho']}x{r['alto']}", axis=1).value_counts()
        axs[0].bar(res.index, res.values, color=AZUL, width=0.6)
        estilo(axs[0], "Resolución", "", "videos")
        fpsc = videos["fps"].round(0).astype(int).astype(str).value_counts()
        axs[1].bar(fpsc.index, fpsc.values, color=AZUL, width=0.6)
        estilo(axs[1], "FPS", "", "videos")
        axs[2].hist(videos["duracion_s"] / 60, bins=10, color=AZUL, edgecolor="white")
        estilo(axs[2], "Duración", "minutos", "videos")
        fig.tight_layout()
        fig.savefig(EDA / "videos_resolucion_fps_duracion.png")
        plt.close(fig)

    # --- descartes ---
    mot = {k: n for k, n in limpieza["motivos"].items()}
    s = pd.Series(mot).sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.5), dpi=150)
    ax.barh(s.index, s.values, color=AZUL, height=0.6)
    for y, x in enumerate(s.values):
        ax.text(x, y, f" {x} ({100 * x / max(limpieza['ventanas_evaluadas'], 1):.1f}%)", va="center",
                color=TINTA, fontsize=9)
    estilo(ax, "Ventanas de 2 s por resultado del filtrado", "ventanas")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=REJILLA)
    fig.tight_layout()
    fig.savefig(EDA / "descartes_por_motivo.png")
    plt.close(fig)

    # --- desbalance antes/después del tope y distribución por categoría / deepfake_reportado ---
    extra = {}
    if (DATA / "ventanas_balanceadas.csv").exists() and (DATA / "particion.csv").exists():
        bal = pd.read_csv(DATA / "ventanas_balanceadas.csv")
        part = pd.read_csv(DATA / "particion.csv", dtype={"persona_id": str}).set_index("persona_id")
        n_bal = bal.groupby("persona_id").size().reindex(personas, fill_value=0)
        orden = [p for p in n_vent.sort_values(ascending=False).index if n_vent[p] > 0]
        colores = {"train": AZUL, "val": NARANJA, "test": VERDE}
        fig, ax = plt.subplots(figsize=(max(7, 0.38 * len(orden) + 2), 4.2), dpi=150)
        ax.bar(orden, n_vent[orden], color="#d0d0d0", width=0.7)
        ax.bar(orden, n_bal[orden], color=[colores.get(part.loc[p, "particion"], TINTA2) for p in orden], width=0.45)
        from matplotlib.patches import Patch
        leyenda = [Patch(color="#d0d0d0", label="antes del tope")] +             [Patch(color=c, label=f"{k} (después del tope)") for k, c in colores.items()]
        tope = json.loads((DATA / "particion_resumen.json").read_text(encoding="utf-8"))["parametros"]["tope_train_por_persona"]
        ax.axhline(tope, color=TINTA2, linestyle="--", linewidth=1)
        ax.text(len(orden) - 0.5, tope, f"tope train {tope}", color=TINTA2, fontsize=8, ha="right", va="bottom")
        estilo(ax, "Ventanas por persona antes y después del tope (solo train se recorta)", "persona", "ventanas")
        ax.tick_params(axis="x", labelrotation=90, labelsize=8)
        ax.legend(handles=leyenda, frameon=False, labelcolor=TINTA2, fontsize=8)
        fig.tight_layout()
        fig.savefig(EDA / "desbalance_tope_train.png")
        plt.close(fig)
        extra["particion"] = json.loads((DATA / "particion_resumen.json").read_text(encoding="utf-8"))
        extra["ventanas_balanceadas_por_persona"] = n_bal.astype(int).to_dict()

    tp = tabla_personas.copy()
    tp["categoria_gruesa"] = tp["categoria"].map(categoria_gruesa)
    tp["deepfake"] = tp["deepfake_reportado"].str.lower().str.startswith(("sí", "si")).map({True: "sí", False: "no verificado"})
    tp["ventanas"] = n_vent.reindex(tp.index).fillna(0).astype(int)
    tp["con_ventanas"] = tp["ventanas"] > 0
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
    for ax, col, titulo in ((axs[0], "categoria_gruesa", "Por categoría"), (axs[1], "deepfake", "Por deepfake_reportado")):
        g = tp.groupby(col).agg(personas=("nombre", "size"), con_ventanas=("con_ventanas", "sum"),
                                ventanas=("ventanas", "sum")).sort_values("personas")
        y = range(len(g))
        ax.barh([i + 0.2 for i in y], g["personas"], height=0.38, color="#d0d0d0", label="personas en la lista")
        ax.barh([i - 0.2 for i in y], g["con_ventanas"], height=0.38, color=AZUL, label="personas con ventanas")
        ax.set_yticks(list(y))
        ax.set_yticklabels(g.index, fontsize=8)
        for i, (n_p, n_v) in enumerate(zip(g["personas"], g["ventanas"])):
            ax.text(n_p + 0.1, i + 0.2, f"{n_v} ventanas", va="center", fontsize=8, color=TINTA2)
        estilo(ax, titulo, "personas")
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=REJILLA)
        ax.set_xlim(0, g["personas"].max() + 3)
    axs[0].legend(frameon=False, labelcolor=TINTA2, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(EDA / "distribucion_categoria_deepfake.png")
    plt.close(fig)
    for col, clave in (("categoria_gruesa", "por_categoria"), ("deepfake", "por_deepfake_reportado")):
        g = tp.groupby(col).agg(personas=("nombre", "size"), con_ventanas=("con_ventanas", "sum"),
                                ventanas=("ventanas", "sum"))
        extra[clave] = {k: {c: int(x) for c, x in r.items()} for k, r in g.iterrows()}
    verificar = ref.loc[ref.get("verificar_manual", pd.Series(dtype=str)) == "1", "persona_id"].tolist() \
        if "verificar_manual" in ref else []
    extra["referencias_verificar_manual"] = verificar
    extra["personas_sin_referencia"] = [p for p in personas if not (DATA / "referencias" / p / "ref_1.jpg").exists()]

    resumen = {
        "nota_clases": "Todas las ventanas son de la clase AUTÉNTICA (real). Aún no hay falsos "
                       "(ni generados ni en circulación), así que no hay balance real/falso que reportar.",
        "personas": len(personas),
        "nombres": tabla_personas["nombre"].to_dict(),
        "videos_descargados": int(len(videos)),
        "videos_de_referencia": int((videos["uso"] == "referencia").sum()) if len(videos) else 0,
        "videos_para_ventanas": int((videos["uso"] == "ventanas").sum()) if len(videos) else 0,
        "minutos_descargados": round(float(videos["duracion_s"].sum() / 60), 1) if len(videos) else 0,
        "minutos_para_ventanas": round(float(videos.loc[videos["uso"] == "ventanas", "duracion_s"].sum() / 60), 1)
        if len(videos) else 0,
        "gb_en_disco_videos": round(float(videos["tamano_mb"].sum() / 1024), 2) if len(videos) else 0,
        "resoluciones": dict(Counter(f"{a}x{b}" for a, b in zip(videos["ancho"], videos["alto"]))) if len(videos) else {},
        "fps": dict(Counter(map(str, videos["fps"]))) if len(videos) else {},
        "ventanas_aceptadas_total": int(len(v)),
        "ventanas_aceptadas_por_persona": n_vent.astype(int).to_dict(),
        "ventanas_aceptadas_por_video": {f"{a}/{b}": int(n) for (a, b), n in
                                         v.groupby(["persona_id", "video_id"]).size().items()},
        "videos_por_persona_para_ventanas": videos[videos["uso"] == "ventanas"].groupby("persona_id").size()
        .reindex(personas, fill_value=0).astype(int).to_dict() if len(videos) else {},
        "minutos_en_ventanas_aceptadas_por_persona": min_ventanas.round(2).to_dict(),
        "minutos_habla_valida_por_persona": min_habla.round(2).to_dict(),
        "minutos_habla_valida_total": round(float(min_habla.sum()), 2),
        "desbalance_max_min_entre_personas_con_ventanas": round(desbalance, 2) if desbalance else None,
        "personas_sin_ventanas": [p for p in personas if n_vent[p] == 0],
        "limpieza": {"ventanas_evaluadas": limpieza["ventanas_evaluadas"], "motivos": limpieza["motivos"],
                     "porcentajes": limpieza["porcentajes"]},
        "similitud_identidad": sim,
        **extra,
    }
    (EDA / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
