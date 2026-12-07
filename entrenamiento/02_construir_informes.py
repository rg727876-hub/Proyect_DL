"""Paso 2: construye los informes de referencia (el texto que la red debe generar).

Une el manifiesto de clips reales (fuente A), el de falsos controlados (fuente B) y,
si existe, el de deepfakes en circulación (fuente C, datos/manifiesto_wild.csv, solo test).
A partir de las etiquetas exactas de cada muestra arma un informe en español con
plantillas; en train se generan varias redacciones por muestra para que el modelo
no memorice una sola frase.

Salida: datos/informes.jsonl, una línea por (muestra, redacción):
  {clip_id, split, ruta, persona_reclamada, nombre, prompt, informe, clase, meta, fuente}

Uso:
  python 02_construir_informes.py
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from comun import CLASES, RAIZ, cargar_config, clase_auxiliar, escribir_jsonl, leer_csv, ruta

PROMPT = ("Analiza este segmento de {seg:g} segundos atribuido a {nombre}, usando su foto y su voz "
          "de referencia, y redacta un informe de autenticidad.")

FRASES = {
    "rostro_ok": [
        "El rostro no muestra señales de manipulación y coincide con la foto de referencia de {r}.",
        "No se observan alteraciones en el rostro; corresponde a la referencia de {r}.",
        "El rostro parece auténtico y concuerda con la referencia de {r}.",
    ],
    "rostro_swap": [
        "El rostro fue reemplazado por uno sintético con rasgos de {r} (intercambio de rostro).",
        "Se detecta un intercambio de rostro: la cara que aparece fue generada para parecerse a {r}.",
        "El rostro completo es sintético; imita a {r} sobre el cuerpo y el fondo de otro video.",
    ],
    "rostro_pegado": [
        "El rostro de {r} fue pegado sobre el de otra persona (montaje con mezcla de bordes).",
        "Se detecta un montaje: la cara de {r} fue insertada sobre el video de otra persona.",
        "La cara de {r} fue superpuesta digitalmente sobre otro rostro.",
    ],
    "boca": [
        "La zona de la boca fue regenerada para seguir un audio distinto (re-sincronización de labios).",
        "Los labios fueron modificados para que coincidan con un audio nuevo.",
        "Se observa una boca generada artificialmente que sigue un audio diferente al original.",
    ],
    "sync_ok": [
        "Los labios están sincronizados con el audio.",
        "El movimiento de los labios coincide con lo que se escucha.",
        "Hay buena sincronía entre labios y voz.",
    ],
    "sync_mal": [
        "El movimiento de los labios no coincide con el audio.",
        "Hay desincronía entre los labios y la voz.",
        "Lo que se escucha no corresponde al movimiento de la boca.",
    ],
    "sync_desconocida": [
        "La sincronización entre labios y audio no fue verificada de forma independiente.",
    ],
    "voz_ok": [
        "La voz es natural y coincide con la referencia de {r}.",
        "La voz no muestra signos de síntesis y corresponde a {r}.",
        "La voz suena auténtica y concuerda con la muestra de referencia de {r}.",
    ],
    "voz_otra": [
        "La voz es natural, pero no coincide con la referencia de {r}: pertenece a otra persona.",
        "La voz no es sintética, aunque no corresponde a {r}.",
        "Se escucha una voz real que no es la de {r}.",
    ],
    "voz_clon": [
        "La voz es sintética: es una voz clonada que imita a {v}.",
        "Se detecta voz clonada con inteligencia artificial que imita el timbre de {v}.",
        "El audio fue generado por síntesis de voz para parecerse a {v}.",
    ],
    "voz_sustituida": [
        "El audio fue reemplazado: la voz pertenece a otra persona y no a {r}.",
        "Se sustituyó la voz original por la de otra persona; no corresponde a {r}.",
        "La voz fue cambiada por la de otra persona distinta de {r}.",
    ],
    "audio_desfase": [
        "El audio es de {r}, pero fue desplazado en el tiempo respecto al video.",
        "Se editó el audio: es la voz de {r}, desfasada respecto a la imagen.",
        "La voz corresponde a {r}, pero el audio fue movido en el tiempo.",
    ],
    "audio_otra_grabacion": [
        "El audio fue tomado de otra grabación de {r}; no corresponde a este video.",
        "La voz es de {r}, pero proviene de otra grabación distinta a este video.",
        "Se montó un audio de otra grabación de {r} sobre este video.",
    ],
    "conclusion": {
        0: ["Conclusión: el segmento parece auténtico.",
            "Conclusión: no se encontraron indicios de manipulación."],
        1: ["Conclusión: video con el rostro manipulado y audio auténtico.",
            "Conclusión: manipulación visual; el audio es original."],
        2: ["Conclusión: audio manipulado sobre imagen auténtica.",
            "Conclusión: la pista de audio fue modificada; la imagen no fue modificada."],
        3: ["Conclusión: rostro y voz manipulados.",
            "Conclusión: manipulación audiovisual completa."],
    },
    "cierre": [
        "Este informe apoya la revisión humana y no es una prueba concluyente.",
        "El resultado debe confirmarse con revisión humana.",
    ],
}


def redactar(meta: dict, nombres: dict, rng: random.Random) -> str:
    if meta.get('simulado'):
        raise ValueError('Las copias de --simular no contienen la manipulación indicada y no pueden usarse como objetivos de entrenamiento.')
    rec = nombres.get(meta["persona_reclamada"], meta["persona_reclamada"])
    voz = nombres.get(meta["persona_voz"], meta["persona_voz"])
    f = lambda k: rng.choice(FRASES[k])  # noqa: E731
    partes = []
    if not meta["rostro_manipulado"]:
        partes.append(f("rostro_ok").format(r=rec))
    else:
        if "pegado" in (meta.get("metodo_rostro") or ""):
            partes.append(f("rostro_pegado").format(r=rec))
        elif any(k in (meta.get('metodo_rostro') or '').lower() for k in ['swap','sintét','clon']):
            partes.append(f("rostro_swap").format(r=rec))
        elif not meta.get('labios_resincronizados'):
            partes.append('Se registró una modificación del rostro; el método no está especificado.')
        if meta.get("labios_resincronizados"):
            partes.append(f("boca"))
    metodo_audio = (meta.get("metodo_audio") or "").lower()
    if meta["audio_manipulado"] and "sustitución" in metodo_audio:
        partes.append(f("voz_sustituida").format(r=rec))
    elif meta["audio_manipulado"] and "otra grabación" in metodo_audio:
        partes.append(f("audio_otra_grabacion").format(r=rec))
    elif meta["audio_manipulado"] and "desfase" in metodo_audio:
        partes.append(f("audio_desfase").format(r=rec))
    elif meta["audio_manipulado"] and any(k in metodo_audio.lower() for k in ['clon','síntesis','sintét']):
        partes.append(f("voz_clon").format(v=voz))
    elif meta['audio_manipulado']:
        partes.append('La pista de audio fue modificada; el método no está especificado.')
    elif meta["persona_voz"] != meta["persona_reclamada"]:
        partes.append(f("voz_otra").format(r=rec))
    else:
        partes.append(f("voz_ok").format(r=rec))
    verified=meta.get('sincronia_labial_verificada') is True
    synchrony=meta.get('sincronia_labial')
    if verified and synchrony in ['sincronizado','desincronizado']:
        partes.append(f('sync_ok' if synchrony=='sincronizado' else 'sync_mal'))
    else:
        partes.append(f('sync_desconocida'))
    partes.append(rng.choice(FRASES["conclusion"][clase_auxiliar(meta)]))
    partes.append(f("cierre"))
    return " ".join(partes)


def main() -> None:
    cfg = cargar_config()
    rng = random.Random(cfg["falsos"]["semilla"])
    nombres = {p["persona_id"]: p.get("nombre", p["persona_id"]) for p in leer_csv(RAIZ / "datos" / "personas.csv")}
    filas = leer_csv(ruta(cfg, "manifiesto"))
    for extra in ("manifiesto_falsos.csv", "manifiesto_wild.csv"):
        p = RAIZ / "datos" / extra
        if p.exists():
            filas += leer_csv(p)

    def ruta_clip(m: dict) -> str:
        """Para los reales usa la versión recodificada igual que los falsos (paso 1), si existe."""
        if m.get("fuente", "A") == "A":
            p = RAIZ / "datos" / "reales_norm" / m["split"] / f"{m['clip_id']}.mp4"
            if p.exists():
                return p.relative_to(RAIZ).as_posix()
        return m["ruta"]

    muestras = []
    n_red = cfg["informes"]["redacciones_por_muestra"]
    for m in filas:
        meta = json.loads(m["meta"])
        nombre = nombres.get(meta["persona_reclamada"], meta["persona_reclamada"])
        veces = n_red if m["split"] == "train" else 1
        for k in range(veces):
            muestras.append({
                "clip_id": m["clip_id"], "redaccion": k, "split": m["split"], "ruta": ruta_clip(m),
                "fuente": m.get("fuente", "A"), "origen": m.get("origen", "real"), "persona_reclamada": meta["persona_reclamada"], "nombre": nombre,
                "prompt": PROMPT.format(seg=cfg["ventana"]["segundos"], nombre=nombre),
                "informe": redactar(meta, nombres, rng), "clase": clase_auxiliar(meta), "meta": meta,
            })

    escribir_jsonl(ruta(cfg, "informes"), muestras)
    unicos = {(s["clip_id"], s["split"], s["clase"]) for s in muestras}
    print(f"Informes: {len(muestras)} líneas, {len(unicos)} muestras únicas")
    for split in ("train", "val", "test"):
        c = Counter(CLASES[k] for (_, s, k) in unicos if s == split)
        print(f"  {split}: {dict(c)}")
    print("\nEjemplo:\n" + muestras[0]["prompt"] + "\n→ " + muestras[0]["informe"])


if __name__ == "__main__":
    main()
