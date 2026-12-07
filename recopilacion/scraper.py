"""Recopilación de videos reales de figuras públicas peruanas.

Paso 1 del pipeline de datos. Para cada persona de personas.csv:
  1. Busca videos en YouTube con cada una de sus consultas (yt-dlp).
  2. Filtra por duración y descarta duplicados.
  3. Guarda los metadatos en data/metadatos.csv (trazabilidad: URL, canal, fecha).
  4. Opcionalmente descarga el video (máx. 720p) en data/raw/<persona_id>/<video_id>.mp4.

Ejemplos:
  python scraper.py --por-consulta 5 --solo-metadatos     # revisar qué encontraría
  python scraper.py --por-consulta 5                      # descargar
  python scraper.py --personas p001 p002 --por-consulta 10
  python scraper.py --max-por-persona 3                   # muestra: 3 videos por persona (2-15 min)
  python scraper.py --exigir-nombre --por-consulta 8 --solo-metadatos   # solo títulos con el apellido
  python scraper.py --exigir-nombre --max-por-persona 4 --solo-preferidos

Los deepfakes "reales" (los que ya circulan) NO se buscan automáticamente:
se registran a mano en fuentes_deepfakes.csv, con el verificador o reportaje
que los identifica, y se descargan con  python scraper.py --deepfakes
"""

from __future__ import annotations

import argparse
import csv
import sys
import unicodedata
from datetime import date
from pathlib import Path

import imageio_ffmpeg
import yt_dlp

RAIZ = Path(__file__).resolve().parent
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()  # ffmpeg empaquetado en el venv (no requiere instalar en el sistema)
DATA = RAIZ / "data"
CAMPOS_META = [
    "persona_id", "video_id", "url", "titulo", "canal", "fecha_publicacion",
    "duracion_s", "consulta", "origen", "fecha_acceso", "archivo",
]


def leer_csv(ruta: Path) -> list[dict]:
    """Lee CSV con coma o punto y coma (Excel en español guarda con ';')."""
    with ruta.open(encoding="utf-8-sig") as f:
        texto = f.read()
    delimitador = ";" if texto.splitlines()[0].count(";") > texto.splitlines()[0].count(",") else ","
    return list(csv.DictReader(texto.splitlines(), delimiter=delimitador))


def normalizar(texto: str) -> str:
    """Minúsculas y sin tildes (para comparar nombres con títulos)."""
    t = unicodedata.normalize("NFKD", texto or "")
    return "".join(c for c in t if not unicodedata.combining(c)).lower()


# Claves alternativas por persona (además del apellido). "Gian Marco" no tiene apellido en uso:
# se exige el nombre completo. "Rodrigo González" se conoce como "Peluchín".
CLAVES_NOMBRE = {
    "Gian Marco": ["gian marco"],
    "Rodrigo González": ["gonzalez", "peluchin"],
}


def claves_nombre(nombre: str) -> list[str]:
    if nombre in CLAVES_NOMBRE:
        return CLAVES_NOMBRE[nombre]
    return [normalizar(nombre.split()[-1])]


def titulo_menciona(titulo: str, nombre: str) -> bool:
    t = normalizar(titulo)
    return any(c in t for c in claves_nombre(nombre))


def ids_existentes(ruta_meta: Path) -> set[str]:
    if not ruta_meta.exists():
        return set()
    return {fila["video_id"] for fila in leer_csv(ruta_meta)}


def anexar_meta(ruta_meta: Path, filas: list[dict]) -> None:
    nuevo = not ruta_meta.exists()
    ruta_meta.parent.mkdir(parents=True, exist_ok=True)
    with ruta_meta.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS_META)
        if nuevo:
            w.writeheader()
        w.writerows(filas)


def buscar(consulta: str, n: int, dur_min: int, dur_max: int) -> list[dict]:
    """Devuelve los resultados de búsqueda sin descargar (extract_flat)."""
    opciones = {"quiet": True, "extract_flat": True, "skip_download": True}
    with yt_dlp.YoutubeDL(opciones) as ydl:
        info = ydl.extract_info(f"ytsearch{n}:{consulta}", download=False)
    resultados = []
    for e in info.get("entries") or []:
        dur = e.get("duration") or 0
        if dur_min <= dur <= dur_max:
            resultados.append(e)
    return resultados


def descargar(url: str, destino: Path) -> Path | None:
    destino.mkdir(parents=True, exist_ok=True)
    opciones = {
        "quiet": True,
        "format": "bv*[height<=720][vcodec^=avc1]+ba[ext=m4a]/bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720]",  # avc1: OpenCV lo decodifica sin problemas
        "merge_output_format": "mp4",
        "outtmpl": str(destino / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "ffmpeg_location": FFMPEG,
    }
    try:
        with yt_dlp.YoutubeDL(opciones) as ydl:
            info = ydl.extract_info(url, download=True)
        return destino / f"{info['id']}.mp4"
    except yt_dlp.utils.DownloadError as err:
        print(f"  ! no se pudo descargar {url}: {err}", file=sys.stderr)
        return None


def recopilar_reales(args) -> None:
    personas = leer_csv(RAIZ / "personas.csv")
    if args.personas:
        personas = [p for p in personas if p["persona_id"] in args.personas]
    ruta_meta = DATA / "metadatos.csv"
    vistos = ids_existentes(ruta_meta)
    hoy = date.today().isoformat()

    for p in personas:
        print(f"[{p['persona_id']}] {p['nombre']}")
        consultas = [c.format(nombre=p["nombre"]) for c in args.consultas] if args.consultas             else p["consultas"].split("|")
        for consulta in consultas:
            consulta = consulta.strip()
            for e in buscar(consulta, args.por_consulta, args.dur_min, args.dur_max):
                if e["id"] in vistos:
                    continue
                if args.exigir_nombre and not titulo_menciona(e.get("title", ""), p["nombre"]):
                    print(f"   - {e['id']}  (título sin el nombre) {e.get('title', '')[:60]}")
                    continue
                vistos.add(e["id"])
                url = e.get("url") or f"https://www.youtube.com/watch?v={e['id']}"
                archivo = ""
                if not args.solo_metadatos:
                    ruta = descargar(url, DATA / "raw" / p["persona_id"])
                    archivo = str(ruta.relative_to(RAIZ)) if ruta else ""
                anexar_meta(ruta_meta, [{
                    "persona_id": p["persona_id"], "video_id": e["id"], "url": url,
                    "titulo": e.get("title", ""), "canal": e.get("channel") or e.get("uploader", ""),
                    "fecha_publicacion": e.get("upload_date", ""), "duracion_s": e.get("duration", ""),
                    "consulta": consulta, "origen": "candidato_entrevista_no_verificado", "fecha_acceso": hoy,
                    "archivo": archivo,
                }])
                print(f"   + {e['id']}  {e.get('title', '')[:70]}")


def recopilar_deepfakes(args) -> None:
    """Descarga los deepfakes registrados a mano (en circulación)."""
    ruta_meta = DATA / "metadatos_deepfakes.csv"
    hoy = date.today().isoformat()
    for fila in leer_csv(RAIZ / "fuentes_deepfakes.csv"):
        if fila["url"].startswith("["):
            continue  # fila de ejemplo
        ruta = None if args.solo_metadatos else descargar(fila["url"], DATA / "deepfakes_wild" / fila["persona_id"])
        anexar_meta(ruta_meta, [{
            "persona_id": fila["persona_id"], "video_id": ruta.stem if ruta else "", "url": fila["url"],
            "titulo": fila.get("notas", ""), "canal": fila["fuente_verificacion"],
            "fecha_publicacion": fila["fecha_verificacion"], "duracion_s": "",
            "consulta": fila["tipo_reportado"], "origen": "deepfake_wild", "fecha_acceso": hoy,
            "archivo": str(ruta.relative_to(RAIZ)) if ruta else "",
        }])


def descargar_muestra(args) -> None:
    """Descarga N videos por persona a partir de data/metadatos.csv.

    Prefiere duraciones entre --muestra-dur-min y --muestra-dur-max (2-15 min por defecto);
    si no alcanzan, completa con los demás (los más cortos primero).
    Actualiza la columna 'archivo' de metadatos.csv.
    """
    ruta_meta = DATA / "metadatos.csv"
    filas = leer_csv(ruta_meta)
    nombres = {p["persona_id"]: p["nombre"] for p in leer_csv(RAIZ / "personas.csv")}
    personas = sorted({f["persona_id"] for f in filas})
    if args.personas:
        personas = [p for p in personas if p in args.personas]
    for pid in personas:
        propias = [f for f in filas if f["persona_id"] == pid]
        ya = [f for f in propias if f["archivo"] and (RAIZ / f["archivo"]).exists()]
        faltan = args.max_por_persona - len(ya)
        print(f"[{pid}] ya descargados: {len(ya)}; faltan {max(faltan, 0)}")
        if faltan <= 0:
            continue
        def dur(f):
            try:
                return float(f["duracion_s"])
            except ValueError:
                return 1e9
        pendientes = [f for f in propias if f not in ya and not f.get("archivo")]
        if args.exigir_nombre:
            pendientes = [f for f in pendientes if titulo_menciona(f["titulo"], nombres.get(pid, ""))]
        if args.recientes_primero:  # las filas agregadas al final de metadatos.csv (última búsqueda) primero
            pendientes = pendientes[::-1]
        preferidos = [f for f in pendientes if args.muestra_dur_min <= dur(f) <= args.muestra_dur_max]
        otros = [] if args.solo_preferidos else sorted([f for f in pendientes if f not in preferidos], key=dur)
        if len(preferidos) + len(otros) < faltan:
            print(f"   ! solo hay {len(preferidos) + len(otros)} candidatos para {faltan} faltantes")
        for f in preferidos + otros:
            if faltan <= 0:
                break
            ruta = descargar(f["url"], DATA / "raw" / pid)
            if ruta and ruta.exists():
                f["archivo"] = str(ruta.relative_to(RAIZ))
                faltan -= 1
                print(f"   + {f['video_id']}  {dur(f):.0f}s  {f['titulo'][:60]}")
    with ruta_meta.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CAMPOS_META)
        w.writeheader()
        w.writerows(filas)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--personas", nargs="*", help="persona_id a procesar (por defecto todas)")
    ap.add_argument("--por-consulta", type=int, default=5, help="resultados por consulta")
    ap.add_argument("--dur-min", type=int, default=60, help="duración mínima en segundos")
    ap.add_argument("--dur-max", type=int, default=3600, help="duración máxima en segundos")
    ap.add_argument("--solo-metadatos", action="store_true", help="no descargar, solo registrar")
    ap.add_argument("--deepfakes", action="store_true", help="procesar fuentes_deepfakes.csv")
    ap.add_argument("--max-por-persona", type=int, default=0,
                    help="descargar una muestra de N videos por persona desde data/metadatos.csv")
    ap.add_argument("--muestra-dur-min", type=int, default=120, help="duración preferida mínima (s) para la muestra")
    ap.add_argument("--muestra-dur-max", type=int, default=900, help="duración preferida máxima (s) para la muestra")
    ap.add_argument("--solo-preferidos", action="store_true",
                    help="en la muestra, no completar con videos fuera de --muestra-dur-min/max")
    ap.add_argument("--consultas", nargs="*",
                    help="consultas en lugar de las de personas.csv; {nombre} se reemplaza, p. ej. '{nombre} declaraciones'")
    ap.add_argument("--recientes-primero", action="store_true",
                    help="en la muestra, preferir los candidatos agregados más recientemente a metadatos.csv")
    ap.add_argument("--exigir-nombre", action="store_true",
                    help="solo videos cuyo título contiene el apellido de la persona (sin tildes ni mayúsculas; "
                         "'Gian Marco' exige el nombre completo; 'Rodrigo González' acepta 'Peluchín')")
    args = ap.parse_args()
    if args.max_por_persona > 0:
        descargar_muestra(args)
    elif args.deepfakes:
        recopilar_deepfakes(args)
    else:
        recopilar_reales(args)


if __name__ == "__main__":
    main()
