"""Audita documentos y archivos de fichas con alertas; no identifica personas."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from archivos import read
from calidad_referencias import comprobar_registro
from verificar_preparacion_75 import reference_version

ROOT=Path(__file__).resolve().parent
DEST=ROOT/'data/revision_referencias'


def main():
    summary=json.loads((DEST/'resumen.json').read_text(encoding='utf-8'))
    sources=json.loads((DEST/'procedencia_actual.json').read_text(encoding='utf-8'))
    source_by_id={r['persona_id']:r for r in sources['fuentes']}
    quality={r['persona_id']:r for r in json.loads((DEST/'calidad_referencias.json').read_text(encoding='utf-8'))['referencias']}
    queries={r['video_id'] for r in read(ROOT/'data/preparacion_75/manifiesto_provisional.csv')}
    refs={r['persona_id']:r for r in read(ROOT/'data/videos_referencia.csv')}
    by_hash=defaultdict(list)
    for row in summary:
        for path in (ROOT/'data/referencias'/row['persona_id']).iterdir():
            if path.suffix.lower() in ('.jpg','.wav'):
                by_hash[hashlib.sha256(path.read_bytes()).hexdigest()].append(path.relative_to(ROOT).as_posix())
    duplicates=[paths for paths in by_hash.values() if len({Path(p).parent.name for p in paths})>1]
    rows=[]
    for old in summary:
        if not old.get('observaciones'):continue
        pid=old['persona_id'];source=source_by_id.get(pid,{})
        technical=comprobar_registro(quality.get(pid),reference_version(pid))
        rows.append(dict(persona_id=pid,nombre_candidato=old['nombre'],
                         version_archivos=reference_version(pid),bloqueo_tecnico=technical,
                         fuente_url=source.get('fuente',''),titulo=source.get('titulo',''),
                         publicador=source.get('publicador',''),fecha_consulta_utc=sources['fecha_utc'],
                         metadatos_fuente_disponibles=bool(source.get('consulta_completada') and source.get('publicador') and source.get('titulo')),
                         fuente_consulta_coincide_con_registro=source.get('video_id')==refs[pid]['video_id'],
                         video_referencia_usado_como_consulta=refs[pid]['video_id'] in queries,
                         alerta_por_resolver=old['observaciones'],
                         identidad='pendiente',hablante='pendiente',autenticidad='pendiente'))
    result=dict(fichas_con_alertas=len(rows),fichas_con_calidad_tecnica_correcta=sum(not r['bloqueo_tecnico'] for r in rows),
                fuentes_con_metadatos_disponibles=sum(r['metadatos_fuente_disponibles'] for r in rows),
                archivos_identicos_entre_carpetas=duplicates,referencias=rows,
                alcance='Revisión documental y de archivos; los nombres son etiquetas candidatas. No acredita identidad, hablante, autenticidad ni derechos de uso.')
    (DEST/'auditoria_documental_alertas.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('referencias',)},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
