"""Audita trazabilidad, duplicados exactos y cobertura sin inventar etiquetas reales/falsas."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from archivos import read
from verificar_preparacion_75 import reference_version

ROOT = Path(__file__).resolve().parent
PREP = ROOT / 'data/preparacion_75'


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def audit():
    rows = read(PREP / 'manifiesto_provisional.csv')
    people = read(ROOT / 'personas.csv')
    metadata = {(r['persona_id'],r['video_id']): r for r in read(ROOT / 'data/base_v3/metadatos.csv') + read(ROOT / 'data/metadatos.csv')}
    inherited = {(r['persona_id'],r['video_id'],float(r['inicio_s']),float(r['fin_s'])):r for r in read(ROOT/'data/base_v3/manifest.csv')}
    inherited_errors=[]
    refs = {r['persona_id']: r for r in json.loads((ROOT / 'data/revision_referencias/resumen.json').read_text(encoding='utf-8'))}
    plan = {r['persona_id']: r['split_propuesto'] for r in read(PREP / 'particion_propuesta.csv')}
    media = {}
    for line in (PREP / 'validacion_medios.jsonl').read_text(encoding='utf-8').splitlines():
        record = json.loads(line)
        media[record['clip_id']] = record
    inventories, hashes, reference_hashes = [], defaultdict(list), defaultdict(list)
    by_person = Counter(r['persona_id_candidata'] for r in rows)
    for person in people:
        for path in (ROOT / 'data/referencias' / person['persona_id']).glob('*'):
            if path.suffix.lower() in ['.jpg', '.wav']:
                reference_hashes[digest(path)].append(dict(persona_id=person['persona_id'],archivo=path.name))
    for row in rows:
        path = (ROOT / row['archivo']).resolve()
        if not path.is_relative_to(PREP.resolve()):
            raise ValueError('Ruta de clip fuera de la preparación: ' + row['clip_id'])
        stat = path.stat()
        sha = digest(path)
        hashes[sha].append(dict(clip_id=row['clip_id'],persona_id=row['persona_id_candidata'],split=row['split_propuesto']))
        checked = media.get(row['clip_id'], {})
        source = metadata.get((row['persona_id_candidata'],row['video_id']), {})
        if row['procedencia']=='dataset_v3_heredado':
            original=inherited.get((row['persona_id_candidata'],row['video_id'],float(row['inicio_s']),float(row['fin_s'])),{})
            if not original or row.get('etiqueta_original')!=original.get('etiqueta') or original.get('clase')!='real':
                inherited_errors.append(row['clip_id'])
        current = checked.get('bytes') == stat.st_size and checked.get('mtime_ns') == stat.st_mtime_ns
        technical = current and checked.get('lectura_ok') is True and not checked.get('encuadre_revisar')
        inventories.append(dict(clip_id=row['clip_id'],persona_id_candidata=row['persona_id_candidata'],
            split=row['split_propuesto'],version_video=sha,control_tecnico_vigente=technical,comprobacion_vigente=current,
            alerta_tecnica='encuadre' if checked.get('encuadre_revisar') else ('lectura' if not checked.get('lectura_ok') else ''),
            etiqueta_original=row.get('etiqueta_original',''),etiqueta_actual='pendiente',
            titulo_fuente=source.get('titulo',''),canal_fuente=source.get('canal',''),
            fecha_publicacion=source.get('fecha_publicacion',''),fecha_acceso=source.get('fecha_acceso',''),
            url_fuente='https://www.youtube.com/watch?v='+row['video_id']+'&t='+str(int(float(row['inicio_s'])))+'s',
            fuente_con_metadatos=bool(source)))
    duplicates = [group for group in hashes.values() if len(group)>1]
    ref_duplicates = [group for group in reference_hashes.values() if len({r['persona_id'] for r in group})>1]
    valid_counts=Counter(r['persona_id_candidata'] for r in inventories if r['control_tecnico_vigente'])
    priorities = []
    for person in people:
        pid=person['persona_id'];row=refs[pid];count=by_person[pid]
        gap=max(0,20-valid_counts[pid]) if plan[pid] in ['val','test'] else 0
        priorities.append(dict(persona_id=pid,nombre=person['nombre'],split=plan[pid],clips_candidatos=count,
            candidatos_tecnicamente_validos=valid_counts[pid],faltan_candidatos_para_minimo_eval=gap,alertas_referencia=row['observaciones'],
            estado_referencia='pendiente_revision_humana',version_referencia=reference_version(pid)))
    result=dict(personas=len(people),clips=len(rows),referencias_con_alertas=sum(bool(p['alertas_referencia']) for p in priorities),
        clips_sin_control_vigente=[r['clip_id'] for r in inventories if not r['comprobacion_vigente']],
        clips_con_alertas_tecnicas=[r['clip_id'] for r in inventories if not r['control_tecnico_vigente']],
        clips_sin_metadatos_fuente=[r['clip_id'] for r in inventories if not r['fuente_con_metadatos']],
        etiquetas_heredadas_con_discrepancia=inherited_errors,
        fuentes_sin_fecha_publicacion=sorted({r['url_fuente'].split('&')[0] for r in inventories if not r['fecha_publicacion']}),
        duplicados_exactos=duplicates,duplicados_exactos_entre_particiones=[g for g in duplicates if len({r['split'] for r in g})>1],
        referencias_identicas_entre_registros=ref_duplicates,
        cobertura_eval_insuficiente=[p for p in priorities if p['faltan_candidatos_para_minimo_eval']],
        etiquetas_nuevas_asignadas=0,
        limite='Los hashes detectan archivos idénticos, no republicaciones recodificadas. Metadatos y calidad técnica no certifican identidad, hablante, autenticidad ni permiso de uso.')
    dest=PREP/'auditoria_etiquetas';dest.mkdir(exist_ok=True)
    for name,records in [('inventario_clips.csv',inventories),('prioridades_personas.csv',priorities)]:
        with (dest/name).open('w',encoding='utf-8-sig',newline='') as target:
            writer=csv.DictWriter(target,fieldnames=list(records[0]),delimiter=';');writer.writeheader();writer.writerows(records)
    (dest/'resumen.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['fuentes_sin_fecha_publicacion','cobertura_eval_insuficiente']},ensure_ascii=False,indent=2))
    print('Personas de evaluación bajo el mínimo:',len(result['cobertura_eval_insuficiente']))
    return result


if __name__ == '__main__':
    audit()
