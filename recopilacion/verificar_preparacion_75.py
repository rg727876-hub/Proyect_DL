"""Informa lo que falta para entrenar; solo importa decisiones humanas con archivos coincidentes."""
import argparse,hashlib,json,sys
from collections import Counter,defaultdict
from pathlib import Path
from archivos import read

ROOT=Path(__file__).resolve().parent;DEST=ROOT/'data/preparacion_75'

def reference_version(pid):
    digest=hashlib.sha256()
    for path in sorted((ROOT/'data/referencias'/pid).glob('*')):
        if path.is_file() and path.suffix.lower() in ['.jpg','.wav']:
            digest.update(path.name.encode());digest.update(path.read_bytes())
    return digest.hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--revision-humana',type=Path)
    parser.add_argument('--exigir-listo',action='store_true');args=parser.parse_args()
    people=read(ROOT/'personas.csv');active={p['persona_id'] for p in people}
    approved=set();invalid=[];review_hash=None
    if args.revision_humana:
        review=read(args.revision_humana);review_hash=hashlib.sha256(args.revision_humana.read_bytes()).hexdigest()
        ids=[row.get('persona_id') for row in review]
        if len(ids)!=len(set(ids)):raise ValueError('Hay personas repetidas en la revisión; no se importó ninguna aprobación')
        for row in review:
            pid=row.get('persona_id','')
            if pid not in active:invalid.append(dict(persona_id=pid,motivo='fuera_de_seleccion'));continue
            if row.get('version_archivos')!=reference_version(pid):invalid.append(dict(persona_id=pid,motivo='version_no_coincide'));continue
            if row.get('estado_revision')=='Referencia aceptada tras revisión' and all(row.get(k,'').lower()=='true' for k in ['rostro_comprobado','voz_comprobada','fuentes_independientes']):approved.add(pid)
    manifest_path=DEST/'manifiesto_provisional.csv';manifest=read(manifest_path) if manifest_path.exists() else []
    plan=read(DEST/'particion_propuesta.csv');assignment={r['persona_id']:r['split_propuesto'] for r in plan}
    counts=Counter(row['persona_id_candidata'] for row in manifest)
    references={r['video_id'] for r in read(ROOT/'data/videos_referencia.csv') if r.get('video_id')}
    by_video=defaultdict(set)
    for row in manifest:by_video[row['video_id']].add(row['split_propuesto'])
    leaks=[vid for vid,splits in by_video.items() if len(splits)>1]
    reference_leaks=sorted(set(by_video)&references)
    visual_path=ROOT/'data/revision_referencias/similitudes_actuales.json'
    visual=json.loads(visual_path.read_text(encoding='utf-8'))['comparaciones'] if visual_path.exists() else []
    visual_cross=[p for p in visual if assignment.get(p['archivo_a'])!=assignment.get(p['archivo_b'])]
    missing=[p['persona_id'] for p in people if not counts[p['persona_id']]]
    qc_file=DEST/'validacion_medios_resumen.json'
    qc_status=json.loads(qc_file.read_text(encoding='utf-8')) if qc_file.exists() else {}
    excluded=set(qc_status.get('archivos_con_fallo',[]))|set(qc_status.get('clips_con_encuadre_para_revisar',qc_status.get('clips_nuevos_con_encuadre_para_revisar',[])))
    usable=Counter(row['persona_id_candidata'] for row in manifest if row['clip_id'] not in excluded)
    insufficient=[dict(persona_id=pid,clips_candidatos=counts[pid],candidatos_tecnicamente_validos=usable[pid],faltan_candidatos=20-usable[pid])
        for pid,split in assignment.items() if split in ['val','test'] and usable[pid]<20]
    pending=[]
    from calidad_referencias import comprobar_registro
    quality_path=ROOT/'data/revision_referencias/calidad_referencias.json'
    quality={r['persona_id']:r for r in json.loads(quality_path.read_text(encoding='utf-8'))['referencias']} if quality_path.exists() else {}
    quality_errors=[]
    for pid in sorted(active):
        reason=comprobar_registro(quality.get(pid),reference_version(pid))
        if reason:quality_errors.append(dict(persona_id=pid,motivo=reason))
    if quality_errors:pending.append('Resolver fallos o auditorías de calidad pendientes en '+str(len(quality_errors))+' referencias')
    if len(approved)!=75:pending.append('Validar las referencias de las 75 personas; faltan '+str(75-len(approved)))
    if missing:pending.append('Completar o revisar cobertura de '+str(len(missing))+' personas sin clips provisionales')
    if insufficient:pending.append('Recopilar más candidatos para '+str(len(insufficient))+' personas de evaluación con menos de 20 clips técnicamente utilizables; la aceptación humana puede reducir aún más esa cobertura')
    if leaks or reference_leaks:pending.append('Corregir cruces de videos entre particiones o referencias usadas como consultas')
    if visual_cross:pending.append('Revisar similitudes entre referencias asignadas a particiones diferentes; no prueban identidad')
    media_qc=DEST/'validacion_medios_resumen.json'
    if media_qc.exists():
        media_status=json.loads(media_qc.read_text(encoding='utf-8'))
        if media_status['archivos_con_fallo']:pending.append('Corregir archivos que no superan la lectura de medios')
        framing=media_status.get('clips_con_encuadre_para_revisar',media_status['clips_nuevos_con_encuadre_para_revisar'])
        # Las exclusiones conocidas no bloquean un subconjunto aprobado de otros clips.
        # El exportador rechaza expresamente si una revisión intenta aceptar esos IDs.
    else:pending.append('Falta comprobar la lectura y el encuadre de los archivos')
    if not manifest or any(r.get('etiqueta_autenticidad')=='pendiente' for r in manifest):pending.append('Validar autenticidad y etiquetas de los clips; las etiquetas heredadas no se aprobaron de nuevo')
    pending.extend(['Preparar y revisar las manipulaciones controladas del protocolo','Construir descripciones supervisadas fieles a las modificaciones documentadas'])
    result=dict(apto_entrenar=not pending,personas_activas=75,referencias_aceptadas_por_revisor=len(approved),revision_sha256=review_hash,
        referencias_con_bloqueo_tecnico=quality_errors,
        revisiones_invalidas=invalid,clips_provisionales=len(manifest),personas_sin_clips=missing,
        personas_eval_bajo_minimo_candidatos=insufficient,
        clips_candidatos_tecnicamente_utilizables=sum(usable.values()),exclusiones_tecnicas=sorted(excluded),
        videos_en_varias_particiones=leaks,videos_referencia_en_consultas=reference_leaks,
        comparaciones_visuales_entre_particiones=visual_cross,pendientes=pending,
        limite='Una revisión humana importada registra lo declarado por el revisor; no sustituye la revisión de las muestras ni verifica automáticamente identidad.')
    DEST.mkdir(exist_ok=True,parents=True)
    (DEST/'estado_para_entrenar.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if args.exigir_listo and pending:sys.exit(2)

if __name__=='__main__':main()
