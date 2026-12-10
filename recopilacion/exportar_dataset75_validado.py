"""Crea el paquete para el kit de entrenamiento solo con revisiones humanas coincidentes.

--plantilla produce un CSV pendiente, sin aprobar muestras.
--exportar exige revisiones de referencias y clips; no usa las etiquetas heredadas como aprobación.
"""
import argparse,csv,hashlib,json,shutil
from collections import Counter
from pathlib import Path
from archivos import read
from verificar_preparacion_75 import reference_version
from calidad_referencias import comprobar_registro

ROOT=Path(__file__).resolve().parent;PREP=ROOT/'data/preparacion_75'
CLIP_CHECKS=['clip_revisado','rostro_coincide','hablante_coincide','fuente_comprobada','autenticidad_comprobada']

def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()

def write(path,rows,separator=';'):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter=separator);w.writeheader();w.writerows(rows)

def unique(rows,key):
    ids=[r[key] for r in rows]
    if len(ids)!=len(set(ids)):raise ValueError('Revisión con registros duplicados: '+key)
    return dict(zip(ids,rows))

def export(people,manifest,ref_review,clip_review,destination,min_eval,verify_only=False):
    unique(manifest,'clip_id')
    references=unique(read(ref_review),'persona_id');reviews=unique(read(clip_review),'clip_id')
    active={p['persona_id'] for p in people};errors=[]
    quality_path=ROOT/'data/revision_referencias/calidad_referencias.json'
    quality=unique(json.loads(quality_path.read_text(encoding='utf-8'))['referencias'],'persona_id') if quality_path.exists() else {}
    for pid in sorted(active):
        quality_error=comprobar_registro(quality.get(pid),reference_version(pid))
        if quality_error:errors.append(pid+': '+quality_error)
        row=references.get(pid,{})
        if row.get('estado_revision')!='Referencia aceptada tras revisión' or not all(row.get(k,'').lower()=='true' for k in ['rostro_comprobado','voz_comprobada','fuentes_independientes']):errors.append(pid+': referencia sin aceptación completa')
        elif row.get('version_archivos')!=reference_version(pid):errors.append(pid+': cambió la referencia desde su revisión')
    accepted=[]
    for row in manifest:
        review=reviews.get(row['clip_id'],{})
        if review.get('estado_revision','').lower()!='aceptado':continue
        if review.get('persona_id_candidata')!=row['persona_id_candidata']:errors.append(row['clip_id']+': la persona candidata cambió en la revisión');continue
        if review.get('etiqueta','').lower()!='real' or not all(review.get(k,'').lower()=='true' for k in CLIP_CHECKS) or not review.get('evidencia_autenticidad','').strip():
            errors.append(row['clip_id']+': faltan revisión individual, procedencia, evidencia o comprobaciones de la base');continue
        if review.get('sincronia_labial_verificada','').lower()=='true' and review.get('sincronia_labial') not in ['sincronizado','desincronizado','no_evaluable']:errors.append(row['clip_id']+': etiqueta de sincronía inválida');continue
        path=(ROOT/row['archivo']).resolve()
        if not path.is_relative_to(PREP.resolve()) or not path.is_file():errors.append(row['clip_id']+': archivo no permitido');continue
        if review.get('version_video')!=sha(path):errors.append(row['clip_id']+': el video cambió desde su revisión');continue
        accepted.append((row,review))
    counts=Counter(row['persona_id_candidata'] for row,_ in accepted)
    plan={p['persona_id']:p for p in read(PREP/'particion_propuesta.csv')}
    for pid in sorted(active):
        if not counts[pid]:errors.append(pid+': no hay clips base aceptados')
        elif plan[pid]['split_propuesto'] in ['val','test'] and counts[pid]<min_eval:errors.append(pid+': menos de '+str(min_eval)+' clips aceptados para evaluación')
    qc=json.loads((PREP/'validacion_medios_resumen.json').read_text(encoding='utf-8'))
    bad=set(qc['archivos_con_fallo'])|set(qc.get('clips_con_encuadre_para_revisar',qc['clips_nuevos_con_encuadre_para_revisar']))
    media={}
    with (PREP/'validacion_medios.jsonl').open(encoding='utf-8') as source:
        for line in source:
            if line.strip():
                checked=json.loads(line);media[checked['clip_id']]=checked
    for row,_ in accepted:
        if row['clip_id'] in bad:errors.append(row['clip_id']+': control técnico pendiente')
        checked=media.get(row['clip_id'],{});stat=(ROOT/row['archivo']).stat()
        if not checked.get('lectura_ok') or checked.get('encuadre_revisar') or checked.get('bytes')!=stat.st_size or checked.get('mtime_ns')!=stat.st_mtime_ns:
            errors.append(row['clip_id']+': falta control técnico vigente del archivo')
        if row['split_propuesto']!=plan[row['persona_id_candidata']]['split_propuesto']:
            errors.append(row['clip_id']+': partición distinta de la propuesta por persona')
    hashes={}
    for row,review in accepted:
        previous=hashes.setdefault(review['version_video'],row['split_propuesto'])
        if previous!=row['split_propuesto']:errors.append(row['clip_id']+': archivo idéntico en distintas particiones')
    reference_ids={r['video_id'] for r in read(ROOT/'data/videos_referencia.csv') if r.get('video_id')}
    video_splits={}
    for row,_ in accepted:
        if row['video_id'] in reference_ids:errors.append(row['clip_id']+': video de referencia usado como consulta')
        previous=video_splits.setdefault(row['video_id'],row['split_propuesto'])
        if previous!=row['split_propuesto']:errors.append(row['video_id']+': aparece en distintas particiones')
    validation=dict(apto_exportar_base=not errors,exportado=False,clips_aceptados_con_version_coincidente=len(accepted),
        clips_aceptados_por_persona=dict(counts),revision_referencias_sha256=sha(ref_review),
        revision_clips_sha256=sha(clip_review),pendientes=errors)
    (PREP/'pendientes_exportacion.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2),encoding='utf-8')
    if errors:
        raise ValueError('No se exportó: faltan revisiones o controles. Ver pendientes_exportacion.json')
    if verify_only:
        print('Revisión de base válida. No se copió ningún archivo ni se activó el entrenamiento.')
        return validation
    destination=destination.resolve();allowed=(ROOT/'data').resolve()
    if not destination.is_relative_to(allowed):raise ValueError('El paquete debe quedar dentro de recopilacion/data')
    if destination.exists():raise ValueError('El destino ya existe; no se sobrescribe un paquete anterior')
    staging=destination.with_name(destination.name+'_en_construccion')
    if staging.exists():raise ValueError('Hay una exportación anterior incompleta; revisar antes de continuar')
    staging.mkdir(parents=True);output=[]
    for row,review in accepted:
        pid=row['persona_id_candidata'];split=plan[pid]['split_propuesto'];relative=Path('clips')/split/pid/(row['clip_id']+'.mp4')
        target=staging/relative;target.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(ROOT/row['archivo'],target)
        verified=review.get('sincronia_labial_verificada','').lower()=='true'
        synchrony=review.get('sincronia_labial','')
        if verified and synchrony not in ['sincronizado','desincronizado','no_evaluable']:raise ValueError('Etiqueta de sincronía inválida')
        if sha(target)!=review['version_video']:raise ValueError('El video copiado difiere del revisado: '+row['clip_id'])
        output.append(dict(ruta=relative.as_posix(),sha256_video=review['version_video'],split=split,persona_id=pid,video_id=row['video_id'],inicio_s=row['inicio_s'],fin_s=row['fin_s'],etiqueta=0,clase='real',origen='base_aceptada_por_revisor',
            evidencia_autenticidad=review['evidencia_autenticidad'],sincronia_labial_verificada=verified,sincronia_labial=synchrony if verified else 'no_verificada'))
    for person in people:
        pid=person['persona_id'];folder=staging/'referencias'/pid;folder.mkdir(parents=True)
        for source in (ROOT/'data/referencias'/pid).iterdir():
            if source.is_file() and source.suffix.lower() in ['.jpg','.wav']:shutil.copy2(source,folder/source.name)
    write(staging/'manifest.csv',output,',');write(staging/'personas.csv',people)
    write(staging/'particion.csv',[dict(persona_id=p['persona_id'],nombre=p['nombre'],particion=plan[p['persona_id']]['split_propuesto']) for p in people],',')
    shutil.copy2(ROOT/'data/videos_referencia.csv',staging/'videos_referencia.csv')
    shutil.copy2(ref_review,staging/'revision_referencias.csv');shutil.copy2(clip_review,staging/'revision_clips.csv')
    protected=['manifest.csv','personas.csv','particion.csv','videos_referencia.csv','revision_referencias.csv','revision_clips.csv']
    protected.extend(p.relative_to(staging).as_posix() for p in sorted((staging/'referencias').rglob('*')) if p.is_file())
    (staging/'trazabilidad.json').write_text(json.dumps(dict(version_formato=1,archivos_sha256={relative:sha(staging/relative) for relative in protected},revision_referencias_sha256=sha(ref_review),revision_clips_sha256=sha(clip_review),minimo_clips_evaluacion=min_eval,clips=len(output),personas=len(people),alcance='Aceptaciones declaradas por el revisor; base para generar variantes controladas, no un modelo entrenado.'),ensure_ascii=False,indent=2),encoding='utf-8')
    staging.replace(destination)
    validation.update(exportado=True,destino=str(destination))
    (PREP/'pendientes_exportacion.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Paquete exportado:',destination)

if __name__=='__main__':
    parser=argparse.ArgumentParser();mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--plantilla',action='store_true');mode.add_argument('--exportar',action='store_true');mode.add_argument('--verificar',action='store_true')
    parser.add_argument('--revision-referencias',type=Path);parser.add_argument('--revision-clips',type=Path)
    parser.add_argument('--destino',type=Path,default=ROOT/'data/dataset75_validado');parser.add_argument('--min-clips-eval',type=int,default=20)
    args=parser.parse_args();people=read(ROOT/'personas.csv');manifest=read(PREP/'manifiesto_provisional.csv')
    if args.min_clips_eval<1:raise SystemExit('El mínimo de clips para evaluación debe ser positivo')
    if args.plantilla:
        target=PREP/'revision_clips_pendiente.csv'
        if target.exists():raise SystemExit('La plantilla ya existe; no se sobrescriben decisiones de revisión')
        rows=[dict(clip_id=r['clip_id'],version_video=sha(ROOT/r['archivo']),persona_id_candidata=r['persona_id_candidata'],estado_revision='pendiente',etiqueta='',clip_revisado='',rostro_coincide='',hablante_coincide='',fuente_comprobada='',autenticidad_comprobada='',evidencia_autenticidad='',sincronia_labial_verificada=False,sincronia_labial='no_verificada',observacion='') for r in manifest]
        write(target,rows);print('Plantilla pendiente creada:',target)
    elif args.exportar or args.verificar:
        if not args.revision_referencias or not args.revision_clips:raise SystemExit('Indica ambas revisiones humanas; no se creó ningún paquete.')
        try:export(people,manifest,args.revision_referencias,args.revision_clips,args.destino,args.min_clips_eval,verify_only=args.verificar)
        except ValueError as error:raise SystemExit(str(error))
    else:parser.print_help()
