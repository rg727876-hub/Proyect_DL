"""Busca fuentes nuevas para la cobertura pendiente, sin aprobar etiquetas ni cambiar splits.

Descarga como máximo dos fuentes candidatas por persona y diez ventanas por fuente.
Si la plataforma pide autenticación o presenta un bloqueo, detiene las consultas.
"""
import argparse,csv,json,unicodedata
from collections import Counter
from datetime import date
from pathlib import Path
import imageio_ffmpeg,yt_dlp
from archivos import read
from ventanas_candidatas import init_worker,process,write_csv
import validar_medios_provisionales as media
from exportar_dataset75_validado import sha

ROOT=Path(__file__).resolve().parent;PREP=ROOT/'data/preparacion_75'
STATE=PREP/'cobertura_adicional';STATE.mkdir(exist_ok=True)


class BloqueoPlataforma(RuntimeError):pass


def normalize(value):
    return ''.join(c for c in unicodedata.normalize('NFKD',value.lower()) if not unicodedata.combining(c))


def check_error(error):
    message=str(error)
    if any(word in message.lower() for word in ['sign in','not a bot','captcha','429','confirm your age']):
        raise BloqueoPlataforma('La plataforma pide autenticación o limita el acceso; no se intentará eludirla.')


def options():
    return dict(quiet=True,no_warnings=True,noprogress=True,socket_timeout=15,retries=1,extractor_retries=1,noplaylist=True,
        js_runtimes={'node':{}},ffmpeg_location=imageio_ffmpeg.get_ffmpeg_exe())


def append_metadata(row):
    path=ROOT/'data/metadatos.csv';rows=read(path)
    if any(r['video_id']==row['video_id'] for r in rows):return
    with path.open('a',encoding='utf-8',newline='') as out:
        csv.DictWriter(out,fieldnames=list(rows[0])).writerow(row)


def update(rows,new):
    if not new:return
    existing={r['clip_id'] for r in rows}
    rows.extend(r for r in new if r['clip_id'] not in existing)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    write_csv(PREP/'manifiesto_provisional.csv',rows,fields)
    coverage=read(PREP/'cobertura_por_persona.csv')
    for person in coverage:
        own=[r for r in rows if r['persona_id_candidata']==person['persona_id']]
        person['clips_heredados']=sum(r['procedencia']=='dataset_v3_heredado' for r in own)
        person['clips_nuevos_provisionales']=len(own)-person['clips_heredados']
        person['total_provisional']=len(own);person['apto_entrenar']=False
    write_csv(PREP/'cobertura_por_persona.csv',coverage)
    path=PREP/'revision_clips_pendiente.csv';reviews=read(path);known={r['clip_id'] for r in reviews}
    for row in new:
        if row['clip_id'] in known:continue
        review={k:'' for k in reviews[0]}
        review.update(clip_id=row['clip_id'],version_video=sha(ROOT/row['archivo']),persona_id_candidata=row['persona_id_candidata'],estado_revision='pendiente',sincronia_labial_verificada=False,sincronia_labial='no_verificada')
        reviews.append(review)
    write_csv(path,reviews)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--personas',nargs='*')
    parser.add_argument('--consulta',default='{nombre} entrevista')
    parser.add_argument('--exigir-contexto-entrevista',action='store_true')
    parser.add_argument('--video-url',help='Fuente directa documentada; usar junto a una única persona')
    parser.add_argument('--duracion-maxima',type=int,default=1500)
    args=parser.parse_args()
    if not 60<=args.duracion_maxima<=3600:parser.error('La duración máxima debe estar entre 60 y 3600 segundos')
    if args.video_url and (not args.personas or len(args.personas)!=1):parser.error('--video-url requiere una única persona')
    rows=read(PREP/'manifiesto_provisional.csv');plan=read(PREP/'particion_propuesta.csv')
    counts=Counter(r['persona_id_candidata'] for r in rows)
    pending=[p for p in plan if p['split_propuesto'] in ['val','test'] and counts[p['persona_id']]<20]
    if args.personas:pending=[p for p in pending if p['persona_id'] in args.personas]
    used={r['video_id'] for r in read(ROOT/'data/metadatos.csv')+read(ROOT/'data/base_v3/metadatos.csv')+read(ROOT/'data/videos_referencia.csv')}
    initialized=False
    history=STATE/'resultado.json'
    report=json.loads(history.read_text(encoding='utf-8')).get('resultados',[]) if history.exists() else []
    try:
        for person in pending:
            pid=person['persona_id'];need=20-counts[pid];query=args.consulta.format(nombre=person['nombre'])
            print(pid,person['nombre'],'faltan candidatos:',need,flush=True)
            opts=options();opts.update(extract_flat='in_playlist')
            with yt_dlp.YoutubeDL(opts) as ydl:
                result=ydl.extract_info(args.video_url or 'ytsearch8:'+query,download=False)
            if args.video_url:result={'entries':[result]}
            attempts=0
            for candidate in result.get('entries',[]):
                vid=candidate.get('id','');title=candidate.get('title','')
                if not vid or vid in used or normalize(person['nombre'].split()[-1]) not in normalize(title):continue
                if args.exigir_contexto_entrevista and not any(word in normalize(title) for word in ['entrevista','interview','conversa','podcast','confiesa','confess','cuenta','talks','habla','reveals','la linares']):continue
                if any(word in normalize(title) for word in ['deepfake','videoclip','video oficial','concierto','cover','canta en']):continue
                duration=candidate.get('duration') or 0
                if duration and not 60<=duration<=args.duracion_maxima:continue
                if attempts>=2 or need<=0:break
                attempts+=1;used.add(vid)
                folder=ROOT/'data/raw'/pid;folder.mkdir(parents=True,exist_ok=True)
                opts=options();opts.update(format='bestvideo[height<=720]+bestaudio/best[height<=720]/best',merge_output_format='mp4',outtmpl=str(folder/'%(id)s.%(ext)s'),writethumbnail=False)
                print('Fuente candidata:',vid,title[:90],flush=True)
                try:
                    with yt_dlp.YoutubeDL(opts) as ydl:
                        info=ydl.extract_info('https://www.youtube.com/watch?v='+vid,download=False)
                        if not 60<=(info.get('duration') or 0)<=args.duracion_maxima:continue
                        ydl.download(['https://www.youtube.com/watch?v='+vid])
                    files=[p for p in folder.glob(vid+'.*') if p.suffix in ['.mp4','.webm','.mkv']]
                    if len(files)!=1:raise ValueError('No se obtuvo un único archivo de video final')
                    source=dict(persona_id=pid,video_id=vid,url='https://www.youtube.com/watch?v='+vid,titulo=info.get('title',''),canal=info.get('channel') or info.get('uploader',''),fecha_publicacion=info.get('upload_date',''),duracion_s=info.get('duration',''),consulta=query,origen='candidato_entrevista_no_verificado',fecha_acceso=date.today().isoformat(),archivo=files[0].relative_to(ROOT).as_posix())
                    append_metadata(source)
                    if not initialized:init_worker();media.init();initialized=True
                    result=process((source,dict(muestras_por_video=100,clips_por_video=min(10,need),min_habla=.8)))
                    good=[];checks=[]
                    for row in result.get('clips',[]):
                        row['split_propuesto']=person['split_propuesto'];row['correccion_encuadre']=''
                        checked=media.check(row)
                        if checked.get('lectura_ok') and not checked.get('encuadre_revisar'):
                            good.append(row);checks.append(checked)
                    with (PREP/'validacion_medios.jsonl').open('a',encoding='utf-8') as journal:
                        for record in checks:journal.write(json.dumps(record,ensure_ascii=False)+'\n')
                    update(rows,good);counts[pid]+=len(good);need=20-counts[pid]
                    record=dict(persona_id=pid,video_id=vid,clips_tecnicamente_validos=len(good),faltan_candidatos=max(0,need),identidad_confirmada=False,etiquetas_asignadas=0)
                    report.append(record);print(record,flush=True)
                except Exception as error:
                    check_error(error);report.append(dict(persona_id=pid,video_id=vid,error=str(error)[:500]))
                    print('No se completó esta fuente:',str(error)[:180],flush=True)
    except Exception as error:
        check_error(error)
        raise
    finally:
        current_rows=read(PREP/'manifiesto_provisional.csv')
        by_video=Counter(row['video_id'] for row in current_rows)
        for record in report:record['incluidos_en_manifiesto']=by_video[record['video_id']]
        included=sum(by_video[vid] for vid in {r['video_id'] for r in report})
        (STATE/'resultado.json').write_text(json.dumps(dict(resultados=report,clips_adicionales_en_manifiesto=included,etiquetas_asignadas=0),ensure_ascii=False,indent=2),encoding='utf-8')
    print('Candidatos adicionales en el manifiesto:',included,flush=True)


if __name__=='__main__':main()
