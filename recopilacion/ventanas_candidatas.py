"""Extracción técnica de ventanas candidatas; no verifica identidad ni autenticidad."""
import csv,json,math,subprocess,time
from collections import Counter
from pathlib import Path
import cv2,numpy as np,imageio_ffmpeg
from filtrar import cargar_detector,cargar_vad,extraer_audio,mascara_habla,movimiento_rostro
ROOT=Path(__file__).resolve().parent
DEST=ROOT/'data/preparacion_75'
WORK={}

def write_csv(path,rows,fields=None):
    path.parent.mkdir(exist_ok=True,parents=True)
    fields=fields or list(rows[0])
    temp=path.with_suffix('.csv.tmp')
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,delimiter=';');w.writeheader();w.writerows(rows)
    temp.replace(path)


def init_worker():
    cv2.setNumThreads(1);WORK['detector']=cargar_detector();WORK['vad']=cargar_vad()


def process(job):
    row,options=job;pid=row['persona_id'];vid=row['video_id'];source=ROOT/row['archivo']
    state_path=DEST/'fuentes'/(vid+'.json');state_path.parent.mkdir(exist_ok=True)
    stat=source.stat();fingerprint=dict(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,**options)
    if state_path.exists():
        previous=json.loads(state_path.read_text(encoding='utf-8'))
        if previous.get('huella')==fingerprint and not previous.get('error') and all((ROOT/r['archivo']).is_file() for r in previous.get('clips',[])):
            return previous
    started=time.time();counts=Counter();candidates=[];clips=[];error=''
    cache=DEST/'cache_audio'/(vid+'.wav');cache.parent.mkdir(exist_ok=True)
    try:
        extraer_audio(source,cache);speech=mascara_habla(cache,WORK['vad'])
        cap=cv2.VideoCapture(str(source));fps=cap.get(cv2.CAP_PROP_FPS);frames=cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if fps<=0:raise ValueError('FPS inválido')
        duration=frames/fps
        slots=np.arange(2,max(2,duration-3),2,dtype=float)
        if len(slots)>options['muestras_por_video']:
            slots=slots[np.linspace(0,len(slots)-1,options['muestras_por_video']).astype(int)]
        for start in slots:
            counts['evaluadas']+=1;a=int(start*16000);b=a+32000
            fraction=float(speech[a:b].mean()) if b<=len(speech) else 0
            if fraction<options['min_habla']:counts['poca_habla']+=1;continue
            crops=[];bad=''
            for offset in [.25,.75,1.25,1.75]:
                cap.set(cv2.CAP_PROP_POS_FRAMES,int((start+offset)*fps));ok,img=cap.read()
                if not ok:bad='imagen_ilegible';break
                img=WORK['detector'].reducir(img);h,w=img.shape[:2]
                faces=[f for f in WORK['detector'].detectar(img) if f[2]*f[3]>=.02*h*w]
                if len(faces)!=1:bad='cero_o_varios_rostros';break
                face=faces[0]
                if face[14]<.9:bad='deteccion_debil';break
                crops.append((img,face[:4]))
            if bad:counts[bad]+=1;continue
            movement=movimiento_rostro(crops[0],crops[-1])
            if not math.isfinite(movement):counts['recorte_inconsistente']+=1;continue
            if movement<2:counts['rostro_estatico']+=1;continue
            candidates.append(dict(inicio_s=float(start),fin_s=float(start+2),fraccion_habla=round(fraction,4),movimiento=round(movement,3)))
        cap.release()
        denominator=counts['rostro_estatico']+len(candidates)
        if denominator and counts['rostro_estatico']/denominator>.5:
            counts['fuente_mayormente_estatica']=len(candidates);candidates=[]
        if len(candidates)>options['clips_por_video']:
            candidates=[candidates[i] for i in np.linspace(0,len(candidates)-1,options['clips_por_video']).astype(int)]
        folder=DEST/'clips_provisionales'/pid;folder.mkdir(exist_ok=True,parents=True)
        for candidate in candidates:
            clip_id=pid+'_'+vid+'_'+str(round(candidate['inicio_s']*100)).zfill(7)
            output=folder/(clip_id+'.mp4')
            if not output.is_file():
                temporary=output.with_name(output.stem+'.tmp.mp4')
                subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-v','error','-threads','1','-ss',str(candidate['inicio_s']),'-i',str(source),'-t','2',
                    '-vf',"scale='min(640,iw)':-2,fps=25",'-c:v','libx264','-threads','1','-preset','veryfast','-crf','23',
                    '-c:a','aac','-ac','1','-ar','16000','-b:a','64k','-movflags','+faststart','-y',str(temporary)],check=True,timeout=60)
                temporary.replace(output)
            clips.append(dict(clip_id=clip_id,persona_id_candidata=pid,video_id=vid,**candidate,archivo=output.relative_to(ROOT).as_posix(),
                procedencia='recopilacion_provisional',etiqueta_original='',etiqueta_autenticidad='pendiente',estado_validacion='pendiente_revision_humana',apto_entrenar=False))
    except Exception as exc:error=str(exc)
    finally:
        if cache.resolve().is_relative_to((DEST/'cache_audio').resolve()):cache.unlink(missing_ok=True)
    result=dict(persona_id_candidata=pid,video_id=vid,huella=fingerprint,controles=dict(counts),clips=clips,error=error,segundos=round(time.time()-started,2),
        limitaciones=['No verifica identidad ni autenticidad','Sin diarización','No mide sincronización labios-audio'])
    temp=state_path.with_suffix('.json.tmp');temp.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(state_path)
    return result
