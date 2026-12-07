"""Comprueba reproducción y formato; no valida identidad, autenticidad ni sincronía."""
import csv,json,subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2,numpy as np,imageio_ffmpeg
from filtrar import cargar_detector
from archivos import read

ROOT=Path(__file__).resolve().parent;DEST=ROOT/'data/preparacion_75';DETECTOR=None

def init():
    global DETECTOR
    cv2.setNumThreads(1);DETECTOR=cargar_detector()

def check(row):
    path=(ROOT/row['archivo']).resolve();result=dict(clip_id=row['clip_id'],persona_id_candidata=row['persona_id_candidata'],procedencia=row['procedencia'])
    try:
        if not path.is_relative_to(DEST.resolve()):raise ValueError('Ruta fuera de la preparación provisional')
        if not path.is_file():raise FileNotFoundError(str(path))
        stat=path.stat();result.update(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)
        cap=cv2.VideoCapture(str(path));fps=cap.get(cv2.CAP_PROP_FPS);frames=cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration=frames/fps if fps>0 else 0;readable=[];faces=[]
        for ratio in [.125,.375,.625,.875]:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(frames*ratio));ok,img=cap.read();readable.append(bool(ok and img is not None))
            if ok and row['procedencia']=='recopilacion_provisional':
                img=DETECTOR.reducir(img);h,w=img.shape[:2]
                faces.append(sum(bool(f[2]*f[3]>=.02*h*w) for f in DETECTOR.detectar(img)))
        cap.release()
        audio=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-v','error','-threads','1','-i',str(path),'-vn','-ac','1','-ar','16000','-f','f32le','pipe:1'],capture_output=True,timeout=30)
        signal=np.frombuffer(audio.stdout,dtype='<f4') if audio.returncode==0 else np.array([])
        valid=all(readable) and 1.8<=duration<=2.25 and 28800<=len(signal)<=36000 and np.isfinite(signal).all()
        result.update(lectura_ok=bool(valid),segundos_video=round(duration,4),fps=round(fps,4),muestras_audio=len(signal),imagenes_legibles=readable,
            rostros_por_imagen=faces,encuadre_revisar=bool(faces and faces!=[1]*4),rms_audio=round(float(np.sqrt(np.mean(signal**2))),5) if len(signal) else 0,error='')
    except Exception as exc:result.update(lectura_ok=False,error=str(exc))
    return result

if __name__=='__main__':
    rows=read(DEST/'manifiesto_provisional.csv');results=[];cache={}
    journal=DEST/'validacion_medios.jsonl'
    if journal.exists():
        for line in journal.read_text(encoding='utf-8').splitlines():
            try:
                record=json.loads(line);cache[record['clip_id']]=record
            except (ValueError,KeyError):continue
    reusable={}
    for row in rows:
        previous=cache.get(row['clip_id'],{});path=ROOT/row['archivo']
        if path.is_file():
            stat=path.stat()
            if not previous.get('error') and previous.get('bytes')==stat.st_size and previous.get('mtime_ns')==stat.st_mtime_ns:reusable[row['clip_id']]=previous
    pending=[row for row in rows if row['clip_id'] not in reusable]
    print('Comprobaciones reutilizadas:',len(reusable),'Pendientes:',len(pending),flush=True)
    with journal.open('w',encoding='utf-8') as out,ProcessPoolExecutor(max_workers=2,initializer=init) as pool:
        processed=iter(pool.map(check,pending,chunksize=8))
        for row in rows:
            result=reusable.get(row['clip_id']) or next(processed)
            results.append(result);out.write(json.dumps(result,ensure_ascii=False)+'\n')
            if len(results)%250==0:out.flush();print('Comprobados:',len(results),'/',len(rows),flush=True)
    summary=dict(clips_comprobados=len(results),lectura_correcta=sum(r['lectura_ok'] for r in results),
        archivos_con_fallo=[r['clip_id'] for r in results if not r['lectura_ok']],
        clips_con_encuadre_para_revisar=[r['clip_id'] for r in results if r.get('encuadre_revisar')],
        clips_nuevos_con_encuadre_para_revisar=[r['clip_id'] for r in results if r.get('encuadre_revisar') and r.get('procedencia')=='recopilacion_provisional'],
        limite='No confirma identidad, autenticidad, hablante ni sincronización; encuadre es una señal técnica para revisión.')
    (DEST/'validacion_medios_resumen.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
