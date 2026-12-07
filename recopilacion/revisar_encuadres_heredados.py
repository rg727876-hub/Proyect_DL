"""Comprueba presencia de un rostro en cuatro instantes; no determina identidad."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
from archivos import read
from filtrar import cargar_detector

ROOT=Path(__file__).resolve().parent;PREP=ROOT/'data/preparacion_75';DETECTOR=None


def init():
    global DETECTOR
    cv2.setNumThreads(1);DETECTOR=cargar_detector()


def inspect(row):
    path=(ROOT/row['archivo']).resolve()
    if not path.is_relative_to(PREP.resolve()):raise ValueError('Ruta fuera de la preparación')
    stat=path.stat();result=dict(clip_id=row['clip_id'],bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)
    counts=[];error='';cap=cv2.VideoCapture(str(path))
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        for offset in [.25,.75,1.25,1.75]:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(offset*fps));ok,img=cap.read()
            if not ok:counts.append(-1);continue
            img=DETECTOR.reducir(img);h,w=img.shape[:2]
            counts.append(sum(bool(f[2]*f[3]>=.02*h*w) for f in DETECTOR.detectar(img)))
    except Exception as exc:error=str(exc)
    finally:cap.release()
    result.update(rostros_por_imagen=counts,encuadre_revisar=bool(error or counts!=[1]*4),encuadre_heredado_revisado=True,error_encuadre=error)
    return result


if __name__=='__main__':
    rows=[r for r in read(PREP/'manifiesto_provisional.csv') if r['procedencia']=='dataset_v3_heredado']
    results=[];path=PREP/'revision_encuadres_heredados.jsonl'
    with path.open('w',encoding='utf-8') as out,ProcessPoolExecutor(max_workers=2,initializer=init) as pool:
        for result in pool.map(inspect,rows,chunksize=8):
            results.append(result);out.write(json.dumps(result,ensure_ascii=False)+'\n')
            if len(results)%250==0:out.flush();print('Encuadres heredados:',len(results),'/',len(rows),flush=True)
    summary=dict(comprobados=len(results),con_alerta=sum(r['encuadre_revisar'] for r in results),
        clips_con_alerta=[r['clip_id'] for r in results if r['encuadre_revisar']],limite='Presencia de un rostro en cuatro imágenes, sin verificar identidad, hablante ni autenticidad.')
    (PREP/'resumen_encuadres_heredados.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Terminados:',len(results),'Con alertas:',summary['con_alerta'],flush=True)
