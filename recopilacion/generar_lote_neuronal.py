"""Variantes neuronales del dataset peruano, con trazabilidad y sin aprobar la base.

Se ejecuta con el Python aislado de herramientas/venv_generacion. Los originales
no se modifican. No se usa FakeAVCeleb. Se conserva test sin utilizar.
"""
import argparse
import atexit
import csv
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
import wave
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT/'entrenamiento'))
from comun import Rostros,ajustar_largo,cargar_config,ffmpeg_exe,imagenes_de_video,leer_wav

TEXTS=[
    'Base provisional. No se añadió una manipulación en este experimento. La autenticidad de la fuente no está verificada.',
    'Base provisional. Se añadió un intercambio facial neuronal. Se conservó el contenido del audio de la base. La autenticidad de la fuente no está verificada.',
    'Base provisional. Se sustituyó el audio por un doblaje neuronal. No se añadió intercambio facial. La voz sintética no es una clonación de la persona.',
    'Base provisional. Se añadieron un intercambio facial neuronal y un doblaje neuronal. La voz sintética no es una clonación de la persona.',
]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
    return h.hexdigest()


def ff(*args):
    subprocess.run([ffmpeg_exe(),'-y','-v','error',*map(str,args)],check=True,capture_output=True)


def audio(path):
    p=subprocess.run([ffmpeg_exe(),'-v','error','-i',str(path),'-vn','-ac','1','-ar','16000','-f','s16le','pipe:1'],check=True,capture_output=True)
    return np.frombuffer(p.stdout,dtype='<i2').copy()[:32000]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trazabilidad-piloto',type=Path,required=True)
    parser.add_argument('--max-train',type=int,default=32)
    parser.add_argument('--max-val',type=int,default=8)
    parser.add_argument('--entrenar',action='store_true')
    parser.add_argument('--epocas',type=int,default=5)
    parser.add_argument('--voces',nargs='+',default=['es_ES-davefx-medium'],help='Modelos Piper instalados; asignación determinista sin inferir atributos personales.')
    parser.add_argument('--sin-parada-anticipada',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2);cv2.setNumThreads(1)
    from faster_whisper import WhisperModel
    from piper_tts import PiperVoice
    trace=json.loads(args.trazabilidad_piloto.read_text(encoding='utf-8'))
    run=ROOT/'data/deepfakes_neuronales'/('lote_PERU_PROVISIONAL_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
    run.mkdir(parents=True,exist_ok=False)
    clips=run/'clips';clips.mkdir();features=run/'entradas';features.mkdir()
    state=dict(estado='cargando_modelos',pid=os.getpid(),provisional=True,dataset='Peru_75_candidatos',carpeta=str(run),grupos_completados=0,fallos=[],test_utilizado=False)
    def save(**changes):
        state.update(changes)
        (run/'estado.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
        (PROJECT/'reports/LOTE_NEURONAL_ACTUAL.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
    def log(text):
        print(text,flush=True)
        with (run/'proceso.log').open('a',encoding='utf-8') as f:f.write(text+'\n')
    save();log('DATASET PERUANO: bases provisionales; intercambio neuronal y doblaje sintético, sin clonar voces.')
    shutil.copy2(args.trazabilidad_piloto,run/'trazabilidad_piloto_usada.json')
    voice_models=[ROOT/'data/herramientas/voces'/(name+'.onnx') for name in args.voces]
    voices=[PiperVoice.load(str(path)) for path in voice_models]
    asr=WhisperModel('tiny',device='cpu',compute_type='int8',download_root=str(ROOT/'data/herramientas/modelos_asr'))
    detector=Rostros(ROOT/'data/modelos')
    processor=importlib.import_module('03_preparar_entradas')
    queue=run/'cola_generador'
    worker_log=(run/'generador_compartido.log').open('w',encoding='utf-8')
    worker=subprocess.Popen([sys.executable,'-u',str(ROOT/'ejecutar_facefusion.py'),'--servidor',str(queue)],stdout=worker_log,stderr=subprocess.STDOUT)
    def stop_worker():
        if worker.poll() is None:
            queue.mkdir(exist_ok=True);(queue/'DETENER').write_text('Fin del lote.',encoding='utf-8')
            try:worker.wait(timeout=30)
            except subprocess.TimeoutExpired:worker.terminate();worker.wait(timeout=10)
        worker_log.close()
    atexit.register(stop_worker)
    started=time.monotonic()
    while not (queue/'listo.json').exists():
        if worker.poll() is not None or time.monotonic()-started>90:raise RuntimeError('No se pudo iniciar el generador compartido; consultar su registro.')
        time.sleep(.2)
    selected=[];jobs=[]
    for split,limit in [('train',args.max_train),('val',args.max_val)]:
        people=sorted([r for r in trace['bases'] if r['split']==split],key=lambda r:(r['persona_candidata'],r['base_id']))
        ids=sorted({r['persona_candidata'] for r in people})[:limit]
        if len(ids)<2:raise ValueError('Se necesitan al menos dos personas candidatas por partición.')
        first={pid:next(r for r in people if r['persona_candidata']==pid) for pid in ids}
        for target in people:
            pid=target['persona_candidata']
            if pid in ids:jobs.append((target,first[ids[(ids.index(pid)-1)%len(ids)]]))
    rows=[];records=[];save(estado='generando',grupos_previstos=len(jobs),candidatos_previstos=len({t['persona_candidata'] for t,d in jobs}))
    for index,(target,donor) in enumerate(jobs,1):
        pid=target['persona_candidata'];d=donor['persona_candidata'];split=target['split']
        group=target['base_id']
        # Un identificador de clip, no el nombre de la persona, permite varias bases por candidato.
        if not group or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-. ' for c in group):raise ValueError('ID de base no válido.')
        folder=run/group;folder.mkdir()
        voice_index=(index-1)%len(voices)
        try:
            source=Path(target['archivo'])
            if sha(source)!=target['sha256_video']:raise ValueError('El video original cambió desde el piloto.')
            if sha(ROOT/'data/referencias'/pid/'ref_1.jpg')!=target['sha256_foto'] or sha(ROOT/'data/referencias'/pid/'voz.wav')!=target['sha256_voz']:raise ValueError('La referencia cambió después de seleccionar las bases.')
            photo=ROOT/'data/referencias'/d/'ref_1.jpg'
            base=folder/'base_normalizada.mp4';neural=folder/'SINTETICO_intercambio.mp4'
            ff('-i',source,'-t','2','-vf','scale=640:-2','-r','25','-c:v','libx264','-crf','23','-pix_fmt','yuv420p','-c:a','aac','-ar','16000','-ac','1',base)
            # Pasar muestras decodificadas por FFmpeg evita depender de cambios
            # en la API de PyAV (metadata_errors ya no existe en algunas versiones).
            segments,_=asr.transcribe(audio(base).astype(np.float32)/32768,language='es',beam_size=1,vad_filter=False,condition_on_previous_text=False)
            transcription=' '.join(s.text.strip() for s in segments).strip()
            if len(transcription)<4:raise ValueError('ASR sin transcripción útil; no se inventó una frase de entrenamiento.')
            speech=folder/'SINTETICO_doblaje.wav'
            with wave.open(str(speech),'wb') as out:voices[voice_index].synthesize_wav(transcription,out)
            with wave.open(str(speech),'rb') as inp:duration=inp.getnframes()/inp.getframerate()
            if not .8<=duration<=5.:raise ValueError('Duración del doblaje demasiado alejada de la ventana; revisar.')
            log(f'Generando {index}/{len(jobs)}: {pid}, partición {split}, referencia candidata {d}.')
            command=[sys.executable,str(ROOT/'ejecutar_facefusion.py'),'headless-run','-s',str(photo),'-t',str(base),'-o',str(neural),
                     '--processors','face_swapper','--face-swapper-model','inswapper_128','--face-detector-model','yunet',
                     '--face-landmarker-model','2dfan4','--face-selector-mode','one','--face-mask-types','box',
                     '--execution-providers','cuda','--execution-thread-count','2','--video-memory-strategy','tolerant',
                     '--output-video-fps','25','--output-video-quality','80','--log-level','info']
            with (folder/'facefusion.log').open('w',encoding='utf-8') as out:
                result=subprocess.run(command,stdout=out,stderr=subprocess.STDOUT,timeout=300)
            if result.returncode!=0:raise ValueError('El generador no aprobó o no completó este clip. Se conservó su registro; no se eludió ningún control.')
            ref_path=ROOT/'data/referencias'/pid/'ref_1.jpg';image=cv2.imread(str(ref_path));face=detector.principal(image)
            if face is None:raise ValueError('Referencia candidata sin recorte utilizable.')
            ref_photo=processor.a_tensor_img(detector.recortes(image,face,tam_rostro=96,tam_boca=96)[0])
            ref_voice_path=ROOT/'data/referencias'/pid/'voz.wav'
            ref_voice=processor.a_int16(ajustar_largo(leer_wav(ref_voice_path),48000))
            prepared=[];made=[]
            for clase in range(4):
                cid=f'{group}_neural_{clase}';path=clips/(cid+'.mp4');src=neural if clase in (1,3) else base
                inputs=['-i',src]
                if clase in (2,3):inputs+=['-i',speech,'-map','0:v:0','-map','1:a:0','-af','apad']
                else:inputs+=['-map','0:v:0','-map','0:a:0']
                ff(*inputs,'-t','2','-r','25','-c:v','libx264','-crf','23','-pix_fmt','yuv420p','-c:a','aac','-ar','16000','-ac','1',path)
                frames=imagenes_de_video(path,16,2.);crop=processor.recortes_clip(frames,detector,16,96)
                if crop is None or int(crop[2].sum())<12:raise ValueError('Recortes insuficientes tras la generación; no se entrenó con este grupo.')
                signal=audio(path)
                if len(signal)!=32000:raise ValueError('Audio de salida incompleto.')
                x=dict(rostro_img=processor.a_tensor_img(crop[0]),boca=processor.a_tensor_img(crop[1]),audio_crudo=torch.from_numpy(signal),ref_rostro_img=ref_photo,ref_voz_crudo=ref_voice)
                torch.save(x,features/(cid+'.pt'))
                prepared.append(x);made.append(dict(clip_id=cid,redaccion=0,split=split,ruta=str(path),nombre=pid,persona_reclamada=pid,
                    informe=TEXTS[clase],clase=clase,meta=dict(provisional=True,autenticidad_base_verificada=False,voz_clonada=False,
                    intercambio_neuronal_anadido=clase in (1,3),doblaje_neuronal_anadido=clase in (2,3)),fuente='LOCAL_NEURONAL'))
            differences=[float((prepared[0]['rostro_img'].float()-prepared[1]['rostro_img'].float()).abs().mean()),
                         float((prepared[0]['audio_crudo'].float()-prepared[2]['audio_crudo'].float()).abs().mean())]
            if differences[0]<2. or differences[1]<100.:raise ValueError('No se comprobó un cambio visual y vocal suficiente; revisar grupo.')
            rows.extend(made)
            records.append(dict(base_id=group,persona_base_candidata=pid,persona_foto_candidata=d,split=split,source_sha256=sha(source),voz_generadora=args.voces[voice_index],
                foto_generador_sha256=sha(photo),foto_referencia_sha256=sha(ref_path),voz_referencia_sha256=sha(ref_voice_path),
                video_source_id=target['video_id'],transcripcion_asr_no_revisada=transcription,duracion_voz_sintetica=duration,
                diferencias_tecnicas=differences,archivos_sha256={r['clip_id']:sha(r['ruta']) for r in made},
                identidad_verificada=False,voz_clonada=False))
            log(f'Completado {pid}: cuatro versiones neuronales documentadas; total {len(rows)} ejemplos.')
        except (ValueError,subprocess.SubprocessError,OSError) as exc:
            state['fallos'].append(dict(persona_id=pid,error=str(exc)));log(pid+': excluido de este lote: '+str(exc))
        save(grupos_procesados=index,grupos_completados=len(records),candidatos_completados=len({r['persona_base_candidata'] for r in records}),ejemplos=len(rows))
        (run/'informes.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
        (run/'trazabilidad.json').write_text(json.dumps(dict(provisional=True,dataset='Peru_75_candidatos',modelos=dict(facefusion_commit='decc6c9d8f8e014878624452c6e8fe208726b4ec',visual='inswapper_128',voces=args.voces,asr='Whisper tiny'),grupos=records,fallos=state['fallos'],test_utilizado=False,voces_modelos_sha256={p.name:sha(p) for p in voice_models}),ensure_ascii=False,indent=2),encoding='utf-8')
    if not rows or not any(r['split']=='val' for r in rows):raise ValueError('No hay datos suficientes para entrenar y validar.')
    group_splits={}
    for record in records:
        for key in [record['persona_base_candidata'],record['persona_foto_candidata']]:
            previous=group_splits.setdefault(key,record['split'])
            if previous!=record['split']:raise ValueError('Cruce de IDs candidatos entre train y val.')
    cfg=cargar_config();cfg['rutas']['informes']=str(run/'informes.jsonl');cfg['rutas']['caracteristicas']=str(features)
    cfg['rutas']['salida_entrenamiento']=str(run/'entrenamiento')
    cfg['entrenamiento'].update(epocas=args.epocas,trabajadores=0,paciencia=3,seleccion='perdida_total')
    cfg['experimento']=dict(dataset='Peru_75_candidatos',provisional=True,modelos_generadores=['inswapper_128',*args.voces],
        alcance='Intervenciones neuronales sobre bases provisionales. No prueba autenticidad de las fuentes ni generalización a otros generadores. Doblaje genérico, no clonación de las voces locales.')
    (run/'config.yaml').write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False),encoding='utf-8')
    save(estado='lote_generado',conteos=dict(Counter(str(r['split'])+'/clase_'+str(r['clase']) for r in rows)))
    stop_worker()
    if args.entrenar:
        save(estado='entrenando');log('INICIANDO ENTRENAMIENTO CON TU DATASET PERUANO Y VARIANTES NEURONALES.')
        command=[str(PROJECT/'.venv/Scripts/python.exe'),'-u',str(PROJECT/'entrenamiento/04_entrenar.py'),'--estrategia','desde_cero','--exigir-cuda','--config',str(run/'config.yaml'),'--epocas',str(args.epocas)]
        if args.sin_parada_anticipada:command.append('--sin-parada-anticipada')
        with (run/'entrenamiento.log').open('w',encoding='utf-8') as logfile:
            process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
            for line in process.stdout:print(line,end='',flush=True);logfile.write(line);logfile.flush()
            code=process.wait()
        if code:save(estado='error_entrenamiento',codigo=code);raise RuntimeError('Falló el entrenamiento; consultar registro.')
        save(estado='terminado');log('LOTE NEURONAL LOCAL Y ENTRENAMIENTO TERMINADOS; resultados provisionales.')


if __name__=='__main__':
    try:main()
    except Exception as exc:
        current=PROJECT/'reports/LOTE_NEURONAL_ACTUAL.json'
        if current.exists() and json.loads(current.read_text(encoding='utf-8')).get('pid')==os.getpid():
            state=json.loads(current.read_text(encoding='utf-8'));state.update(estado='error',error=str(exc))
            text=json.dumps(state,ensure_ascii=False,indent=2)
            current.write_text(text,encoding='utf-8');(Path(state['carpeta'])/'estado.json').write_text(text,encoding='utf-8')
        raise
