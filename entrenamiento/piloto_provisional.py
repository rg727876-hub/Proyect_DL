"""Piloto aislado sobre candidatos: aprendizaje de transformaciones controladas.

No aprueba identidades ni autenticidad. No exporta una base validada ni modifica
los candidatos. Sus cuatro clases son operaciones del piloto, no un diagnóstico
de deepfake. El conjunto test permanece sin utilizar.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import random
import subprocess
import time
import traceback
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from comun import RAIZ, Rostros, ajustar_largo, cargar_config, ffmpeg_exe, imagenes_de_video, leer_csv, leer_wav
from lotes import CLAVES, PreparadorLote
from modelo import InformePropio, TokenizadorPropio

PROJECT=RAIZ.parent
COLLECTION=PROJECT/'recopilacion'
LIMITATION=('PROVISIONAL: identidades, hablantes y autenticidad de las fuentes no verificados. '
            'Clasifica transformaciones añadidas por este piloto, no deepfakes reales. '
            'Los textos son objetivos de plantilla. No se evaluó el conjunto test.')
LABELS=['sin_transformacion_anadida','pixelacion_visual','audio_desplazado_0_5s','pixelacion_y_desfase']
TEXTS=[
    'Piloto provisional. No se añadió una transformación a este segmento. La autenticidad de la fuente no está verificada.',
    'Piloto provisional. Se aplicó pixelación a los recortes visuales. No se cambió el audio. La autenticidad de la fuente no está verificada.',
    'Piloto provisional. Se desplazó el audio medio segundo con relleno de silencio. No se modificaron los recortes visuales. La autenticidad de la fuente no está verificada.',
    'Piloto provisional. Se aplicó pixelación a los recortes visuales y se desplazó el audio medio segundo con relleno de silencio. La autenticidad de la fuente no está verificada.',
]


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def variant(base,clase):
    result={k:base[k] for k in CLAVES}
    if clase in (1,3):
        for key in ('rostro_img','boca'):
            images=result[key].float()
            small=torch.nn.functional.avg_pool2d(images,8)
            result[key]=torch.nn.functional.interpolate(small,size=images.shape[-2:],mode='nearest').round().clamp(0,255).to(torch.uint8)
    if clase in (2,3):
        original=result['audio_crudo']
        shifted=torch.zeros_like(original);shifted[8000:]=original[:-8000]
        result['audio_crudo']=shifted
    return result


class PilotDataset(Dataset):
    def __init__(self,rows,bases):self.rows=rows;self.bases=bases
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index]
        return row,variant(self.bases[row['base_id']],row['clase'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aceptar-datos-provisionales',action='store_true')
    parser.add_argument('--epocas',type=int,default=3)
    args=parser.parse_args()
    if not args.aceptar_datos_provisionales:raise SystemExit('Este piloto requiere reconocer expresamente el carácter provisional de los datos.')
    if not 1<=args.epocas<=30:raise SystemExit('Usa entre 1 y 30 épocas.')
    if not torch.cuda.is_available():raise SystemExit('CUDA no disponible; no se inició un entrenamiento en CPU.')
    torch.set_num_threads(4);cv2.setNumThreads(1)
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    run=RAIZ/'salidas'/('piloto_PROVISIONAL_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
    run.mkdir(parents=True,exist_ok=False)
    state=dict(estado='preparando',provisional=True,alcance=LIMITATION,carpeta=str(run),
               gpu=torch.cuda.get_device_name(0),epocas_solicitadas=args.epocas,epocas_completadas=0,
               iniciado_utc=datetime.now(timezone.utc).isoformat())
    def save_state(**changes):
        state.update(changes)
        temp=run/'estado.tmp';temp.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(run/'estado.json')
        reports=PROJECT/'reports';reports.mkdir(exist_ok=True)
        (reports/'PILOTO_PROVISIONAL_ACTUAL.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
    def log(message):
        print(message,flush=True)
        with (run/'entrenamiento.log').open('a',encoding='utf-8') as out:out.write(message+'\n')
    save_state()
    try:
        log(LIMITATION);log('GPU: '+state['gpu']);log('Resultados: '+str(run))
        cfg=cargar_config();cm=cfg['modelo'];batch=cfg['entrenamiento']['lote']
        (run/'configuracion.json').write_text(json.dumps(dict(config=cfg,clases=LABELS,epocas=args.epocas,semilla=42,provisional=True,alcance=LIMITATION),ensure_ascii=False,indent=2),encoding='utf-8')
        prep=COLLECTION/'data/preparacion_75'
        manifest=leer_csv(prep/'manifiesto_provisional.csv')
        qc={}
        for line in (prep/'validacion_medios.jsonl').read_text(encoding='utf-8').splitlines():
            if line.strip():
                q=json.loads(line);qc[q['clip_id']]=q
        plan=leer_csv(prep/'particion_propuesta.csv')
        selected_people={r['persona_id']:r['split_propuesto'] for r in plan if r['split_propuesto'] in ('train','val')}
        references=leer_csv(COLLECTION/'data/videos_referencia.csv')
        ref_sources={r['video_id'] for r in references}
        groups=defaultdict(list)
        for row in manifest:
            pid=row['persona_id_candidata'];q=qc.get(row['clip_id'],{})
            if pid not in selected_people or row['split_propuesto']!=selected_people[pid] or not q.get('lectura_ok') or q.get('encuadre_revisar'):continue
            if row['video_id'] in ref_sources:continue
            path=(COLLECTION/row['archivo']).resolve()
            if not path.is_relative_to(prep.resolve()):raise ValueError('Ruta de candidato fuera de preparación.')
            stat=path.stat()
            if q.get('bytes')==stat.st_size and q.get('mtime_ns')==stat.st_mtime_ns:groups[pid].append(row)
        detector=Rostros(COLLECTION/'data/modelos')
        processor=importlib.import_module('03_preparar_entradas')
        bases={};rows=[];provenance=[];rejected=[]
        entries=run/'entradas';entries.mkdir()
        for index,(pid,split) in enumerate(sorted(selected_people.items()),1):
            folder=COLLECTION/'data/referencias'/pid;photo=None;photo_path=None
            for path in sorted(folder.glob('ref_*.jpg')):
                image=cv2.imread(str(path));face=detector.principal(image) if image is not None else None
                if face is not None:
                    photo=detector.recortes(image,face,tam_rostro=96,tam_boca=96)[0];photo_path=path;break
            if photo is None:raise ValueError(pid+': no se puede recortar una referencia candidata.')
            chosen=None
            for row in sorted(groups[pid],key=lambda r:r['clip_id'])[:20]:
                path=COLLECTION/row['archivo']
                frames=imagenes_de_video(path,16,2.)
                crops=processor.recortes_clip(frames,detector,16,96)
                if crops is None or not crops[2].all():
                    rejected.append(dict(clip_id=row['clip_id'],motivo='No se detectó rostro en las 16 imágenes del piloto'));continue
                faces,mouths,valid=crops
                result=subprocess.run([ffmpeg_exe(),'-v','error','-i',str(path),'-vn','-ac','1','-ar','16000','-f','s16le','pipe:1'],capture_output=True,check=True)
                audio=np.frombuffer(result.stdout,dtype='<i2')
                if len(audio)!=32000:raise ValueError('El clip no contiene dos segundos completos de audio.')
                voice_path=folder/'voz.wav'
                base=dict(rostro_img=processor.a_tensor_img(faces),boca=processor.a_tensor_img(mouths),
                          audio_crudo=torch.from_numpy(audio.copy()),ref_rostro_img=processor.a_tensor_img(photo),
                          ref_voz_crudo=processor.a_int16(ajustar_largo(leer_wav(voice_path),48000)))
                chosen=row;bases[row['clip_id']]=base
                torch.save(dict(**base,provisional=True),entries/(row['clip_id']+'.pt'))
                provenance.append(dict(base_id=row['clip_id'],persona_candidata=pid,split=split,video_id=row['video_id'],
                                       archivo=str(path),sha256_video=sha(path),sha256_foto=sha(photo_path),sha256_voz=sha(voice_path),
                                       etiqueta_autenticidad='no_verificada',identidad_verificada=False))
                for clase in range(4):
                    rows.append(dict(base_id=row['clip_id'],clip_id=row['clip_id']+'__piloto_'+str(clase),split=split,
                                     nombre=pid,informe=TEXTS[clase],clase=clase,provisional=True,transformacion=LABELS[clase]))
                break
            if chosen is None:raise ValueError(pid+': no se encontró un candidato técnicamente completo.')
            save_state(personas_preparadas=index,personas_a_preparar=len(selected_people))
            if index%5==0 or index==len(selected_people):log(f'Preparación: {index}/{len(selected_people)} personas; {len(rows)} ejemplos con variantes controladas.')
        video_splits=defaultdict(set)
        for row in provenance:video_splits[row['video_id']].add(row['split'])
        if any(len(s)>1 for s in video_splits.values()):raise ValueError('Fuente compartida entre train y val.')
        hash_splits=defaultdict(set)
        for row in provenance:hash_splits[row['sha256_video']].add(row['split'])
        if any(len(s)>1 for s in hash_splits.values()):raise ValueError('Video idéntico entre train y val.')
        (run/'trazabilidad.json').write_text(json.dumps(dict(provisional=True,alcance=LIMITATION,bases=provenance,descartes=rejected,ejemplos=rows,personas_test_no_utilizadas=[r['persona_id'] for r in plan if r['split_propuesto']=='test']),ensure_ascii=False,indent=2),encoding='utf-8')
        tok=TokenizadorPropio.construir([row['informe'] for row in rows if row['split']=='train'])
        tok.guardar(run/'vocabulario.json')
        model=InformePropio(tok,cm,16,usar_referencias=True).to('cuda')
        model.pesos_clase=torch.ones(4,device='cuda')
        optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['entrenamiento']['lr'],weight_decay=cfg['entrenamiento']['peso_decay'])
        collate=PreparadorLote(tok,cm['max_tokens_informe'])
        train=DataLoader(PilotDataset([r for r in rows if r['split']=='train'],bases),batch_size=batch,shuffle=True,num_workers=0,collate_fn=collate)
        val=DataLoader(PilotDataset([r for r in rows if r['split']=='val'],bases),batch_size=batch,shuffle=False,num_workers=0,collate_fn=collate)
        history=[];best=float('inf');steps=0
        save_state(estado='entrenando',train=len(train.dataset),val=len(val.dataset),lote=batch,parametros=sum(p.numel() for p in model.parameters()))
        log(f'ENTRENAMIENTO CUDA INICIADO: {len(train.dataset)} train, {len(val.dataset)} val; lote {batch}; {args.epocas} épocas.')
        for epoch in range(1,args.epocas+1):
            start=time.perf_counter();model.train();train_sum=0.;seen=0
            for i,(_,x,targets,classes) in enumerate(train,1):
                x={k:v.to('cuda') for k,v in x.items()};classes=classes.to('cuda')
                optimizer.zero_grad(set_to_none=True)
                loss,_,_,_=model(x,targets,classes,cm['peso_auxiliar'])
                if not torch.isfinite(loss):raise ValueError('Pérdida no finita: entrenamiento detenido.')
                loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                if not torch.isfinite(norm):raise ValueError('Gradientes no finitos: entrenamiento detenido.')
                optimizer.step();steps+=1;seen+=len(classes);train_sum+=loss.item()*len(classes)
                if i%10==0 or i==len(train):
                    save_state(epoca_actual=epoch,lote_actual=i,lotes_por_epoca=len(train),pasos_optimizador=steps)
                    log(f'Época {epoch}/{args.epocas} | lote {i}/{len(train)} | pérdida train {train_sum/seen:.4f}')
            model.eval();val_sum=0.;val_text=0.;n=0;confusion=torch.zeros((4,4),dtype=torch.int64)
            with torch.no_grad():
                for _,x,targets,classes in val:
                    x={k:v.to('cuda') for k,v in x.items()};gpu_classes=classes.to('cuda')
                    loss,text_loss,_,logits=model(x,targets,gpu_classes,cm['peso_auxiliar'])
                    if not torch.isfinite(loss):raise ValueError('Pérdida de validación no finita.')
                    predicted=logits.argmax(-1).cpu();confusion+=torch.bincount(classes*4+predicted,minlength=16).reshape(4,4)
                    n+=len(classes);val_sum+=loss.item()*len(classes);val_text+=text_loss.item()*len(classes)
            tp=confusion.diag().float();denom=confusion.sum(0)+confusion.sum(1)
            f1=float((2*tp/denom.clamp(min=1)).mean())
            entry=dict(epoca=epoch,perdida_train=train_sum/seen,perdida_val=val_sum/n,perdida_texto_val=val_text/n,
                       exactitud_transformaciones_val=float(tp.sum()/n),macro_f1_transformaciones_val=f1,
                       segundos=round(time.perf_counter()-start,2),pasos_optimizador=steps,
                       vram_pico_mib=round(torch.cuda.max_memory_allocated()/2**20,1))
            history.append(entry)
            if entry['perdida_val']<best:
                best=entry['perdida_val']
                torch.save(dict(state_dict=model.state_dict(),config_modelo=cm,epoca=epoch,provisional=True,clases=LABELS,alcance=LIMITATION),run/'mejor_PROVISIONAL.pt')
            torch.save(dict(state_dict=model.state_dict(),config_modelo=cm,epoca=epoch,provisional=True,clases=LABELS,alcance=LIMITATION),run/'ultimo_PROVISIONAL.pt')
            with (run/'historial.csv').open('w',newline='',encoding='utf-8') as out:
                writer=csv.DictWriter(out,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
            (run/'historial.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
            (run/'matriz_transformaciones_val.json').write_text(json.dumps(dict(clases=LABELS,matriz=confusion.tolist(),provisional=True),indent=2),encoding='utf-8')
            save_state(epocas_completadas=epoch,ultima_epoca=entry)
            log('ÉPOCA COMPLETADA: '+json.dumps(entry,ensure_ascii=False))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        es=[r['epoca'] for r in history]
        axes[0].plot(es,[r['perdida_train'] for r in history],label='Entrenamiento')
        axes[0].plot(es,[r['perdida_val'] for r in history],label='Validación');axes[0].legend();axes[0].set_title('Pérdida del piloto provisional')
        axes[1].plot(es,[r['macro_f1_transformaciones_val'] for r in history],marker='o');axes[1].set_ylim(0,1);axes[1].set_title('Macro-F1 de transformaciones controladas')
        for axis in axes:axis.set_xlabel('Época');axis.grid(alpha=.2)
        fig.suptitle('PROVISIONAL — no valida detección de deepfakes reales');fig.tight_layout();fig.savefig(run/'curvas_PROVISIONALES.png',dpi=160);plt.close(fig)
        save_state(estado='terminado',finalizado_utc=datetime.now(timezone.utc).isoformat())
        log('PILOTO TERMINADO. '+LIMITATION)
    except Exception as exc:
        save_state(estado='error',error=str(exc));log(traceback.format_exc());raise


if __name__=='__main__':main()
