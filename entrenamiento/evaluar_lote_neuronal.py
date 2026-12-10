"""Evalúa intervenciones añadidas de un lote local; usa exclusivamente val."""
import argparse
import importlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from comun import cargar_config,leer_jsonl,ruta
from lotes import PreparadorLote
from modelo import InformePropio,TokenizadorPropio

LABELS=['base_sin_intervencion_anadida','intercambio_facial_neuronal','doblaje_neuronal','intercambio_y_doblaje_neuronales']


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lote',type=Path,required=True)
    parser.add_argument('--checkpoint',choices=['mejor','ultimo'],default='mejor')
    args=parser.parse_args();run=args.lote.resolve();torch.set_num_threads(2)
    cfg=cargar_config(run/'config.yaml')
    if not cfg.get('experimento',{}).get('provisional'):raise ValueError('La configuración no identifica este experimento provisional.')
    outputs=sorted((run/'entrenamiento').glob('*/'+args.checkpoint+'.pt'))
    if len(outputs)!=1:raise ValueError('Se necesita exactamente un entrenamiento en este lote para seleccionar sus pesos sin ambigüedad.')
    folder=outputs[0].parent
    tok=TokenizadorPropio.cargar(folder/'vocabulario.json')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=InformePropio(tok,cfg['modelo'],16,usar_referencias=True).to(device)
    weights=torch.load(outputs[0],map_location='cpu',weights_only=True)
    if not all(torch.isfinite(v).all() for v in weights.values()):raise ValueError('Hay pesos no finitos.')
    model.load_state_dict(weights);model.eval()
    module=importlib.import_module('04_entrenar')
    rows=[r for r in leer_jsonl(ruta(cfg,'informes')) if r['split']=='val']
    if not rows:raise ValueError('No hay muestras de validación.')
    data=module.Muestras(rows,ruta(cfg,'caracteristicas'))
    if data.faltan:raise ValueError('Faltan entradas de validación.')
    loader=DataLoader(data,batch_size=4,shuffle=False,num_workers=0,collate_fn=PreparadorLote(tok,cfg['modelo']['max_tokens_informe']))
    matrix=torch.zeros(4,4,dtype=torch.int64);predictions=[]
    with torch.no_grad():
        for batch,x,unused,classes in loader:
            logits=model.av({k:v.to(device) for k,v in x.items()})[1]
            predicted=logits.argmax(-1).cpu()
            matrix+=torch.bincount(classes*4+predicted,minlength=16).reshape(4,4)
            predictions.extend(dict(clip_id=r['clip_id'],clase_objetivo=int(t),clase_predicha=int(p)) for r,t,p in zip(batch,classes,predicted))
    tp=matrix.diag().float();denom=matrix.sum(0)+matrix.sum(1)
    result=dict(provisional=True,dataset='Peru_75_candidatos',split='val',test_utilizado=False,muestras=len(rows),
                exactitud_intervenciones=float(tp.sum()/len(rows)),macro_f1_intervenciones=float((2*tp/denom.clamp(min=1)).mean()),
                clases=LABELS,matriz_confusion=matrix.tolist(),f1_por_clase=(2*tp/denom.clamp(min=1)).tolist(),
                pesos=str(outputs[0]),seleccion_modelo=args.checkpoint,predicciones=predictions,
                alcance='Intervenciones neuronales documentadas sobre clips locales provisionales. No valida autenticidad de las bases, identidades, voces clonadas, descripción libre ni generalización a otros generadores.')
    filename='evaluacion_val_neuronal.json' if args.checkpoint=='mejor' else 'evaluacion_val_neuronal_ultimo.json'
    (run/filename).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='predicciones'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
