"""Evalúa intervenciones añadidas de un lote local; usa exclusivamente val."""
import argparse
import importlib
import json
import numpy as np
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
    parser.add_argument('--informes',type=Path,help='Diagnóstico separado: solo filas val.')
    parser.add_argument('--caracteristicas',type=Path)
    parser.add_argument('--salida',type=Path,help='Requerido al evaluar un diagnóstico externo.')
    args=parser.parse_args();run=args.lote.resolve();torch.set_num_threads(2)
    cfg=cargar_config(run/'config.yaml')
    if not cfg.get('experimento',{}).get('provisional'):raise ValueError('La configuración no identifica este experimento provisional.')
    outputs=sorted((run/'entrenamiento').glob('*/'+args.checkpoint+'.pt'))
    if len(outputs)!=1:raise ValueError('Se necesita exactamente un entrenamiento en este lote para seleccionar sus pesos sin ambigüedad.')
    folder=outputs[0].parent
    tok=TokenizadorPropio.cargar(folder/'vocabulario.json')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    strategy=json.loads((folder/'estrategia.json').read_text(encoding='utf-8'))['estrategia']
    model=InformePropio(tok,cfg['modelo'],16,usar_referencias=strategy not in ('sin_referencias','desde_cero_sin_referencias')).to(device)
    weights=torch.load(outputs[0],map_location='cpu',weights_only=True)
    if not all(torch.isfinite(v).all() for v in weights.values()):raise ValueError('Hay pesos no finitos.')
    model.load_state_dict(weights);model.eval()
    module=importlib.import_module('04_entrenar')
    if bool(args.informes)!=bool(args.caracteristicas) or (args.informes and not args.salida):raise ValueError('El diagnóstico exige informes, características y salida explícitos.')
    reports=args.informes or ruta(cfg,'informes')
    inputs=args.caracteristicas or ruta(cfg,'caracteristicas')
    all_rows=leer_jsonl(reports)
    if args.informes and any(r['split']!='val' for r in all_rows):raise ValueError('El diagnóstico solo acepta validación.')
    rows=[r for r in all_rows if r['split']=='val']
    if not rows:raise ValueError('No hay muestras de validación.')
    data=module.Muestras(rows,inputs)
    if data.faltan:raise ValueError('Faltan entradas de validación.')
    loader=DataLoader(data,batch_size=4,shuffle=False,num_workers=0,collate_fn=PreparadorLote(tok,cfg['modelo']['max_tokens_informe']))
    matrix=torch.zeros(4,4,dtype=torch.int64);predictions=[]
    with torch.no_grad():
        for batch,x,unused,classes in loader:
            logits=model.av({k:v.to(device) for k,v in x.items()})[1]
            predicted=logits.argmax(-1).cpu()
            matrix+=torch.bincount(classes*4+predicted,minlength=16).reshape(4,4)
            probabilities=logits.softmax(-1).cpu().tolist()
            predictions.extend(dict(clip_id=r['clip_id'],persona_candidata=r.get('persona_reclamada',r.get('nombre')),clase_objetivo=int(t),clase_predicha=int(p),probabilidades=prob) for r,t,p,prob in zip(batch,classes,predicted,probabilities))
    tp=matrix.diag().float();denom=matrix.sum(0)+matrix.sum(1)
    result=dict(provisional=True,dataset='Peru_75_candidatos',split='val',test_utilizado=False,muestras=len(rows),
                exactitud_intervenciones=float(tp.sum()/len(rows)),macro_f1_intervenciones=float((2*tp/denom.clamp(min=1)).mean()),
                clases=LABELS,matriz_confusion=matrix.tolist(),f1_por_clase=(2*tp/denom.clamp(min=1)).tolist(),
                pesos=str(outputs[0]),seleccion_modelo=args.checkpoint,predicciones=predictions,
                alcance='Intervenciones neuronales documentadas sobre clips locales provisionales. No valida autenticidad de las bases, identidades, voces clonadas, descripción libre ni generalización a otros generadores.')
    # Remuestreo por candidato, manteniendo juntas las cuatro variantes y los clips relacionados.
    people=sorted({r['persona_candidata'] for r in predictions})
    matrices=[]
    for person in people:
        m=np.zeros((4,4),dtype=np.int64)
        for r in predictions:
            if r['persona_candidata']==person:m[r['clase_objetivo'],r['clase_predicha']]+=1
        matrices.append(m)
    rng=np.random.default_rng(42); metrics=[]
    for _ in range(2000):
        m=np.stack(matrices)[rng.integers(0,len(people),len(people))].sum(0)
        diagonal=np.diag(m);den=m.sum(0)+m.sum(1)
        metrics.append([diagonal.sum()/m.sum(),np.mean(2*diagonal/np.maximum(den,1))])
    interval=np.quantile(metrics,[.025,.975],axis=0)
    result['incertidumbre']=dict(metodo='Bootstrap por ID candidato, 2000 remuestreos; descriptivo en validación, no garantía sobre población ni test',candidatos=len(people),exactitud_ic95=interval[:,0].tolist(),macro_f1_ic95=interval[:,1].tolist())
    result['estrategia']=strategy
    result['diagnostico_externo']=bool(args.informes)
    filename='evaluacion_val_neuronal.json' if args.checkpoint=='mejor' else 'evaluacion_val_neuronal_ultimo.json'
    (args.salida or run/filename).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='predicciones'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
