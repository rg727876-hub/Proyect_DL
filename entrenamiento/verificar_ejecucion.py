"""Prueba técnica con datos sintéticos. No mide detección ni entrena un modelo final.

Comprueba carga con spawn (Windows), construcción del lote, pérdida y gradientes.
Uso: python verificar_ejecucion.py
"""
import importlib,json,pickle,time
from pathlib import Path
import torch
from torch.utils.data import DataLoader,Dataset
from modelo import InformePropio,TokenizadorPropio
from lotes import CLAVES,texto_objetivo

class MuestrasSinteticas(Dataset):
    def __len__(self):return 2
    def __getitem__(self,index):
        generator=torch.Generator().manual_seed(42+index)
        fila=dict(clip_id='sintetico_'+str(index),nombre='Persona de prueba',informe='Persona de prueba: muestra sintética para comprobar el código.',clase=index)
        x={
            'rostro_img':torch.randint(0,256,(16,3,96,96),dtype=torch.uint8,generator=generator),
            'boca':torch.randint(0,256,(16,3,96,96),dtype=torch.uint8,generator=generator),
            'audio_crudo':torch.randint(-2000,2000,(32000,),dtype=torch.int16,generator=generator),
            'ref_rostro_img':torch.randint(0,256,(3,96,96),dtype=torch.uint8,generator=generator),
            'ref_voz_crudo':torch.randint(-2000,2000,(48000,),dtype=torch.int16,generator=generator)}
        return fila,x

def main():
    started=time.time();torch.set_num_threads(2);torch.manual_seed(42)
    entrenamiento=importlib.import_module('04_entrenar')
    text=texto_objetivo(MuestrasSinteticas()[0][0]);tok=TokenizadorPropio.construir([text])
    collate=pickle.loads(pickle.dumps(entrenamiento.preparar_lote(tok,32)))
    loader=DataLoader(MuestrasSinteticas(),batch_size=2,num_workers=1,multiprocessing_context='spawn',collate_fn=collate)
    filas,x,targets,classes=next(iter(loader));assert len(filas)==2 and set(x)==set(CLAVES)
    assert all(t[-1]==tok.eos_token_id and len(t)<=32 for t in targets)
    config=dict(dim=64,capas_temporales=1,cabezas=4,dropout=0.,max_tokens_informe=32,decodificador=dict(capas=1,cabezas=4,dropout=0.))
    model=InformePropio(tok,config,16);loss,text_loss,aux_loss,logits=model(x,targets,classes)
    assert logits.shape==(2,4) and torch.isfinite(loss)
    loss.backward();grads=[p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    model.eval()
    with torch.no_grad():descriptions,probabilities=model.redactar(x,max_new_tokens=4)
    assert len(descriptions)==2 and probabilities.shape==(2,4) and torch.allclose(probabilities.sum(-1),torch.ones(2),atol=1e-5)
    result=dict(prueba='tecnica_sintetica',datos_reales_usados=False,modelo_entrenado=False,spawn_windows=True,lote=[2,16,3,96,96],salida_clases=list(logits.shape),
        perdida_finita=True,gradientes_finitos=True,generacion_tokens=True,segundos=round(time.time()-started,2),torch=torch.__version__,dispositivo='cpu',
        limite='Configuración pequeña de prueba; no valida métricas, etiquetas ni rendimiento del entrenamiento completo.')
    destination=Path(__file__).resolve().parents[1]/'recopilacion/data/preparacion_75';destination.mkdir(exist_ok=True,parents=True)
    (destination/'prueba_ejecucion_sintetica.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
