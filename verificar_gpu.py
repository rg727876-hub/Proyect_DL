"""Comprueba el modelo en CUDA sin actualizar ni guardar pesos entrenados."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'entrenamiento'))


def main():
    import torch
    from comun import cargar_config
    from modelo import InformePropio, TokenizadorPropio
    from lotes import PreparadorLote
    if not torch.cuda.is_available():
        raise SystemExit('CUDA no está disponible en este entorno.')
    torch.manual_seed(42)
    cfg=cargar_config(ROOT/'entrenamiento/config.yaml')
    batch=cfg['entrenamiento']['lote']
    example=dict(clip_id='sintetico',nombre='Persona de prueba',informe='Muestra sintética para comprobar el código.',clase=0)
    tok=TokenizadorPropio.construir([example['informe']])
    samples=[]
    for n in range(batch):
        x=dict(rostro_img=torch.randint(0,256,(16,3,96,96),dtype=torch.uint8),
               boca=torch.randint(0,256,(16,3,96,96),dtype=torch.uint8),
               audio_crudo=torch.randint(-2000,2000,(32000,),dtype=torch.int16),
               ref_rostro_img=torch.randint(0,256,(3,96,96),dtype=torch.uint8),
               ref_voz_crudo=torch.randint(-2000,2000,(48000,),dtype=torch.int16))
        samples.append((dict(example,clip_id='sintetico_'+str(n)),x))
    _,x,targets,classes=PreparadorLote(tok,32)(samples)
    x={k:v.to('cuda') for k,v in x.items()}
    red=InformePropio(tok,cfg['modelo'],cfg['ventana']['imagenes']).to('cuda')
    torch.cuda.reset_peak_memory_stats()
    loss,_,_,logits=red(x,targets,classes.to('cuda'),cfg['modelo']['peso_auxiliar'])
    assert torch.isfinite(loss) and logits.shape==(batch,4)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in red.parameters() if p.grad is not None)
    torch.cuda.synchronize()
    result=dict(correcto=True,gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
        lote=batch,dimension=cfg['modelo']['dim'],memoria_pico_mib=round(torch.cuda.max_memory_allocated()/2**20,1),
        perdida_finita=True,gradientes_finitos=True,pesos_actualizados=False,modelo_entrenado=False,
        limite='Prueba sintética con texto corto; no mide detección ni asegura el consumo de informes completos.')
    (ROOT/'reports').mkdir(exist_ok=True)
    (ROOT/'reports/verificacion_gpu.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
