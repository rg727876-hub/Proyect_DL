"""Prepara un diagnóstico con una tercera voz Piper no usada en entrenamiento.

Reutiliza únicamente las imágenes de validación. No abre test ni vuelve a ajustar el modelo.
Ejecutar con el entorno de generación después de completar el lote principal.
"""
import argparse
import json
import shutil
import sys
import wave
from pathlib import Path

import numpy as np
import torch
from piper_tts import PiperVoice

from generar_lote_neuronal import ff,audio,sha

ROOT=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--lote',type=Path,required=True);a=p.parse_args();lot=a.lote.resolve()
    torch.set_num_threads(2)
    trace=json.loads((lot/'trazabilidad.json').read_text(encoding='utf-8'))
    original=[json.loads(l) for l in (lot/'informes.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    model=ROOT/'data/herramientas/voces/es_ES-carlfm-x_low.onnx'
    voice=PiperVoice.load(str(model))
    out=lot/'diagnostico_voz_no_vista';out.mkdir();features=out/'entradas';features.mkdir()
    rows=[];failures=[];completed=[]
    for group in trace['grupos']:
        if group['split']!='val':continue
        base=group['base_id'];folder=out/base;folder.mkdir()
        try:
            speech=folder/'SINTETICO_voz_no_vista.wav'
            with wave.open(str(speech),'wb') as f:voice.synthesize_wav(group['transcripcion_asr_no_revisada'],f)
            with wave.open(str(speech),'rb') as f:duration=f.getnframes()/f.getframerate()
            if not .8<=duration<=5:raise ValueError('Duración incompatible.')
            encoded=folder/'SINTETICO_voz_no_vista.m4a'
            ff('-i',speech,'-af','apad','-t','2','-c:a','aac','-ar','16000','-ac','1',encoded)
            signal=audio(encoded)
            if len(signal)!=32000:raise ValueError('Audio incompleto.')
            variants=[r for r in original if r['clip_id'].rsplit('_neural_',1)[0]==base]
            if {r['clase'] for r in variants}!=set(range(4)):raise ValueError('Grupo incompleto.')
            for r in variants:
                x=torch.load(lot/'entradas'/(r['clip_id']+'.pt'),weights_only=True,map_location='cpu')
                if r['clase'] in (2,3):x['audio_crudo']=torch.from_numpy(signal.copy())
                torch.save(x,features/(r['clip_id']+'.pt'))
                rows.append({**r,'diagnostico_voz_no_vista':True})
            completed.append(base)
        except (ValueError,OSError) as exc:failures.append(dict(base_id=base,error=str(exc)))
    (out/'informes.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    (out/'procedimiento.json').write_text(json.dumps(dict(voz='es_ES-carlfm-x_low',sha256_modelo=sha(model),grupos=completed,fallos=failures,
        ejemplos=len(rows),provisional=True,test_utilizado=False,
        alcance='Diagnóstico de sensibilidad a otra voz dentro de Piper sobre imágenes ya usadas en validación. No es un generador independiente ni una prueba final de generalización.'),ensure_ascii=False,indent=2),encoding='utf-8')
    print('Diagnóstico preparado:',len(rows),'ejemplos en',out)


if __name__=='__main__':main()
