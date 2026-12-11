"""Comprueba integridad y correspondencia de las variantes de un lote ya terminado."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

SHAPES={'rostro_img':(16,3,96,96),'boca':(16,3,96,96),'audio_crudo':(32000,),
        'ref_rostro_img':(3,96,96),'ref_voz_crudo':(48000,)}


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def auditar(lote):
    trace=json.loads((lote/'trazabilidad.json').read_text(encoding='utf-8'))
    original=json.loads((lote/'trazabilidad_piloto_usada.json').read_text(encoding='utf-8'))
    expected={r['base_id']:r for r in original['bases']}
    rows=[json.loads(l) for l in (lote/'informes.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    if len(rows)!=4*len(trace['grupos']): raise ValueError('El número de variantes no coincide con los grupos completos.')
    if len({r['clip_id'] for r in rows})!=len(rows): raise ValueError('IDs de variantes repetidos.')
    split_by_pid={r['persona_candidata']:r['split'] for r in original['bases']}
    for g in trace['grupos']:
        base=g['base_id']; source=expected[base]; pid=g['persona_base_candidata']; split=g['split']
        if split not in ('train','val') or split_by_pid[pid]!=split or split_by_pid[g['persona_foto_candidata']]!=split:
            raise ValueError('Cruce de candidatos o uso de test en un grupo.')
        if source['sha256_video']!=g['source_sha256'] or source['sha256_foto']!=g['foto_referencia_sha256'] or source['sha256_voz']!=g['voz_referencia_sha256']:
            raise ValueError('La fuente o referencia no coincide con la selección registrada.')
        variants=[r for r in rows if r['clip_id'].rsplit('_neural_',1)[0]==base]
        if {r['clase'] for r in variants}!=set(range(4)):raise ValueError('Grupo incompleto.')
        for r in variants:
            if r['split']!=split or r['persona_reclamada']!=pid: raise ValueError('Metadatos de variante incompatibles.')
            if r['meta']['intercambio_neuronal_anadido']!=(r['clase'] in (1,3)) or r['meta']['doblaje_neuronal_anadido']!=(r['clase'] in (2,3)):
                raise ValueError('Etiqueta incompatible con la operación registrada.')
            video=lote/'clips'/(r['clip_id']+'.mp4')
            if sha(video)!=g['archivos_sha256'][r['clip_id']]:raise ValueError('Video generado alterado.')
            x=torch.load(lote/'entradas'/(r['clip_id']+'.pt'),map_location='cpu',weights_only=True)
            for key, shape in SHAPES.items():
                dtype=torch.int16 if key in ('audio_crudo','ref_voz_crudo') else torch.uint8
                if tuple(x[key].shape)!=shape or x[key].dtype!=dtype:raise ValueError('Tensor incompatible: '+r['clip_id']+'/'+key)
    return dict(integridad_correcta=True,ejemplos=len(rows),grupos=len(trace['grupos']),provisional=True,test_utilizado=False,
                alcance='Integridad y correspondencia con las operaciones documentadas; no verificación de identidad ni juicio visual sobre realismo.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--lote',type=Path,required=True);a=p.parse_args()
    result=auditar(a.lote.resolve());(a.lote/'auditoria_lote.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
