"""Empaqueta un checkpoint y su configuración para la web, sin incluir el dataset."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'entrenamiento'))
from comun import cargar_config, leer_jsonl, ruta


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def exportar(lote, destino, checkpoint='mejor', ejemplos=False):
    cfg = cargar_config(lote/'config.yaml')
    if not cfg.get('experimento', {}).get('provisional'): raise ValueError('Se requiere un experimento documentado como provisional.')
    weights = list((lote/'entrenamiento').glob('*/'+checkpoint+'.pt'))
    if len(weights) != 1: raise ValueError('Se necesita exactamente un checkpoint en el lote.')
    if destino.exists(): raise ValueError('El destino ya existe. Utiliza otra carpeta para conservar la versión anterior.')
    filename = 'evaluacion_val_neuronal.json' if checkpoint == 'mejor' else 'evaluacion_val_neuronal_ultimo.json'
    evaluation = json.loads((lote/filename).read_text(encoding='utf-8'))
    if Path(evaluation['pesos']).resolve() != weights[0].resolve(): raise ValueError('La evaluación no corresponde al checkpoint elegido.')
    metadata = json.loads((weights[0].parent/'finalizacion.json').read_text(encoding='utf-8'))
    training = json.loads((weights[0].parent/'estrategia.json').read_text(encoding='utf-8'))
    strategy = training['estrategia']
    epoch = metadata['mejor_epoca'] if checkpoint == 'mejor' else metadata['epocas_completadas']
    destino.mkdir(parents=True)
    shutil.copy2(weights[0], destino/'modelo.pt')
    shutil.copy2(weights[0].parent/'vocabulario.json', destino/'vocabulario.json')
    references=strategy not in ('sin_referencias','desde_cero_sin_referencias')
    config = dict(nombre=f"Piloto peruano {'con' if references else 'sin'} referencias · época {epoch} · {checkpoint}", modelo=cfg['modelo'], imagenes=16,
        usar_referencias=strategy not in ('sin_referencias','desde_cero_sin_referencias'), provisional=True, checkpoint=checkpoint, epoca=epoch,
        metricas={k: evaluation[k] for k in ('muestras', 'exactitud_intervenciones', 'macro_f1_intervenciones', 'matriz_confusion')},
        alcance=evaluation['alcance'], pesos_sha256=sha(weights[0]), codigo_entrenamiento_sha256=training.get('codigo_sha256', {}),
        entorno_entrenamiento=training.get('entorno', {}), estrategia=strategy)
    (destino/'config_modelo.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    model_dir = destino/'modelos'; model_dir.mkdir()
    source = ROOT/'recopilacion/data/modelos/face_detection_yunet_2023mar.onnx'
    if not source.exists(): source = ROOT/'entrenamiento/datos/modelos'/source.name
    shutil.copy2(source, model_dir/source.name)
    shutil.copy2(ROOT/'despliegue/licencias/YuNet-MIT.txt',destino/'LICENCIA_YUNET.txt')
    if ejemplos:
        rows = [r for r in leer_jsonl(ruta(cfg, 'informes')) if r['split'] == 'val']
        group = rows[0]['clip_id'].rsplit('_neural_', 1)[0]
        chosen = [r for r in rows if r['clip_id'].rsplit('_neural_', 1)[0] == group]
        if {r['clase'] for r in chosen} != set(range(4)): raise ValueError('Grupo de ejemplos incompleto.')
        demo = destino/'ejemplos'; demo.mkdir()
        for r in chosen: shutil.copy2(ruta(cfg, 'caracteristicas')/(r['clip_id']+'.pt'), demo/(str(r['clase'])+'.pt'))
    manifest = {str(p.relative_to(destino)).replace('\\', '/'): sha(p) for p in destino.rglob('*') if p.is_file()}
    (destino/'sha256.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(config, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lote', required=True, type=Path)
    parser.add_argument('--destino', type=Path, default=Path(__file__).parent/'pesos')
    parser.add_argument('--checkpoint', choices=('mejor', 'ultimo'), default='mejor')
    parser.add_argument('--con-ejemplos', action='store_true')
    args = parser.parse_args()
    exportar(args.lote.resolve(), args.destino.resolve(), args.checkpoint, args.con_ejemplos)
