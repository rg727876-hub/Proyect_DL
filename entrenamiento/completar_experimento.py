"""Evalúa el lote ampliado al terminar y ejecuta la comparación sin referencias.

No utiliza test ni modifica aprobaciones. Guarda evidencias aunque el resultado no mejore.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aplicacion.exportar_modelo import exportar


def escribir(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def ejecutar(*args, log):
    with log.open('w', encoding='utf-8') as f:
        subprocess.run([sys.executable, '-u', *map(str, args)], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lote', type=Path, required=True)
    args = parser.parse_args(); lot = args.lote.resolve()
    statefile = ROOT/'reports/PROYECTO_FINAL_ACTUAL.json'
    state = dict(lote=str(lot), estado='esperando_generacion_y_entrenamiento', provisional=True, test_utilizado=False)
    escribir(statefile, state)
    deadline = time.monotonic() + 3*3600
    while time.monotonic() < deadline:
        try: generation = json.loads((lot/'estado.json').read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError): time.sleep(5); continue
        if generation['estado'].startswith('error'): raise RuntimeError('La generación o entrenamiento reportó un error: '+str(generation))
        if generation['estado'] == 'terminado': break
        time.sleep(5)
    else: raise TimeoutError('Se agotó la espera del lote.')
    ejecutar(ROOT/'recopilacion/auditar_lote_neuronal.py', '--lote', lot, log=lot/'auditoria_lote.log')
    data_lot=lot
    cfg=yaml.safe_load((lot/'config.yaml').read_text(encoding='utf-8'))
    if not cfg['modelo'].get('fusion_referencias_clasificador',False):
        # Conservar el control heredado: sus referencias solo llegaban al texto.
        for cp in ('mejor','ultimo'):
            ejecutar(ROOT/'entrenamiento/evaluar_lote_neuronal.py','--lote',lot,'--checkpoint',cp,log=lot/('control_heredado_'+cp+'.log'))
        lot=data_lot/'fusion_referencias_corregida';lot.mkdir()
        cfg['modelo']['fusion_referencias_clasificador']=True
        cfg['rutas']['salida_entrenamiento']=str(lot/'entrenamiento')
        cfg['experimento']['correccion']='La cabeza de clasificación recibe el resumen temporal y ambos tokens de referencia; el control anterior solo los usaba en el texto.'
        (lot/'config.yaml').write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False),encoding='utf-8')
        state.update(estado='entrenando_fusion_corregida',lote_entrenamiento=str(lot));escribir(statefile,state)
        ejecutar(ROOT/'entrenamiento/04_entrenar.py','--config',lot/'config.yaml','--estrategia','desde_cero','--epocas','50','--sin-parada-anticipada','--exigir-cuda',log=lot/'entrenamiento.log')
    state['estado'] = 'evaluando_modelo_con_referencias'; escribir(statefile, state)
    for cp in ('mejor', 'ultimo'):
        ejecutar(ROOT/'entrenamiento/evaluar_lote_neuronal.py', '--lote', lot, '--checkpoint', cp, log=lot/('evaluacion_'+cp+'.log'))
    cfg = yaml.safe_load((lot/'config.yaml').read_text(encoding='utf-8'))
    baseline = lot/'ablacion_sin_referencias'; baseline.mkdir()
    cfg['rutas']['salida_entrenamiento'] = str(baseline/'entrenamiento')
    cfg['experimento']['comparacion'] = 'Mismos clips, semilla, épocas y objetivo; sin foto ni voz de referencia.'
    (baseline/'config.yaml').write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding='utf-8')
    state['estado'] = 'entrenando_comparacion_sin_referencias'; escribir(statefile, state)
    ejecutar(ROOT/'entrenamiento/04_entrenar.py', '--config', baseline/'config.yaml', '--estrategia', 'desde_cero_sin_referencias',
             '--epocas', '50', '--sin-parada-anticipada', '--exigir-cuda', log=baseline/'entrenamiento.log')
    for cp in ('mejor', 'ultimo'):
        ejecutar(ROOT/'entrenamiento/evaluar_lote_neuronal.py', '--lote', baseline, '--checkpoint', cp, log=baseline/('evaluacion_'+cp+'.log'))
    tool_python=ROOT/'recopilacion/data/herramientas/venv_generacion/Scripts/python.exe'
    with (lot/'diagnostico_voz.log').open('w',encoding='utf-8') as out:
        subprocess.run([str(tool_python),'-u',str(ROOT/'recopilacion/probar_voz_no_vista.py'),'--lote',str(data_lot)],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,check=True)
    diagnostic=data_lot/'diagnostico_voz_no_vista'
    for name,folder in [('con_referencias',lot),('sin_referencias',baseline)]:
        ejecutar(ROOT/'entrenamiento/evaluar_lote_neuronal.py','--lote',folder,'--informes',diagnostic/'informes.jsonl',
            '--caracteristicas',diagnostic/'entradas','--salida',diagnostic/(name+'.json'),log=diagnostic/(name+'.log'))
    state['estado'] = 'preparando_resultados_y_aplicacion'; escribir(statefile, state)
    docs = ROOT/'docs/resultados/ampliacion_peruana'; docs.mkdir(parents=True, exist_ok=True)
    for name in ('con_referencias','sin_referencias'):
        e=json.loads((diagnostic/(name+'.json')).read_text(encoding='utf-8'))
        escribir(docs/('voz_no_vista_'+name+'.json'),{k:v for k,v in e.items() if k not in ('pesos','predicciones')})
    shutil.copy2(diagnostic/'procedimiento.json',docs/'procedimiento_voz_no_vista.json')
    shutil.copy2(data_lot/'auditoria_lote.json',docs/'auditoria_lote.json')
    selected=json.loads((data_lot/'trazabilidad_piloto_usada.json').read_text(encoding='utf-8'))
    for base in selected['bases']:
        base['archivo']=str(Path(base['archivo']).relative_to(ROOT)).replace('\\','/')
    escribir(docs/'seleccion_bases.json',selected)
    evaluations = {}
    for variant, folder in [('con_referencias', lot), ('sin_referencias', baseline)]:
        weights = next((folder/'entrenamiento').glob('*/mejor.pt')).parent
        shutil.copy2(weights/'historial.csv', docs/(variant+'_historial.csv'))
        shutil.copy2(weights/'curvas.png', docs/(variant+'_curvas.png'))
        for cp, filename in [('mejor', 'evaluacion_val_neuronal.json'), ('ultimo', 'evaluacion_val_neuronal_ultimo.json')]:
            evaluation = json.loads((folder/filename).read_text(encoding='utf-8'))
            clean = {k:v for k,v in evaluation.items() if k not in ('pesos', 'predicciones')}
            clean['finalizacion'] = json.loads((weights/'finalizacion.json').read_text(encoding='utf-8'))
            escribir(docs/(variant+'_'+cp+'.json'), clean)
            evaluations[variant+'_'+cp] = evaluation
    # Diferencia pareada por candidato: ambas redes se evalúan sobre exactamente las mismas entradas.
    def matrix(rows):
        m = np.zeros((4,4))
        for r in rows: m[r['clase_objetivo'],r['clase_predicha']] += 1
        return m
    def f1(m): return float(np.mean(2*np.diag(m)/np.maximum(m.sum(0)+m.sum(1), 1)))
    a, b = evaluations['con_referencias_mejor'], evaluations['sin_referencias_mejor']
    assert [r['clip_id'] for r in a['predicciones']] == [r['clip_id'] for r in b['predicciones']]
    people = sorted({r['persona_candidata'] for r in a['predicciones']})
    ma = np.stack([matrix([r for r in a['predicciones'] if r['persona_candidata']==p]) for p in people])
    mb = np.stack([matrix([r for r in b['predicciones'] if r['persona_candidata']==p]) for p in people])
    rng = np.random.default_rng(42); differences = []
    for _ in range(2000):
        idx = rng.integers(0, len(people), len(people)); differences.append(f1(ma[idx].sum(0))-f1(mb[idx].sum(0)))
    comparison = dict(diferencia_macro_f1_con_menos_sin=a['macro_f1_intervenciones']-b['macro_f1_intervenciones'],
        intervalo_bootstrap_pareado_95=np.quantile(differences, [.025,.975]).tolist(), candidatos=len(people),
        alcance='Comparación exploratoria en validación, una semilla; no evidencia concluyente de mejora ni evaluación final de test.')
    escribir(docs/'comparacion_referencias.json', comparison)
    trace = json.loads((data_lot/'trazabilidad.json').read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in (data_lot/'informes.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    counts = {s: sum(r['split']==s for r in rows) for s in ('train','val')}
    summary = dict(ejemplos=counts, grupos=len(trace['grupos']), candidatos=len({r['persona_base_candidata'] for r in trace['grupos']}),
                   grupos_excluidos=len(trace['fallos']), provisional=True, test_utilizado=False,
                   conteo_por_clase={str(c):sum(r['clase']==c for r in rows) for c in range(4)}, modelos=trace['modelos'])
    escribir(docs/'resumen_datos.json', summary)
    audit = json.loads((ROOT/'reports/auditoria_integral.json').read_text(encoding='utf-8'))
    escribir(docs/'auditoria_base.json', {k:v for k,v in audit.items() if not isinstance(v,list)})
    report = ['# Experimento ampliado con el dataset peruano', '',
        f"Se prepararon {counts['train']} ejemplos de entrenamiento y {counts['val']} de validación, procedentes de {summary['candidatos']} IDs candidatos. Se conservaron fuera los 11 IDs de test.", '',
        'Los dos modelos comparados completaron 50 épocas desde cero. En la versión corregida, la foto y la voz de referencia llegan también a la cabeza de clasificación; antes solo llegaban al decodificador de texto. El control heredado se conserva por separado y no se mezcla con esta comparación. La selección de cada mejor checkpoint usa la pérdida total de validación.', '',
        '| Modelo y checkpoint | Exactitud val | Macro-F1 val |', '|---|---:|---:|']
    for key, e in evaluations.items(): report.append(f"| {key.replace('_',' ')} | {e['exactitud_intervenciones']:.4f} | {e['macro_f1_intervenciones']:.4f} |")
    report += ['', f"Diferencia de macro-F1 entre los checkpoints seleccionados: {comparison['diferencia_macro_f1_con_menos_sin']:.4f}. Intervalo descriptivo por candidato: {comparison['intervalo_bootstrap_pareado_95']}.", '',
        'No se debe concluir que las referencias mejoran el sistema si los resultados no lo apoyan. El conjunto es pequeño, las cuatro variantes de una base están relacionadas y solo se usó una semilla.', '',
        'Las clases representan intervenciones añadidas: base, intercambio facial, doblaje genérico y ambas. La fuente original y las referencias continúan provisionales. Las voces son sintéticas genéricas, no imitaciones de los artistas.', '',
        'Las métricas antiguas de 32 entradas no son directamente comparables con esta validación ampliada. La descripción de la web es una plantilla basada en la predicción; no se presenta como un informe libre validado.', '',
        'Se añade un diagnóstico con la voz genérica carlfm, no usada para entrenar. Reutiliza las imágenes de validación y mantiene Piper como familia del generador; no es un test independiente ni se usa para seleccionar checkpoints. Los resultados de ambos modelos se guardan en voz_no_vista_*.json.', '',
        'Curvas, historias completas, matrices de confusión e intervalos se conservan en esta carpeta. El test permanece reservado para un protocolo final con referencias y etiquetas revisadas.']
    (docs/'README.md').write_text('\n'.join(report)+'\n', encoding='utf-8')
    target = ROOT/'aplicacion/modelos_exportados'/(data_lot.name+('_fusion_corregida' if lot!=data_lot else ''))
    exportar(lot, target, 'mejor', ejemplos=True)
    base_target=target.with_name(target.name+'_sin_referencias')
    exportar(baseline,base_target,'mejor',ejemplos=False)
    env={**os.environ,'MODELO_DIR':str(target),'MODELO_BASE_DIR':str(base_target)}
    with (lot/'pruebas_web_modelo_ampliado.log').open('w',encoding='utf-8') as logfile:
        subprocess.run([sys.executable,'-m','aplicacion.verificar_web'],cwd=ROOT,env=env,stdout=logfile,stderr=subprocess.STDOUT,check=True)
    escribir(ROOT/'reports/APP_MODELO_ACTUAL.json', dict(carpeta=str(target),comparacion=str(base_target), provisional=True))
    state.update(estado='terminado',lote_entrenamiento=str(lot), modelos_comparados=2, epocas_por_modelo=50, datos=summary,
                 resultados=str(docs), modelo_web=str(target), comparacion=comparison)
    escribir(statefile, state)
    print(json.dumps(state, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    try: main()
    except Exception as exc:
        target = ROOT/'reports/PROYECTO_FINAL_ACTUAL.json'
        previous = json.loads(target.read_text(encoding='utf-8')) if target.exists() else {}
        escribir(target, {**previous, 'estado':'error', 'error':str(exc)})
        raise
