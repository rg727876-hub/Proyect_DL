"""Ejecuta auditoría, selección, generación, dos entrenamientos y pruebas finales."""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import psutil

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--iniciar',action='store_true',help='Iniciar una ejecución nueva completa. Sin esta opción solo muestra el procedimiento.')
    args=parser.parse_args()
    if not args.iniciar:
        print('Flujo: auditoría técnica -> hasta dos clips por candidato -> variantes neuronales -> 50 épocas con referencias -> 50 sin referencias -> evaluación y web.')
        print('Para iniciar una ejecución nueva: python entrenamiento/ejecutar_experimento_local.py --iniciar')
        return
    occupied=[]
    own={psutil.Process().pid,*[p.pid for p in psutil.Process().parents()]}
    for p in psutil.process_iter(['pid','cmdline','cwd']):
        try:
            if p.pid not in own and p.info['cwd'] and Path(p.info['cwd']).resolve()==ROOT and any(Path(a).name in ('ejecutar_experimento_local.py','generar_lote_neuronal.py','04_entrenar.py','completar_experimento.py') for a in (p.info['cmdline'] or [])):
                occupied.append(p.pid)
        except (psutil.Error,OSError):continue
    if occupied:raise SystemExit('Hay generación o entrenamiento del proyecto en curso. No se inició otro proceso: '+str(occupied))
    tools=ROOT/'recopilacion/data/herramientas/venv_generacion/Scripts/python.exe'
    if not tools.is_file():raise SystemExit('Primero prepara el entorno con recopilacion/preparar_generadores_neuronales.ps1.')
    for name in ('es_ES-davefx-medium','es_MX-ald-medium','es_ES-carlfm-x_low'):
        if not (ROOT/'recopilacion/data/herramientas/voces'/(name+'.onnx')).is_file():raise SystemExit('Falta la voz genérica de generación: '+name)
    reports=ROOT/'reports';reports.mkdir(exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    trace=reports/('bases_'+stamp+'.json')
    def run(*command):subprocess.run(list(map(str,command)),cwd=ROOT,check=True)
    run(sys.executable,ROOT/'recopilacion/auditoria_integral.py','--salida',reports/'auditoria_integral.json')
    run(sys.executable,ROOT/'recopilacion/seleccionar_bases_neuronales.py','--por-persona','2','--salida',trace)
    run(tools,'-u',ROOT/'recopilacion/generar_lote_neuronal.py','--trazabilidad-piloto',trace,'--max-train','53','--max-val','11',
        '--voces','es_ES-davefx-medium','es_MX-ald-medium','--epocas','50','--entrenar','--sin-parada-anticipada')
    lot=json.loads((reports/'LOTE_NEURONAL_ACTUAL.json').read_text(encoding='utf-8'))['carpeta']
    run(sys.executable,'-u',ROOT/'entrenamiento/completar_experimento.py','--lote',lot)


if __name__=='__main__':main()
