"""Carga las bibliotecas CUDA de PyTorch y ejecuta FaceFusion sin modificarlo."""
import os
import runpy
import sys
import json
import time
import uuid
from pathlib import Path


def server(queue):
    """Reutiliza sesiones ONNX; cada trabajo conserva los controles de FaceFusion."""
    import torch
    import onnxruntime
    onnxruntime.preload_dlls()
    tool=Path(__file__).resolve().parent/'data/herramientas/facefusion'
    sys.path.insert(0,str(tool));os.chdir(tool)
    from facefusion import core,logger,state_manager
    from facefusion.args import apply_args
    from facefusion.jobs import job_manager
    from facefusion.program import create_program
    if not core.pre_check():raise RuntimeError('No se cumplen los requisitos de FaceFusion.')
    queue.mkdir(parents=True,exist_ok=True)
    (queue/'listo.json').write_text(json.dumps(dict(pid=os.getpid())),encoding='utf-8')
    while not (queue/'DETENER').exists():
        requests=sorted(queue.glob('*.pendiente'))
        if not requests:time.sleep(.2);continue
        for path in requests:
            job=json.loads(path.read_text(encoding='utf-8'));code=1;error=''
            try:
                args=vars(create_program().parse_args(job['argumentos']))
                apply_args(args,state_manager.init_item)
                logger.init(state_manager.get_item('log_level'))
                if not job_manager.init_jobs(state_manager.get_item('jobs_path')):raise RuntimeError('No se pudieron inicializar los trabajos.')
                # La misma ruta de headless-run: prechecks, filtros de contenido,
                # validación de modelos y procesamiento original sin modificar.
                code=core.process_headless(args)
            except Exception as exc:error=str(exc)
            reply=path.with_suffix('.respuesta')
            reply.write_text(json.dumps(dict(codigo=code,error=error)),encoding='utf-8')
            path.rename(path.with_suffix('.procesado'))


def shared_request(args):
    flag='-t' if '-t' in args else '--target-path'
    if flag not in args:return None
    target=Path(args[args.index(flag)+1]).resolve()
    queue=target.parent.parent/'cola_generador'
    if not (queue/'listo.json').exists():return None
    path=queue/(uuid.uuid4().hex+'.pendiente')
    path.write_text(json.dumps(dict(argumentos=args)),encoding='utf-8')
    reply=path.with_suffix('.respuesta');start=time.monotonic()
    while not reply.exists():
        if time.monotonic()-start>280:raise TimeoutError('Tiempo agotado esperando el generador; no se asignó éxito.')
        time.sleep(.2)
    result=json.loads(reply.read_text(encoding='utf-8'))
    if result.get('error'):print(result['error'],flush=True)
    return result['codigo']

if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[1]=='--servidor':
        server(Path(sys.argv[2]).resolve());sys.exit(0)
    code=shared_request(sys.argv[1:])
    if code is not None:sys.exit(code)
    import torch
    import onnxruntime
    onnxruntime.preload_dlls()
    tool=Path(__file__).resolve().parent/'data/herramientas/facefusion'
    sys.path.insert(0,str(tool));os.chdir(tool)
    sys.argv=[str(tool/'facefusion.py')]+sys.argv[1:]
    runpy.run_path(str(tool/'facefusion.py'),run_name='__main__')
