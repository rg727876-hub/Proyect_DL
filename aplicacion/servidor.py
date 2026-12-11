"""API y página de demostración. Arranque: python -m uvicorn aplicacion.servidor:app."""
import asyncio
import hmac
import json
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.staticfiles import StaticFiles

from .motor import Motor

ROOT = Path(__file__).resolve().parent
MAX_BODY = 48 * 1024 * 1024


class LimitarCarga:
    """Cuenta bytes reales incluso cuando no hay Content-Length (carga fragmentada)."""
    def __init__(self, app): self.app = app
    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http': return await self.app(scope, receive, send)
        headers = dict(scope.get('headers', []))
        token = os.environ.get('APP_TOKEN', '')
        if scope.get('path', '').startswith('/api/') and token:
            received = headers.get(b'authorization', b'').decode('latin1')
            if not hmac.compare_digest(received.encode('utf-8'), ('Bearer '+token).encode('utf-8')):
                return await JSONResponse({'detail': 'Introduce la clave de la demostración.'}, status_code=401)(scope, receive, send)
        try:
            if int(headers.get(b'content-length', b'0')) > MAX_BODY: raise CargaGrande()
        except (ValueError, CargaGrande):
            return await JSONResponse({'detail': 'La carga supera el límite de 48 MB.'}, status_code=413)(scope, receive, send)
        total = 0
        async def limited_receive():
            nonlocal total
            msg = await receive(); total += len(msg.get('body', b''))
            if total > MAX_BODY: raise CargaGrande()
            return msg
        try: await self.app(scope, limited_receive, send)
        except CargaGrande:
            await JSONResponse({'detail': 'La carga supera el límite de 48 MB.'}, status_code=413)(scope, receive, send)


class CargaGrande(HTTPException):
    def __init__(self): super().__init__(413, 'La carga supera el límite de 48 MB.')


@asynccontextmanager
async def lifespan(app):
    folder = Path(os.environ.get('MODELO_DIR', ROOT/'pesos'))
    app.state.motor = await run_in_threadpool(Motor, folder)
    baseline=os.environ.get('MODELO_BASE_DIR','')
    app.state.motor_base=await run_in_threadpool(Motor, Path(baseline)) if baseline else None
    if app.state.motor_base and app.state.motor_base.config.get('usar_referencias',True):
        raise RuntimeError('El modelo de comparación debe estar entrenado sin referencias.')
    app.state.ocupado = asyncio.Lock()
    yield


app = FastAPI(title='Análisis audiovisual · Grupo 7', lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(LimitarCarga)
app.mount('/static', StaticFiles(directory=ROOT/'static'), name='static')


@app.middleware('http')
async def cabeceras(request: Request, call_next):
    response = await call_next(request)
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'no-referrer'
    response.headers['Cache-Control'] = 'no-store'
    response.headers['Content-Security-Policy'] = "default-src 'self'; img-src 'self' blob:; media-src 'self' blob:; style-src 'self'; script-src 'self'; frame-ancestors 'none'; base-uri 'none'"
    return response


@app.get('/')
def home(): return FileResponse(ROOT/'static/index.html')


@app.get('/health')
def health(): return {'estado': 'listo', 'provisional': True}


@app.get('/api/modelo')
def info(request: Request):
    config = request.app.state.motor.config
    result={k: config[k] for k in ('nombre', 'alcance', 'metricas', 'provisional') if k in config}
    result['ejemplos_disponibles']=all((request.app.state.motor.folder/'ejemplos'/(str(c)+'.pt')).is_file() for c in range(4))
    result['comparacion_disponible']=request.app.state.motor_base is not None
    return result


async def guardar(upload, folder, name, extensions, max_bytes):
    suffix = Path(upload.filename or '').suffix.lower()
    if suffix not in extensions: raise HTTPException(422, 'Formato no admitido para '+name+'.')
    dest = folder/(name+suffix)
    size = 0
    with dest.open('wb') as f:
        while chunk := await upload.read(1024 * 1024):
            size += len(chunk)
            if size > max_bytes: raise HTTPException(413, 'El archivo '+name+' es demasiado grande.')
            f.write(chunk)
    if not size: raise HTTPException(422, 'El archivo '+name+' está vacío.')
    return dest


@app.post('/api/analizar')
async def analizar(request: Request, video: Annotated[UploadFile, File()], foto: Annotated[UploadFile, File()],
                   voz: Annotated[UploadFile, File()], inicio: Annotated[float, Form()] = 0):
    lock = request.app.state.ocupado
    try:
        if lock.locked(): raise HTTPException(429, 'Hay un análisis en curso. Espera unos segundos e inténtalo otra vez.')
        async with lock:
            t0 = time.monotonic()
            with tempfile.TemporaryDirectory(prefix='g7_') as tmp:
                folder = Path(tmp)
                paths = [await guardar(video, folder, 'video', {'.mp4', '.mov', '.webm'}, 32*1024*1024),
                         await guardar(foto, folder, 'foto', {'.jpg', '.jpeg', '.png'}, 5*1024*1024),
                         await guardar(voz, folder, 'voz', {'.wav', '.mp3', '.m4a'}, 10*1024*1024)]
                motor = request.app.state.motor
                sample, quality = await run_in_threadpool(motor.preparar, *paths, inicio, folder)
                result = await run_in_threadpool(motor.predecir, sample)
                if request.app.state.motor_base:
                    result['comparacion_sin_referencias']=await run_in_threadpool(request.app.state.motor_base.predecir,sample)
                result.update(calidad_entrada=quality, segundos_proceso=round(time.monotonic()-t0, 2), archivos_conservados=False)
                return result
    except ValueError as exc: raise HTTPException(422, str(exc)) from exc
    finally:
        for upload in (video, foto, voz): await upload.close()


@app.post('/api/demo/{clase}')
async def demo(request: Request, clase: int):
    if clase not in range(4): raise HTTPException(404, 'Ejemplo inexistente.')
    lock = request.app.state.ocupado
    if lock.locked(): raise HTTPException(429, 'Hay un análisis en curso.')
    async with lock:
        path = request.app.state.motor.folder/'ejemplos'/(str(clase)+'.pt')
        if not path.is_file(): raise HTTPException(404, 'Ejemplos no incluidos en este despliegue.')
        sample = await run_in_threadpool(torch.load, path, map_location='cpu', weights_only=True)
        result = await run_in_threadpool(request.app.state.motor.predecir, sample)
        if request.app.state.motor_base:
            result['comparacion_sin_referencias']=await run_in_threadpool(request.app.state.motor_base.predecir,sample)
        result.update(clase_intervencion_registrada=clase, ejemplo_conocido_de_validacion=True, archivos_conservados=False)
        return result
