FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODELO_DIR=/modelo OMP_NUM_THREADS=2 OPENCV_IO_MAX_IMAGE_PIXELS=20000000
WORKDIR /app
COPY requirements/web.txt /app/requirements/web.txt
RUN pip install --no-cache-dir torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements/web.txt \
    && useradd --uid 10001 --create-home demo
COPY entrenamiento/modelo.py entrenamiento/comun.py entrenamiento/03_preparar_entradas.py /app/entrenamiento/
COPY aplicacion/__init__.py aplicacion/motor.py aplicacion/servidor.py /app/aplicacion/
COPY aplicacion/static /app/aplicacion/static
RUN chmod -R a+rX /app/entrenamiento /app/aplicacion
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3)"
CMD ["python", "-m", "uvicorn", "aplicacion.servidor:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--limit-concurrency", "4", "--timeout-keep-alive", "5"]
