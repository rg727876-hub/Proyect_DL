# Pasos en Windows (PowerShell, terminal de VS Code)

1. Abrir la carpeta en VS Code: `Archivo > Abrir carpeta` y elegir `Descargas\Deepfakes_G7_semana7\recopilacion`.
   Abrir la terminal con `Ctrl + ñ` (o `Terminal > Nueva terminal`).

2. Crear y activar un entorno virtual:
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   Si PowerShell bloquea la activación, ejecutar primero esto y volver a activar:
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

3. Instalar ffmpeg (una sola vez) y cerrar y volver a abrir VS Code:
   ```powershell
   winget install Gyan.FFmpeg
   ffmpeg -version
   ```

4. Instalar solo lo que necesita el scraper:
   ```powershell
   pip install yt-dlp pandas
   ```

5. Editar `personas.csv`: cambiar los nombres de ejemplo por las personas elegidas.
   Las consultas se separan con `|`.

6. Probar sin descargar (solo registra lo que encontraría):
   ```powershell
   python scraper.py --por-consulta 3 --solo-metadatos
   ```
   Revisar `data\metadatos.csv`. Si los resultados se ven bien, borrar ese archivo y descargar:
   ```powershell
   python scraper.py --por-consulta 3
   ```

7. Para el filtrado (`filtrar.py`) instalar el resto:
   ```powershell
   pip install -r requirements.txt
   ```
   Si `insightface` falla al instalar, hay que instalar "Microsoft C++ Build Tools"
   (opción "Desarrollo para el escritorio con C++") o usar Python 3.11 para el entorno.
   Luego poner 2 o 3 fotos de cada persona en `data\referencias\<persona_id>\` (de otro video) y ejecutar:
   ```powershell
   python filtrar.py
   ```
   El resumen final (ventanas descartadas por motivo) va en la tabla 2.3 del informe.
