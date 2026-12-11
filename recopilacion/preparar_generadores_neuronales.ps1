$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$mainPython = Join-Path $project '.venv\Scripts\python.exe'
$tools = Join-Path $PSScriptRoot 'data\herramientas'
$toolEnv = Join-Path $tools 'venv_generacion'
$toolPython = Join-Path $toolEnv 'Scripts\python.exe'
$facefusion = Join-Path $tools 'facefusion'
if (-not (Test-Path -LiteralPath $mainPython)) { throw 'Primero configura el entorno principal .venv.' }
New-Item -ItemType Directory -Path $tools -Force | Out-Null
if (-not (Test-Path -LiteralPath $toolPython)) {
    & $mainPython -m venv $toolEnv
    if ($LASTEXITCODE -ne 0) { throw 'No se pudo crear el entorno de generación.' }
}
$sharedPackages = Join-Path $project '.venv\Lib\site-packages'
Set-Content -LiteralPath (Join-Path $toolEnv 'Lib\site-packages\entorno_proyecto.pth') -Value $sharedPackages -Encoding ascii
if (-not (Test-Path -LiteralPath $facefusion)) {
    & git clone --depth 1 --branch 3.9.2 https://github.com/facefusion/facefusion.git $facefusion
    if ($LASTEXITCODE -ne 0) { throw 'No se pudo obtener FaceFusion.' }
}
$commit = & git -C $facefusion rev-parse HEAD
if ($commit -ne 'decc6c9d8f8e014878624452c6e8fe208726b4ec') { throw 'La versión de FaceFusion no coincide con la usada en el experimento.' }
& $toolPython -m pip install -r (Join-Path $project 'requirements\generacion-neuronal.txt')
if ($LASTEXITCODE -ne 0) { throw 'Falló la instalación de dependencias de generación.' }
& $toolPython -m piper_tts.download_voices es_ES-davefx-medium es_MX-ald-medium es_ES-carlfm-x_low --download-dir (Join-Path $tools 'voces')
if ($LASTEXITCODE -ne 0) { throw 'No se pudo obtener la voz neuronal.' }
Write-Output 'Entorno de generación preparado. No se cambiaron las etiquetas del dataset.'
