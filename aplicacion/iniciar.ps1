$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $project
$pointer = Join-Path $project 'reports\APP_MODELO_ACTUAL.json'
if (-not $env:MODELO_DIR -and (Test-Path -LiteralPath $pointer)) {
    $modelos = Get-Content -LiteralPath $pointer -Raw | ConvertFrom-Json
    $env:MODELO_DIR = $modelos.carpeta
    if ($modelos.comparacion -and -not $env:MODELO_BASE_DIR) { $env:MODELO_BASE_DIR = $modelos.comparacion }
}
& (Join-Path $project '.venv\Scripts\python.exe') -m uvicorn aplicacion.servidor:app --host 127.0.0.1 --port 8765 --workers 1
if ($LASTEXITCODE -ne 0) { throw 'No se pudo iniciar la aplicación. Revisa el modelo exportado y las dependencias web.' }
