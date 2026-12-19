# Reindexa documentos, memoria, codigo y simbolos de IA Local.
# Variables opcionales: IA_LOCAL_HOME (raiz de datos), IA_LOCAL_QLORA, IA_LOCAL_PYTHON.
$ErrorActionPreference = 'Stop'
$base = if ($env:IA_LOCAL_HOME) { $env:IA_LOCAL_HOME } else { Join-Path $env:USERPROFILE 'IA-Local' }
$tools = Join-Path $PSScriptRoot ''
$py = if ($env:IA_LOCAL_PYTHON) { $env:IA_LOCAL_PYTHON } else { 'python' }
$logDir = Join-Path $base 'logs'
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Force -Path $logDir | Out-Null }
$log = Join-Path $logDir 'logs_reindex.txt'

function Log($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg
    Write-Host $line
    Add-Content -Path $log -Value $line -Encoding utf8
}

Log "Inicio reindexado ($base)"
& $py (Join-Path $tools 'rag.py') indexar *>> $log
& $py (Join-Path $tools 'codigo.py') indexar --gpu *>> $log
& $py (Join-Path $tools 'simbolos.py') indexar *>> $log
Log "Reindexado terminado"
