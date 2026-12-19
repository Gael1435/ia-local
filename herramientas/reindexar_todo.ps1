# Reindexa documentos, codigo y simbolos de IA Local (uso manual o tarea programada diaria).
# Escribe el registro en C:\AI\logs_reindex.txt
$ErrorActionPreference = 'Continue'
$py = 'C:\Users\gaele\AppData\Local\Programs\Python\Python311\python.exe'
$base = 'C:\Users\gaele\IA-Local\herramientas'
$log = 'C:\AI\logs_reindex.txt'
$oll = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
New-Item -ItemType Directory -Force -Path 'C:\AI' | Out-Null
Add-Content -Path $log -Value "=== Reindexado $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" -Encoding UTF8
try { & $oll stop mimo-v2.6:9b *> $null } catch {}
try { & $oll stop qwen3.5-4b-personal:latest *> $null } catch {}
Start-Sleep -Seconds 2
$env:PYTHONUTF8 = '1'
& $py "$base\codigo.py" indexar --gpu --batch 8 *>> $log
& $py "$base\rag.py" indexar *>> $log
& $py "$base\simbolos.py" indexar *>> $log
Add-Content -Path $log -Value "=== Fin $(Get-Date -Format 'HH:mm:ss') ===" -Encoding UTF8
