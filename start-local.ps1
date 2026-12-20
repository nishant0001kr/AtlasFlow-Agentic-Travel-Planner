$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$runtime = Join-Path $PSScriptRoot '.local'
$env:OLLAMA_MODELS = "$runtime\models"
$env:OLLAMA_NO_CLOUD = '1'
$env:OLLAMA_CONTEXT_LENGTH = '4096'
$env:OLLAMA_NUM_PARALLEL = '1'
try {
    $null = Invoke-RestMethod http://127.0.0.1:11434/api/tags -TimeoutSec 2
} catch {
    Start-Process -FilePath "$runtime\ollama.exe" -ArgumentList serve -WindowStyle Hidden
}
& .\.venv\Scripts\python.exe -m uvicorn atlasflow.api:app --host 127.0.0.1 --port 8000 --no-access-log
