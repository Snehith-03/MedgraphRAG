# Dot-source at the start of every terminal session:  . .\scripts\env.ps1
# Keeps ALL caches and temp files on D: (C: is nearly full).
$root = Split-Path -Parent $PSScriptRoot
$env:PIP_CACHE_DIR = "$root\caches\pip"
$env:HF_HOME       = "$root\caches\hf"
$env:TEMP          = "$root\caches\tmp"
$env:TMP           = "$root\caches\tmp"
$env:PYTHONUTF8    = "1"
& "$root\.venv\Scripts\Activate.ps1"
Write-Host "medrag env ready. HF_HOME=$env:HF_HOME"
