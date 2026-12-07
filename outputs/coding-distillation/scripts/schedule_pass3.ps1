# schedule_pass3.ps1
# Monitors PID of active Pass 2 watcher/runner (PID 5352 or PID 20708)
# When it finishes, archives Pass 2 results, pauses 20s to let Ollama/VRAM clear,
# and automatically launches Pass 3 of the 6-model consensus pipeline.

param(
    [int]$WaitPid = 5352
)

$ErrorActionPreference = "Continue"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectDir = Split-Path -Parent $ScriptDir
Set-Location $ProjectDir

$LogDir = "results-v3/logs"
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir -Force | Out-Null }
$WatcherLog = "$LogDir/pass3_watcher.log"

function Log-Message($msg) {
    $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$timestamp] $msg"
    Write-Host $line
    Add-Content -Path $WatcherLog -Value $line -Force
}

Log-Message "=========================================================="
Log-Message "Pass 3 Watcher initialized."
Log-Message "Target process to wait for: PID $WaitPid (Pass 2 pipeline runner/watcher)"
Log-Message "=========================================================="

try {
    $proc = Get-Process -Id $WaitPid -ErrorAction Stop
    Log-Message "Process PID $WaitPid found: $($proc.ProcessName). Waiting for exit..."
    $proc.WaitForExit()
    Log-Message "Process PID $WaitPid has completed successfully!"
} catch {
    Log-Message "Process PID $WaitPid was not found or already exited."
}

# Wait for file handles and background tasks to settle
Log-Message "Waiting 20 seconds for system, Ollama, and Docker handles to settle..."
Start-Sleep -Seconds 20

# Archive Pass 2 summaries before Pass 3 starts
$SummaryDir = "results-v3/summaries"
if (Test-Path "$SummaryDir/consensus_summary.json") {
    Copy-Item "$SummaryDir/consensus_summary.json" "$SummaryDir/consensus_summary_pass2_final.json" -Force
    Copy-Item "$SummaryDir/consensus_summary.md" "$SummaryDir/consensus_summary_pass2_final.md" -Force
    Log-Message "Archived Pass 2 consensus summary to consensus_summary_pass2_final.*"
}

# Preflight check on Ollama
Log-Message "Verifying Ollama service responsiveness..."
try {
    ollama list | Out-Null
    Log-Message "Ollama is ready and responsive."
} catch {
    Log-Message "Warning: Ollama check failed: $_"
}

Log-Message "=========================================================="
Log-Message "COMMENCING PASS 3 OF 6-MODEL CONSENSUS PIPELINE"
Log-Message "Start Time: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Log-Message "=========================================================="

$Pass3Log = "$LogDir/consensus_pass3_stdout.log"
Log-Message "Executing run_6model_consensus.ps1 (logging to $Pass3Log)..."

& powershell.exe -ExecutionPolicy Bypass -File "$ScriptDir\run_6model_consensus.ps1" *>> $Pass3Log

Log-Message "Pass 3 pipeline execution finished at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')."
