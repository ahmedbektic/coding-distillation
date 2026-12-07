# schedule_next_pass.ps1
# Monitors PID of active run_6model_consensus.ps1
# When it finishes, archives Pass 1 results, pauses 20s to let Ollama/VRAM clear,
# and automatically launches Pass 2 of the 6-model consensus pipeline.

param(
    [int]$WaitPid = 16728
)

$ErrorActionPreference = "Continue"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectDir = Split-Path -Parent $ScriptDir
Set-Location $ProjectDir

$LogDir = "results-v3/logs"
if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir -Force | Out-Null }
$WatcherLog = "$LogDir/pass2_watcher.log"

function Log-Message($msg) {
    $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$timestamp] $msg"
    Write-Host $line
    Add-Content -Path $WatcherLog -Value $line -Force
}

Log-Message "=========================================================="
Log-Message "Pass 2 Watcher initialized."
Log-Message "Target process to wait for: PID $WaitPid (run_6model_consensus.ps1)"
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

# Archive Pass 1 summaries before Pass 2 starts
$SummaryDir = "results-v3/summaries"
if (Test-Path "$SummaryDir/consensus_summary.json") {
    Copy-Item "$SummaryDir/consensus_summary.json" "$SummaryDir/consensus_summary_pass1_final.json" -Force
    Copy-Item "$SummaryDir/consensus_summary.md" "$SummaryDir/consensus_summary_pass1_final.md" -Force
    Log-Message "Archived Pass 1 consensus summary to consensus_summary_pass1_final.*"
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
Log-Message "COMMENCING PASS 2 OF 6-MODEL CONSENSUS PIPELINE"
Log-Message "Start Time: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Log-Message "=========================================================="

$Pass2Log = "$LogDir/consensus_pass2_stdout.log"
Log-Message "Executing run_6model_consensus.ps1 (logging to $Pass2Log)..."

& powershell.exe -ExecutionPolicy Bypass -File "$ScriptDir\run_6model_consensus.ps1" *>> $Pass2Log

Log-Message "Pass 2 pipeline execution finished at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')."
