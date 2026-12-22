# Restarts an unattended chain if it dies, hangs (log silent for HangMin) or ends with outputs missing.
# At most MaxRestarts restarts, then it gives up. Keeps Windows awake meanwhile; changes no settings.
# Only stops the chain it watches (matched by script name). Log: runs/watchdog.log
param([string]$Chain = 'scripts/steps23c.sh', [string]$Log = 'runs/steps23b.log', [string]$Done = 'STEPS23B DONE',
      [string]$Need = 'results/a4/eval_q2_s1.json,results/a4/eval_q2_s2.json,results/a4/penalty_curve.json',
      [string]$Out = 'runs/watchdog.log', [int]$PollSec = 60, [double]$HangMin = 45, [int]$MaxRestarts = 4)
$root = Split-Path $PSScriptRoot; Set-Location $root
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
function Write-Note($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Out-File $Out -Append -Encoding utf8 }
function Get-Chain { @(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'bash.exe' -and $_.CommandLine -match ('bash\.exe"?\s+' + [regex]::Escape($Chain) + '\s*$') }) }
$restarts = 0; $offset = 0; $started = Get-Date
Write-Note "watching $Chain (running: $((Get-Chain).Count -gt 0))"
while ($true) {
    [W.P]::SetThreadExecutionState([uint32]2147483649) | Out-Null
    $c = Get-Chain; $why = $null
    if (-not $c.Count) { Start-Sleep ([math]::Min(20, $PollSec)); $c = Get-Chain }   # two misses in a row, never a start-up race
    if ($c.Count) {
        $last = (Get-Item $Log).LastWriteTime; if ($last -lt $started) { $last = $started }
        if (((Get-Date) - $last).TotalMinutes -gt $HangMin) {
            $why = "log silent for $HangMin min"
            $c | ForEach-Object { taskkill /T /F /PID $_.ProcessId 2>$null | Out-Null }
            Start-Sleep 5
        }
    } else {
        $missing = @($Need -split ',' | Where-Object { -not (Test-Path $_) })
        $ended = [bool](Get-Content $Log -Tail 5 | Select-String -SimpleMatch $Done)
        if ($ended -and -not $missing.Count) { Write-Note 'finished, all outputs present'; break }
        $why = "chain not running (ended: $ended, missing: $($missing -join ' '))"
    }
    if ($why) {
        if ($restarts -ge $MaxRestarts) { Write-Note "GAVE UP after $restarts restarts: $why"; break }
        $restarts++
        $cmd = "cmd.exe /c cd /d $root && `"C:\Program Files\Git\bin\bash.exe`" -c `"bash $Chain >> $Log 2>&1`""
        $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = $root }
        $started = Get-Date
        Write-Note "restart $restarts/${MaxRestarts}: $why -> PID $($r.ProcessId)"
    }
    Start-Sleep $PollSec
}
[W.P]::SetThreadExecutionState([uint32]2147483648) | Out-Null
