# Keeps Windows from idle-sleeping while AVRLM training/eval scripts run; exits by itself when none
# are left for 3 checks in a row (about 3 min). Changes no settings (SetThreadExecutionState).
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
$ES_CONTINUOUS = [uint32]2147483648; $ES_SYSTEM_REQUIRED = [uint32]1
$miss = 0
while ($miss -lt 3) {
    $busy = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'steps234|steps23b|overnight_seeds|run_a3\.py|scripts/a4_' -and $_.CommandLine -notmatch 'keepawake' }
    if ($busy) { $miss = 0; [W.P]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED) | Out-Null } else { $miss++ }
    Start-Sleep 60
}
[W.P]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
