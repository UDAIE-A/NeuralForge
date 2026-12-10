#requires -Version 5.1
<#
.SYNOPSIS
  GPU crash watchdog for "display driver died and never came back".

  Watches the System event log for TDR/GPU faults (Display 4101/4102,
  nvlddmkm faults, dxgkrnl reset failures, WHEA), then verifies whether the
  driver actually recovered. Also runs an independent heartbeat every few
  seconds, so it fires even when Windows logs NOTHING during the crash.

  On unrecovered driver: writes gpu-watchdog-log.csv row, drops a
  DRIVER-DEAD-<timestamp>.txt marker (with full state snapshot) and beeps.

.NOTES
  Designed to run 24x7 at PC startup as a scheduled task (see -INSTALL below).
  When the GPU driver crashes AND fails to recover within the timeout, the PC
  is automatically restarted (disable with -NoRestart).
  All timestamps logged in UTC to avoid confusion across reboots.

.EXAMPLES
  .\gpu-watchdog.ps1 -Install                     # register 24x7 boot task (run elevated once)
  .\gpu-watchdog.ps1 -Uninstall                   # remove that task
  .\gpu-watchdog.ps1                              # watch forever, Ctrl+C to stop (manual run)
  .\gpu-watchdog.ps1 -RecoveryTimeoutSeconds 180  # longer "did it come back?" window
  .\gpu-watchdog.ps1 -NoRestart                   # never auto-restart, just beep+log
  .\gpu-watchdog.ps1 -RunSeconds 20 -TestEvent    # self-test run (exits after 20s)
#>
[CmdletBinding()]
param(
    # How long after a crash before we declare "driver did NOT come back"
    [int]$RecoveryTimeoutSeconds = 120,
    [int]$RecoveryPollSeconds    = 3,
    # Heartbeat: fire "dead" after this many consecutive failed checks
    # (interval 5s x 6 = ~30s of silence before declaring driver dead)
    [int]$HeartbeatFailCount     = 6,
    # Automatic PC restart once the driver is confirmed dead
    [int]$RestartGraceSeconds    = 45,            # countdown so open apps can flush unsaved data
    [switch]$NoRestart,
    [int]$RunSeconds             = 0,          # 0 = run until Ctrl+C
    [switch]$TestEvent,                        # inject a fake crash to test the pipeline
    [switch]$NoBeep,
    # Scheduled-task management
    [switch]$Install,                          # register 24x7 at-boot task (elevated)
    [switch]$Uninstall,                        # remove the task
    [string]$TaskName            = 'GPU-Watchdog',
    [string]$LogFile             = (Join-Path $PSScriptRoot 'gpu-watchdog-log.csv')
)

$ErrorActionPreference = 'Continue'

# Internal trace file: survives even when output is invisible (SYSTEM/hidden window) so
# we can debug "watchdog started then died" from disk.
$TraceFile = Join-Path $PSScriptRoot 'watchdog-trace.log'
function Trace-Wd {
    param([string]$Message)
    try { ("{0} [pid {1}] {2}" -f (Get-Date -Format o), $PID, $Message) | Out-File -FilePath $TraceFile -Append -Encoding UTF8 } catch {}
}

$HbIntervalSeconds = 5
$CsvColumns        = @('time_utc','kind','provider','event_id','level','event_summary','verdict','detail')

# Providers/event-IDs in the System log that mean GPU trouble (RTX 3060 = nvlddmkm)
$WatchProviders = @{
    'Display'     = @(4101, 4102, 4104, 4107)      # TDR events (incl. "successfully recovered")
    'nvlddmkm'    = @(14, 145, 153, 1000, 1001)    # NVIDIA driver faults
    'dxgkrnl'     = @(117, 119, 121)               # DirectX graphics reset issues
    'WHEA-Logger' = @(17, 18, 20, 23)              # PCIe/GPU hardware error context
}
$CrashTerms = 'nvlddmkm','display driver','graphics device','live dump',
              'stopped responding','successfully recovered','reset.*failed'
$CrashRegex = ($CrashTerms -join '|')

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
function Write-LogRow {
    param([hashtable]$Row)
    if (-not (Test-Path -LiteralPath $LogFile)) {
        ($CsvColumns -join ',') | Out-File -FilePath $LogFile -Encoding UTF8
    }
    $values = foreach ($col in $CsvColumns) {
        $v = [string]$Row[$col]
        if ($v -like '*,*') { '"' + ($v -replace '"',"`"`"") + '"' } else { $v }
    }
    ($values -join ',') | Out-File -FilePath $LogFile -Append -Encoding UTF8
}

# ---------------------------------------------------------------------------
# Device / display state probes
# ---------------------------------------------------------------------------
function Get-GpuPnp {
    <# Actual GPU PnP device. Retries - WMI can be wedged mid-crash. #>
    for ($i = 0; $i -lt 4; $i++) {
        try {
            $gpu = Get-PnpDevice -Class Display -ErrorAction Stop |
                   Where-Object { $_.FriendlyName -match 'NVIDIA|GeForce|Radeon|AMD|Intel' } |
                   Select-Object -First 1
            if ($gpu) { return $gpu }
        } catch { Start-Sleep -Seconds 1 }
    }
    return $null
}

function Get-GpuProblemCode {
    param([string]$InstanceId)
    try { (Get-PnpDeviceProperty -InstanceId $InstanceId -KeyName 'DEVPKEY_Device_ProblemCode' -ErrorAction Stop).Data }
    catch { $null }
}

function Get-ActiveDisplayCount {
    try {
        $c = @(Get-CimInstance -Namespace root\wmi -ClassName WmiMonitorBasicDisplayParams -ErrorAction Stop |
               Where-Object { $_.Active }).Count
        if ($c -gt 0) { return $c }
    } catch {}
    try { return @([System.Windows.Forms.Screen]::AllScreens).Count } catch { return -1 }
}

function Test-DwmAlive {
    <# DWM having GPU engine instances = compositor pipelines rebuilt after
       the driver came back. Presence is the signal (usage may be 0 if idle).
       $true alive / $false missing / $null probe failed. #>
    try {
        $dwmPid = (Get-Process dwm -ErrorAction Stop | Select-Object -First 1).Id
        $c = Get-Counter '\GPU Engine(*)\Utilization Percentage' -ErrorAction Stop
        $dwmInstances = @($c.CounterSamples | Where-Object { $_.InstanceName -match "pid_${dwmPid}_" })
        return ($dwmInstances.Count -gt 0)
    } catch { return $null }
}

function Get-GpuState {
    <# Combined snapshot used by both event-triggered checks and heartbeat #>
    $gpu   = Get-GpuPnp
    $state = [ordered]@{
        problematic  = $false
        detail       = ''
        gpu_name     = if ($gpu) { $gpu.FriendlyName } else { '<not enumerated>' }
        pnp_status   = if ($gpu) { [string]$gpu.Status } else { 'WMI-EMPTY' }
        problem_code = $null
        displays     = Get-ActiveDisplayCount
        dwm_alive    = Test-DwmAlive
    }
    if ($gpu) { $state.problem_code = Get-GpuProblemCode -InstanceId $gpu.InstanceId }

    if ($state.pnp_status -like '*WMI-EMPTY*') {
        $state.problematic = $true
        $state.detail      = 'GPU no longer enumerable - driver very dead'
    }
    elseif ($state.pnp_status -eq 'Error' -or $state.problem_code -eq 43) {
        $state.problematic = $true
        $state.detail      = "device Status=$($state.pnp_status) ProblemCode=$($state.problem_code)"
    }
    elseif ($state.displays -eq 0) {
        $state.problematic = $true
        $state.detail      = 'zero active displays while GPU device claims OK'
    }
    elseif ($state.dwm_alive -eq $false) {
        $state.problematic = $true
        $state.detail      = 'DWM has no GPU engine instance - compositor dead'
    }
    return $state
}

# ---------------------------------------------------------------------------
# Recovery verdict after a crash
# ---------------------------------------------------------------------------
function Assert-Recovery {
    param([datetime]$CrashTime)
    $deadline  = (Get-Date).AddSeconds($RecoveryTimeoutSeconds)
    $lastState = $null

    while ((Get-Date) -lt $deadline) {
        $lastState = Get-GpuState
        if (-not $lastState.problematic) {
            return 'recovered_ok (device ok, displays back, DWM on GPU)'
        }
        Start-Sleep -Seconds $RecoveryPollSeconds
    }

    switch -Regex ($lastState.detail) {
        'enumerable|Status=Error|ProblemCode=43' { return "NOT_RECOVERED ($($lastState.detail))" }
        'zero active displays'                   { return "NOT_RECOVERED ($($lastState.detail))" }
        'DWM has no GPU'                         { return "NOT_RECOVERED ($($lastState.detail))" }
        default                                  { return "SUSPECT ($($lastState.detail))" }
    }
}

# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------
function Send-Alert {
    if ($NoBeep) { return }
    try {
        1..10 | ForEach-Object { [console]::beep(500 + ($_ * 90), 200); Start-Sleep -Milliseconds 100 }
    } catch {}
}

function Save-DeadMarker {
    param([datetime]$CrashTime, [string]$Verdict, $State, [string]$Trigger, [string]$RestartNote = 'none')
    $path = Join-Path $PSScriptRoot ("DRIVER-DEAD-{0}.txt" -f $CrashTime.ToString('yyyyMMdd-HHmmss'))
    $vc   = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Select-Object -First 1
    $boot = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue | Select-Object -ExpandProperty LastBootUpTime
    $out  = @"
GPU CRASH AT       : $($CrashTime.ToString('u'))
DEAD UNTIL         : $((Get-Date).ToString('u'))
TRIGGER            : $Trigger
VERDICT            : $Verdict
AUTO-RESTART       : $RestartNote
GPU                : $($State.gpu_name)
PnP Status         : $($State.pnp_status)
Problem Code       : $($State.problem_code)
Active Displays    : $($State.displays)
DWM GPU instances  : $($State.dwm_alive)
Driver Version     : $($vc.DriverVersion)
Refresh Rate       : $($vc.CurrentRefreshRate) Hz
Resolution         : $($vc.CurrentHorizontalResolution)x$($vc.CurrentVerticalResolution)
Uptime (min)       : $(if ($boot) { [math]::Round((([datetime]::Now) - $boot).TotalMinutes, 1) } else { 'n/a' })
Watchdog PID       : $PID
Host               : $env:COMPUTERNAME / $env:USERNAME
"@
    Set-Content -Path $path -Value $out -Encoding UTF8
    Write-Host "  marker: $path" -ForegroundColor Yellow
}

# ---------------------------------------------------------------------------
# Event-log polling (new System events since last check)
# ---------------------------------------------------------------------------
function Get-NewCrashEvents {
    param([datetime]$Since)
    try {
        $events = Get-WinEvent -FilterHashtable @{ LogName = 'System'; StartTime = $Since } -ErrorAction Stop
    } catch { return @() }

    foreach ($e in $events) {
        $hit = $false
        if ($WatchProviders.ContainsKey($e.ProviderName) -and $WatchProviders[$e.ProviderName] -contains $e.Id) { $hit = $true }
        elseif ($e.Message -and ($e.Message -match $CrashRegex)) { $hit = $true }
        if ($hit) { $e }
    }
}

# ---------------------------------------------------------------------------
# Main pipeline: what to do when a crash is found
# ---------------------------------------------------------------------------
function Invoke-CrashHandler {
    param($Trigger, [string]$Provider, [int]$EventId, [string]$Level, [string]$Summary)

    $crashTime = Get-Date
    Write-LogRow @{
        time_utc      = $crashTime.ToUniversalTime().ToString('o')
        kind          = $Trigger
        provider      = $Provider
        event_id      = $EventId
        level         = $Level
        event_summary = $Summary
        verdict       = 'verifying...'
        detail        = ''
    }
    Write-Host ""
    Write-Host ("[{0}] CRASH DETECTED ({1}) {2}: {3}" -f $crashTime.ToString('HH:mm:ss'), $Trigger, $Provider, $Summary) -ForegroundColor Red

    $verdict = Assert-Recovery -CrashTime $crashTime
    $st      = Get-GpuState
    $isDead  = $verdict -match 'NOT_RECOVERED|SUSPECT'

    $detail = ("status={0} code={1} displays={2} dwm={3}" -f $st.pnp_status, $st.problem_code, $st.displays, $st.dwm_alive)
    Write-LogRow @{
        time_utc      = (Get-Date).ToUniversalTime().ToString('o')
        kind          = $Trigger
        provider      = $Provider
        event_id      = $EventId
        level         = $Level
        event_summary = $Summary
        verdict       = $verdict
        detail        = $detail
    }
    $verdictColor = if ($isDead) { 'Red' } else { 'Green' }
    Write-Host ("    verdict: {0}   [{1}]" -f $verdict, $detail) -ForegroundColor $verdictColor

    if ($isDead) {
        Send-Alert
        if (-not $NoRestart -and $verdict -match 'NOT_RECOVERED') {
            Save-DeadMarker -CrashTime $crashTime -Verdict $verdict -State $st `
                            -Trigger "$Provider#$EventId $Trigger" -RestartNote "PC restart scheduled in $RestartGraceSeconds s (shutdown /r /f)"
            Write-LogRow @{
                time_utc      = (Get-Date).ToUniversalTime().ToString('o')
                kind          = $Trigger
                provider      = $Provider
                event_id      = $EventId
                level         = $Level
                event_summary = $Summary
                verdict       = 'RESTART_PENDING'
                detail        = "driver still dead after $RecoveryTimeoutSeconds s - issuing shutdown /r /t $RestartGraceSeconds /f"
            }
            Write-Host ("    ACTION : scheduling PC restart in {0}s (shutdown /r /t {0} /f)" -f $RestartGraceSeconds) -ForegroundColor Magenta
            & "$env:WinDir\System32\shutdown.exe" /r /t $RestartGraceSeconds /f `
                /c "GPU watchdog: display driver failed to recover - restarting PC"
            if ($LASTEXITCODE -ne 0) {
                Write-Host ("    shutdown.exe failed (exit {0}) - machine NOT restarted. Run watchdog elevated." -f $LASTEXITCODE) -ForegroundColor Yellow
                Write-LogRow @{
                    time_utc      = (Get-Date).ToUniversalTime().ToString('o')
                    kind          = $Trigger
                    provider      = $Provider
                    event_id      = $EventId
                    level         = $Level
                    event_summary = $Summary
                    verdict       = 'RESTART_FAILED'
                    detail        = "shutdown.exe exit=$LASTEXITCODE"
                }
            } else {
                # countdown queued: sleep so the watchdog does not fire another handler
                Start-Sleep -Seconds ([Math]::Min($RestartGraceSeconds, 120))
            }
        } else {
            Save-DeadMarker -CrashTime $crashTime -Verdict $verdict -State $st `
                            -Trigger "$Provider#$EventId $Trigger" -RestartNote 'disabled (NoRestart or non-fatal verdict)'
        }
    } else {
        if (-not $NoBeep) { try { [console]::beep(880, 250) } catch {} }
    }
}

# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------
Trace-Wd ('startup args: ' + ($PSBoundParameters.Keys -join ',') + ' user=' + $env:USERNAME + ' elevated-pid-ok')
Add-Type -AssemblyName System.Windows.Forms

$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
           ).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    Write-Host "Not elevated - PnP/GPU queries may be degraded. Prefer an admin PowerShell." -ForegroundColor Yellow
}

# ---------------------------------------------------------------------------
# Scheduled-task management (register once, run elevated; runs at every boot)
# ---------------------------------------------------------------------------
if ($Install) {
    if (-not $isAdmin) {
        Write-Host "-Install requires an ELEVATED PowerShell. Aborting." -ForegroundColor Red
        exit 1
    }
    # -Command form instead of -File: on this machine, "-File" launches of .ps1 get
    # blocked in the SYSTEM context (exit 1 before execution), while invoking the
    # script from -Command works (proven by probe test). Same behaviour everywhere.
    $action    = New-ScheduledTaskAction -Execute 'powershell.exe' `
                 -Argument ('-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -Command "& ''{0}''"' -f $PSCommandPath)
    $trigger   = New-ScheduledTaskTrigger -AtStartup
    $principal = New-ScheduledTaskPrincipal -UserId 'SYSTEM' -LogonType ServiceAccount -RunLevel Highest
    $settings  = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
                    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 2) -StartWhenAvailable `
                    -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
    if (Get-ScheduledTask -TaskName $TaskName -TaskPath '\' -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $TaskName -TaskPath '\' -Confirm:$false
    }
    Register-ScheduledTask -TaskName $TaskName -TaskPath '\' -Action $action -Trigger $trigger `
                           -Principal $principal -Settings $settings -Force | Out-Null
    Write-Host ("Installed scheduled task '{0}': starts at every boot as SYSTEM (24x7 while PC is on)." -f $TaskName) -ForegroundColor Green
    Start-ScheduledTask -TaskName $TaskName -TaskPath '\'
    Write-Host "Task started now - you can close this window." -ForegroundColor Green
    exit 0
}
if ($Uninstall) {
    if (Get-ScheduledTask -TaskName $TaskName -TaskPath '\' -ErrorAction SilentlyContinue) {
        if ($isAdmin) { Unregister-ScheduledTask -TaskName $TaskName -TaskPath '\' -Confirm:$false }
        else { & "$env:WinDir\System32\schtasks.exe" /Delete /TN $TaskName /F | Out-Null }
        Write-Host ("Scheduled task '{0}' removed." -f $TaskName) -ForegroundColor Green
    } else {
        Write-Host ("Scheduled task '{0}' not found." -f $TaskName) -ForegroundColor Yellow
    }
    exit 0
}

($CsvColumns -join ',') | Out-File -FilePath $LogFile -Encoding UTF8   # fresh header per session

$baseline = Get-GpuState
Trace-Wd ('baseline: gpu=' + $baseline.gpu_name + ' status=' + $baseline.pnp_status + ' displays=' + $baseline.displays + ' dwm=' + $baseline.dwm_alive)
Write-Host ""
Write-Host "=== GPU Watchdog running ===" -ForegroundColor Cyan
Write-Host ("GPU       : {0} [{1}] code={2}" -f $baseline.gpu_name, $baseline.pnp_status, $baseline.problem_code)
Write-Host ("Displays  : {0}    DWM-on-GPU: {1}" -f $baseline.displays, $baseline.dwm_alive)
$watched = ($WatchProviders.Keys | ForEach-Object { "$_($($WatchProviders[$_] -join '/'))" }) -join ', '
Write-Host ("Watching  : " + $watched)
Write-Host ("Recovery  : timeout {0}s, poll every {1}s" -f $RecoveryTimeoutSeconds, $RecoveryPollSeconds)
Write-Host ("Heartbeat : every {0}s, dead after {1} consecutive failures (works even when nothing is logged)" -f $HbIntervalSeconds, $HeartbeatFailCount)
$restartTxt = if ($NoRestart) { '[DISABLED -NoRestart]' } else { "PC restarts {0}s after verdict NOT_RECOVERED" -f $RestartGraceSeconds }
Write-Host ("Restart   : " + $restartTxt)
Write-Host ("Log       : {0}" -f $LogFile)
Write-Host "Ctrl+C to stop." -ForegroundColor DarkGray
Write-Host ""

# Self-test injection: exercises the full crash -> verify -> verdict path
if ($TestEvent) {
    Write-Host "Injecting test event to verify pipeline..." -ForegroundColor Magenta
    Invoke-CrashHandler -Trigger 'test-injection' -Provider '(synthetic)' -EventId 99999 -Level 'Information' `
                        -Summary 'TEST EVENT: nvlddmkm stopped responding and has successfully recovered (synthetic watchdog test)'
    Write-Host "Test complete." -ForegroundColor Magenta
    if ($RunSeconds -gt 0) { exit 0 }
}

# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
$lastPoll        = (Get-Date).AddSeconds(-2)
$nextHeartbeat   = Get-Date
$hbFailures      = 0
$processingCrash = $false
$started         = [datetime]::Now
$seenIds         = New-Object 'System.Collections.Generic.HashSet[long]'
Trace-Wd 'main loop enter'

try {
    while ($true) {
        $now = Get-Date

        # -- Event polling ------------------
        if (($now - $lastPoll).TotalMilliseconds -ge 1500 -and -not $processingCrash) {
            $newEvents = Get-NewCrashEvents -Since $lastPoll
            $lastPoll  = $now
            if (($newEvents | Measure-Object).Count -gt 0) {
                $processingCrash = $true
                try {
                    foreach ($e in $newEvents) {
                        if ($e.RecordId -and -not $seenIds.Add([long]$e.RecordId)) { continue }
                        Invoke-CrashHandler -Trigger 'event-log' -Provider $e.ProviderName -EventId $e.Id `
                                            -Level ([string]$e.LevelDisplayName) `
                                            -Summary (Format-EventSummary -Event $e)
                    }
                } finally { $processingCrash = $false }
            }
            if ($seenIds.Count -gt 5000) { $seenIds.Clear() }
        }

        # -- Silent-death heartbeat ---------
        if (($now - $nextHeartbeat).TotalSeconds -ge 0 -and -not $processingCrash) {
            $nextHeartbeat = $now.AddSeconds($HbIntervalSeconds)
            $hb = Get-GpuState
            if ($hb.problematic) {
                $hbFailures++
                if ($hbFailures -eq 1) {
                    Write-LogRow @{
                        time_utc      = $now.ToUniversalTime().ToString('o')
                        kind          = 'heartbeat'
                        provider      = '(watchdog)'
                        event_id      = 0
                        level         = ''
                        event_summary = "State degraded: $($hb.detail)"
                        verdict       = "heartbeat failure $hbFailures/$HeartbeatFailCount"
                        detail        = "status=$($hb.pnp_status) code=$($hb.problem_code) displays=$($hb.displays) dwm=$($hb.dwm_alive)"
                    }
                    Write-Host ("[{0}] heartbeat FAIL {1}/{2}: {3}" -f $now.ToString('HH:mm:ss'), $hbFailures, $HeartbeatFailCount, $hb.detail) -ForegroundColor Yellow
                }
                if ($hbFailures -ge $HeartbeatFailCount) {
                    $hbFailures = 0
                    $processingCrash = $true
                    try {
                        Invoke-CrashHandler -Trigger 'silent-death' -Provider '(no event logged)' -EventId 0 -Level '' `
                                            -Summary "No System-log event, but driver state dead for $($HeartbeatFailCount * $HbIntervalSeconds)s: $($hb.detail)"
                    } finally { $processingCrash = $false }
                }
            } else {
                if ($hbFailures -gt 0) {
                    Write-Host ("[{0}] heartbeat recovered: {1}" -f $now.ToString('HH:mm:ss'), $hb.detail) -ForegroundColor DarkGreen
                }
                $hbFailures = 0
            }
        }

        if ($RunSeconds -gt 0 -and (($now - $started).TotalSeconds -ge $RunSeconds)) { break }
        Start-Sleep -Milliseconds 400
    }
}
catch {
    Trace-Wd ('FATAL: ' + $_.Exception.ToString())
    Write-Host ('watchdog crashed: ' + $_.Exception.Message) -ForegroundColor Red
}
finally {
    Trace-Wd 'exiting'
    Write-Host "watchdog stopped." -ForegroundColor DarkGray
}
