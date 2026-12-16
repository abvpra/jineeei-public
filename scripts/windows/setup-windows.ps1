<#
.SYNOPSIS
  Turns a Windows 10/11 PC into the Project Jineeei server (WSL2 + Ubuntu 24.04 + systemd).

.DESCRIPTION
  Safe to re-run: every step checks before it changes anything. Steps:
    1. Install WSL2 (asks for a reboot the first time, then re-run the script)
    2. Install Ubuntu 24.04
    3. .wslconfig: memory cap, never idle-stop the VM
    4. Enable systemd inside Ubuntu
    5. Run scripts/setup_server.sh inside Ubuntu (Docker, TimescaleDB, Grafana, timers)
    6. Point nightly backups at a Windows folder (OneDrive if present, so they leave the PC)
    7. Scheduled task that keeps WSL running from logon (or boot, with -RunAtStartup)
    8. No sleep on AC power; Windows Update restarts kept outside job hours

.PARAMETER RepoUrl
  SSH URL of the private GitHub repo, e.g. git@github.com:you/jineeei.git

.EXAMPLE
  # From an elevated PowerShell, in the folder where the repo was extracted:
  Set-ExecutionPolicy -Scope Process Bypass
  .\scripts\windows\setup-windows.ps1 -RepoUrl git@github.com:you/jineeei.git
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)] [string] $RepoUrl,
    [string] $Distro = "Ubuntu-24.04",
    [string] $WslMemory = "16GB",
    [string] $WslSwap = "8GB",
    [string] $BackupDir = "",
    [switch] $RunAtStartup,      # keep WSL alive from boot, even before you log in (asks for your password)
    [switch] $SkipPowerSettings
)

$ErrorActionPreference = "Stop"
$env:WSL_UTF8 = "1"   # make wsl.exe print UTF-8 instead of UTF-16
$TaskName = "Jineeei WSL keep-alive"

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Info($msg) { Write-Host "    $msg" }
function Warn($msg) { Write-Host "    $msg" -ForegroundColor Yellow }

# Notes on calling wsl.exe from PowerShell:
#  * always --exec: with plain "--" WSL re-joins the arguments into a shell string and
#    mangles quoting and backslashes (Windows paths)
#  * stderr is never redirected while ErrorActionPreference=Stop, because Windows
#    PowerShell 5.1 turns redirected native stderr into terminating errors
function Invoke-Wsl {   # run a bash command as root, streaming output; throw on failure
    param([string] $Command)
    & wsl.exe -d $Distro -u root --exec bash -lc $Command
    if ($LASTEXITCODE -ne 0) { throw "WSL command failed ($LASTEXITCODE): $Command" }
}
function Get-WslOutput {   # run a program as root, return trimmed stdout ('' on failure)
    $ErrorActionPreference = "Continue"
    $out = & wsl.exe -d $Distro -u root --exec @args 2>&1 | Where-Object { $_ -is [string] }
    if ($LASTEXITCODE -ne 0) { return "" }
    return (($out -join "`n") -replace "`0", "").Trim()
}
function Test-Native {   # run a Windows program quietly, return $true if exit code 0
    param([string] $Exe, [string[]] $Arguments)
    $ErrorActionPreference = "Continue"
    & $Exe @Arguments 2>&1 | Out-Null
    return ($LASTEXITCODE -eq 0)
}

# ------------------------------------------------------------------ 0. preflight
$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw "Run this from an elevated PowerShell (right-click > Run as administrator)."
}
$build = [Environment]::OSVersion.Version.Build
if ($build -lt 19044) { throw "Windows build $build is too old for WSL2 with systemd. Update Windows first." }
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not (Test-Path (Join-Path $RepoRoot "scripts\setup_server.sh"))) {
    throw "Run this script from inside the extracted jineeei repo (scripts\windows\setup-windows.ps1)."
}

# ------------------------------------------------------------------ 1. WSL
Step "WSL2"
if (-not (Test-Native "wsl.exe" @("--status"))) {
    Info "Installing WSL (no distribution yet)..."
    & wsl.exe --install --no-distribution
    Warn "WSL installed. REBOOT, then run this script again with the same arguments."
    exit 0
}
& wsl.exe --update | Out-Null
& wsl.exe --set-default-version 2 | Out-Null
Info "WSL is installed and up to date."

# ------------------------------------------------------------------ 2. Ubuntu
Step "Ubuntu ($Distro)"
$installed = (& wsl.exe -l -q) -replace "`0", "" | ForEach-Object { $_.Trim() } | Where-Object { $_ }
if ($installed -notcontains $Distro) {
    Info "Installing $Distro..."
    & wsl.exe --install -d $Distro --no-launch
}
if (-not (Test-Native "wsl.exe" @("-d", $Distro, "-u", "root", "--exec", "true"))) {
    Warn "Ubuntu needs a first launch: open '$Distro' from the Start menu, create a Linux user,"
    Warn "type 'exit', then run this script again."
    exit 0
}
Info "$Distro is ready."

# ------------------------------------------------------------------ 3. .wslconfig
Step ".wslconfig (memory cap, never idle-stop)"
$wslConfig = Join-Path $env:USERPROFILE ".wslconfig"
$desired = @"
# Managed by Project Jineeei setup-windows.ps1
[wsl2]
memory=$WslMemory
swap=$WslSwap
vmIdleTimeout=-1

[general]
instanceIdleTimeout=-1
"@
if (Test-Path $wslConfig) {
    $current = Get-Content $wslConfig -Raw
    if ($current -notmatch "Managed by Project Jineeei") {
        Copy-Item $wslConfig "$wslConfig.bak-$(Get-Date -Format yyyyMMddHHmmss)"
        Warn "Existing .wslconfig backed up next to it; replacing. Merge back any custom settings you need."
    }
}
Set-Content -Path $wslConfig -Value $desired -Encoding ASCII
Info "Wrote $wslConfig (WSL gets $WslMemory of your RAM and $WslSwap of swap)."

# ------------------------------------------------------------------ 4. systemd
Step "systemd inside Ubuntu"
$hasSystemd = Get-WslOutput bash -c "grep -Eq '^\s*systemd\s*=\s*true' /etc/wsl.conf && echo yes"
if ($hasSystemd -ne "yes") {
    Invoke-Wsl @'
touch /etc/wsl.conf
if grep -q '^\[boot\]' /etc/wsl.conf; then
  sed -i '/^\[boot\]/a systemd=true' /etc/wsl.conf
else
  printf '\n[boot]\nsystemd=true\n' >> /etc/wsl.conf
fi
'@
    Info "Enabled. Restarting WSL..."
}
& wsl.exe --shutdown
Start-Sleep -Seconds 10
$pid1 = Get-WslOutput ps -p 1 -o comm=
if ($pid1 -ne "systemd") { throw "systemd is not PID 1 inside $Distro (got '$pid1'). Run 'wsl --update' and retry." }
Info "systemd is running."

# ------------------------------------------------------------------ 5. server setup inside WSL
Step "Jineeei server setup inside Ubuntu"
$setupPath = Get-WslOutput wslpath -a ($RepoRoot + "\scripts\setup_server.sh")
$backupCfg = Get-WslOutput wslpath -a ($RepoRoot + "\scripts\windows\configure_backup.sh")
if (-not $setupPath) { throw "Could not translate the repo path into WSL." }
$alreadySetUp = Get-WslOutput bash -c "test -x /opt/jineeei/.venv/bin/jineeei && echo yes"
if ($alreadySetUp -eq "yes") {
    Info "Already set up; applying updates instead."
    Invoke-Wsl "bash /opt/jineeei/scripts/update.sh"
} else {
    Info "This step is interactive: it shows a deploy key to add on GitHub."
    # sed strips Windows line endings in case git converted the script to CRLF.
    Invoke-Wsl "sed 's/\r$//' '$setupPath' > /tmp/setup_server.sh && bash /tmp/setup_server.sh '$RepoUrl'"
}

# ------------------------------------------------------------------ 6. backups to a Windows folder
Step "Nightly backups"
if (-not $BackupDir) {
    if ($env:OneDrive -and (Test-Path $env:OneDrive)) { $BackupDir = Join-Path $env:OneDrive "jineeei-backups" }
    else { $BackupDir = Join-Path $env:USERPROFILE "jineeei-backups" }
}
New-Item -ItemType Directory -Force -Path $BackupDir | Out-Null
# Dumps are written inside Linux first, then copied here by root (Windows drives aren't
# writable by the jineeei service user). The path is passed via WSLENV to avoid quoting issues.
$env:JINEEEI_BACKUP = $BackupDir
$env:WSLENV = (@($env:WSLENV, "JINEEEI_BACKUP/p") | Where-Object { $_ }) -join ":"
Invoke-Wsl "sed 's/\r$//' '$backupCfg' | bash"
Info "Backups go to $BackupDir every night at 23:30 IST (14 days kept)."
if ($BackupDir -notlike "*OneDrive*") { Warn "Not a OneDrive folder: backups stay on this PC. Pass -BackupDir to a synced folder for off-site copies." }

# ------------------------------------------------------------------ 7. keep-alive task
Step "Scheduled task: $TaskName"
$action = New-ScheduledTaskAction -Execute "$env:SystemRoot\System32\conhost.exe" `
    -Argument "--headless $env:SystemRoot\System32\wsl.exe -d $Distro -u root --exec /usr/bin/sleep infinity"
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) `
    -StartWhenAvailable -MultipleInstances IgnoreNew
$me = "$env:USERDOMAIN\$env:USERNAME"
if ($RunAtStartup) {
    $trigger = New-ScheduledTaskTrigger -AtStartup
    $cred = Get-Credential -UserName $me -Message "Windows password, so WSL can start at boot before you log in"
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
        -User $cred.UserName -Password $cred.GetNetworkCredential().Password -RunLevel Limited -Force | Out-Null
    Info "WSL starts at boot. Your password is stored by Task Scheduler; re-run this script if you change it."
} else {
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $me
    $principalTask = New-ScheduledTaskPrincipal -UserId $me -LogonType Interactive -RunLevel Limited
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
        -Principal $principalTask -Force | Out-Null
    Info "WSL starts when you log in. Lock the PC (Win+L) instead of signing out."
}
Start-ScheduledTask -TaskName $TaskName

# ------------------------------------------------------------------ 8. power + Windows Update
if (-not $SkipPowerSettings) {
    Step "Power and Windows Update"
    & powercfg /change standby-timeout-ac 0
    & powercfg /change hibernate-timeout-ac 0
    Info "Never sleep/hibernate on AC power (screen can still turn off)."

    # Active hours 06:00-24:00 cover the 07:30, 19:30 and 22:30 IST jobs and the 23:30 backup.
    $ux = "HKLM:\SOFTWARE\Microsoft\WindowsUpdate\UX\Settings"
    New-Item -Path $ux -Force | Out-Null
    Set-ItemProperty -Path $ux -Name SmartActiveHoursState -Value 0 -Type DWord
    Set-ItemProperty -Path $ux -Name ActiveHoursStart -Value 6 -Type DWord
    Set-ItemProperty -Path $ux -Name ActiveHoursEnd -Value 0 -Type DWord
    # Never auto-restart for updates while someone is signed in (the PC stays signed in).
    $au = "HKLM:\SOFTWARE\Policies\Microsoft\Windows\WindowsUpdate\AU"
    New-Item -Path $au -Force | Out-Null
    Set-ItemProperty -Path $au -Name NoAutoRebootWithLoggedOnUsers -Value 1 -Type DWord
    Info "Update restarts kept to 00:00-06:00 and never while you're signed in. Restart manually after updates."
}

# ------------------------------------------------------------------ done
Step "Check"
Invoke-Wsl "systemctl list-timers 'jineeei-*' --no-pager"
$gpw = Get-WslOutput bash -c "grep '^GRAFANA_ADMIN_PASSWORD=' /opt/jineeei/.env | cut -d= -f2"

Write-Host @"

Done.
  Dashboard    http://localhost:8080   (open in any Windows browser)
  Grafana      http://localhost:3000   user: admin   password: $gpw   (optional)
  Edit config  wsl -d $Distro -u root -- nano /opt/jineeei/.env   (Alpaca, Telegram, healthchecks.io)
  Run a job    wsl -d $Distro -u jineeei --exec /opt/jineeei/.venv/bin/jineeei daily-in
  Logs         wsl -d $Distro -u root -- journalctl -u jineeei-in -n 50
  Update code  wsl -d $Distro -u root -- bash /opt/jineeei/scripts/update.sh
  Backfill     wsl -d $Distro -u jineeei --exec /opt/jineeei/.venv/bin/jineeei nse-eod --from 2021-01-01
  Test backup  wsl -d $Distro -u root -- systemctl start jineeei-backup

Keep the PC plugged in and connected. Missed runs catch up automatically after it comes back.
"@ -ForegroundColor Green
