param(
    [Parameter(Mandatory)][string]$Device,
    [Parameter(Mandatory)][ValidatePattern('^/data/local/tmp/[a-zA-Z0-9_-]+$')][string]$Remote,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Dir,
    [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Name,
    [ValidatePattern('^(orange|red|white|black)( (orange|red|white|black))*$')]
    [string]$Cases='orange white black red red',
    [ValidateSet('exact','tea','coarse','turbo4')][string]$Flow='exact',
    [string]$Out='build/moss-core/q4-512/release-speed',
    [string]$Adb='E:/android-sdk/platform-tools/adb.exe',
    [switch]$Pixels
)
# Use a fresh remote subdirectory per build. Push the staged directory from
# build.ps1 -Speed there and set *.so, *.apk, *.dex read-only before starting.
# Only modes saved by that build are read on the next isolated process launch.
$ErrorActionPreference='Stop'
New-Item -Type Directory -Force "$Out/runs" | Out-Null
$dest="$Out/runs/$Name.log"
if (Test-Path -LiteralPath $dest) { throw "Existing result $dest" }
$r="$Remote/$Dir"
$state=& $Adb -s $Device shell "getprop ro.product.model; grep MemAvailable /proc/meminfo; ps -A -o PID,RSS,NAME | grep -E 'kroma|app_process'; dumpsys battery | grep -E 'temperature|level:'; dumpsys thermalservice | grep 'Thermal Status'; cd $r && sha256sum -c hashes && test ! -e $Remote/$Name.log && test ! -e $Remote/$Name.finished"
$failed=$LASTEXITCODE
$state | Select-Object -First 6
if ($failed -or $state[0] -ne '25102RKBEC' -or ($state -match 'kroma|app_process') -or
    $state[1] -notmatch '^MemAvailable:\s+(\d+)' -or [long]$Matches[1] -lt 4480000 -or
    !($state -match 'temperature:') -or [int](($state -match 'temperature:') -replace '\D','')[0] -ge 399 -or
    !($state -match 'Thermal Status: 0$')) { throw 'Check device, memory, temperature, files and existing processes' }
$extra=if ($Pixels) {'SAVE_PIXELS=1'} else {''}
$run="cd $r && export LD_LIBRARY_PATH=$r ADSP_LIBRARY_PATH=$r CLASSPATH=$r/classes.dex:$r/app.apk FLOW=$Flow $extra && app_process -Djava.library.path=$r /system/bin dev.kroma.open.SpeedBench $Cases > $Remote/$Name.log 2>&1; echo done > $Remote/$Name.finished"
& $Adb -s $Device shell "cd $Remote && nohup setsid sh -c '$run' </dev/null >/dev/null 2>&1 &"
for ($j=0; $j -lt 90; $j++) {
    Start-Sleep -Seconds 2
    $complete=& $Adb -s $Device shell "test -f $Remote/$Name.finished && echo OK"
    if ($complete -eq 'OK') { break }
}
if ($complete -ne 'OK') { throw "Check $Remote/$Name.finished before retrying" }
& $Adb -s $Device pull "$Remote/$Name.log" $dest
if ($LASTEXITCODE -or ((& $Adb -s $Device shell "sha256sum $Remote/$Name.log") -split ' ')[0] -ne (Get-FileHash $dest).Hash -or
    (Get-Content $dest -Tail 1) -ne 'DONE') { throw "Check $Remote/$Name.log and $dest" }
(Select-String -Path $dest -Pattern '^ART |^CACHE |^RUN |status=-|acquire K2').Line
