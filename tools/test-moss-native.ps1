param([string]$Zig = 'build/moss-tools/zig-x86_64-windows-0.17.0/zig.exe')
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
$oldCache = $env:ZIG_GLOBAL_CACHE_DIR
try {
    $obj = 'build/moss-v81'
    New-Item -ItemType Directory -Force $obj | Out-Null
    $env:ZIG_GLOBAL_CACHE_DIR = (Resolve-Path $obj).Path + '\cache'
    foreach ($test in 'moss_batch','moss_schedule','moss_dispatch','moss_resident','moss_math','moss_qte','moss_attention_online','moss_attention_crop','moss_w5a8','moss_vdec_policy','moss_vlat') {
        $program = "$obj/$($test)_test.exe"
        & $Zig cc -O2 -UNDEBUG -ffp-contract=off -Iengine/src "app/src/test/cpp/$($test)_test.c" -o $program
        if ($LASTEXITCODE) { throw "Build failed for $test" }
        if ($test -eq 'moss_w5a8' -and (Test-Path '模型/OneObsession_MOSS_4step_Q4/engine/weights_b0.f16')) {
            & $program (Resolve-Path '模型/OneObsession_MOSS_4step_Q4/engine/weights_b0.f16').Path
        } else {
            & $program
        }
        if ($LASTEXITCODE) { throw "$test failed with $LASTEXITCODE" }
        Write-Output "PASS $test"
    }
} finally {
    $env:ZIG_GLOBAL_CACHE_DIR = $oldCache
    Pop-Location
}
