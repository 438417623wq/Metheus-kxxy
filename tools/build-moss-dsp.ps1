param(
    [string]$Zig = 'build/moss-tools/zig-x86_64-windows-0.17.0/zig.exe',
    [string]$Ndk = 'build/ndkparts/android-ndk-r28c',
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
$oldCache = $env:ZIG_GLOBAL_CACHE_DIR
try {
    $bin = "$Ndk/toolchains/llvm/prebuilt/windows-x86_64"
    $src = 'app/src/main/dsp'
    $obj = 'build/moss-v81'
    $lib = 'libmoss_skel_v81.so'
    $dest = 'app/src/main/jniLibs/arm64-v8a'
    New-Item -ItemType Directory -Force $obj | Out-Null
    $env:ZIG_GLOBAL_CACHE_DIR = (Resolve-Path $obj).Path + '\cache'
    if ((& $Zig version) -ne '0.17.0') { throw 'Use Zig 0.17.0 (native v81, Clang 22.1.8)' }
    & "$bin/python3/python.exe" tools/stage-moss-dsp.py
    if ($LASTEXITCODE) { throw 'Failed to stage private DSP sources' }
    $flags = @('--target=hexagon-linux-musl','-mcpu=hexagonv81+hvxv81+hvx_length128b+hvx_qfloat',
        '-O2','-G0','-fdata-sections','-ffunction-sections','-fno-zero-initialized-in-bss',
        '-fno-builtin-memcpy','-fno-builtin-memset','-fno-builtin-memmove','-fomit-frame-pointer',
        '-fno-unwind-tables','-fno-asynchronous-unwind-tables','-g0','-fPIC','-fno-sanitize=all',
        '-fno-stack-protector','-fvisibility=hidden','-Iengine/src',"-I$src","-I$obj")
    & $Zig cc @flags -c "$src/moss_skel.c" -o "$obj/moss.o"
    if ($LASTEXITCODE) { throw 'v81 HVX compilation failed' }
    & $Zig cc --target=hexagon-linux-musl -mcpu=hexagonv81 -c engine/src/hmx_words.S -o "$obj/hmx.o"
    if ($LASTEXITCODE) { throw 'v81 HMX assembly failed' }
    & $Zig ld.lld -shared -s -soname $lib --allow-shlib-undefined --no-rosegment --gc-sections "--version-script=$src/moss_skel.map" -z separate-loadable-segments -z norelro -z max-page-size=4096 -z common-page-size=4096 --no-eh-frame-hdr "$obj/moss.o" "$obj/hmx.o" -o "$obj/$lib"
    if ($LASTEXITCODE) { throw 'v81 link failed' }
    $elf = (& "$bin/bin/llvm-readelf.exe" -h -d "$obj/$lib") -join "\n"
    if ($LASTEXITCODE -or $elf -notmatch 'Qualcomm Hexagon' -or $elf -notmatch 'Flags:\s+0x81\b' -or $elf -notmatch '\[libmoss_skel_v81\.so\]') { throw 'Wrong v81 ELF or SONAME' }
    $symbols = & "$bin/bin/llvm-nm.exe" -D --defined-only --format=just-symbols "$obj/$lib"
    $expected = @('moss_skel_handle_invoke','moss_skel_handle_invoke_qaic_version','moss_skel_handle_invoke_uri')
    if ($LASTEXITCODE -or (Compare-Object $symbols $expected)) { throw 'Unexpected v81 public symbols' }
    $abi = & "$bin/bin/llvm-nm.exe" -D --undefined-only --format=just-symbols "$dest/libkengine_skel_v81.so"
    $imports = & "$bin/bin/llvm-nm.exe" -D --undefined-only --format=just-symbols "$obj/$lib"
    $unknown = $imports | Where-Object { $_ -notin $abi }
    if ($LASTEXITCODE -or $unknown) { throw "Unknown v81 imports $unknown" }
    if (!$CheckOnly) { Copy-Item -LiteralPath "$obj/$lib" -Destination "$dest/$lib" }
    Get-FileHash -LiteralPath "$obj/$lib" -Algorithm SHA256
} finally {
    $env:ZIG_GLOBAL_CACHE_DIR = $oldCache
    Pop-Location
}
