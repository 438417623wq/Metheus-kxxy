param([string]$Ndk = 'build/ndkparts/android-ndk-r28c', [switch]$CheckOnly, [switch]$TraceMismatch, [switch]$TraceGroups)
$ErrorActionPreference = 'Stop'
$compiler = (Resolve-Path "$Ndk/toolchains/llvm/prebuilt/windows-x86_64/bin/clang.exe").Path
$out = 'app/src/main/jniLibs/arm64-v8a'
$obj = 'build/moss-core'
if ($TraceGroups) {
    $obj = "$obj/groups"
} elseif ($TraceMismatch) {
    # Keep the diagnostic library separate from both release and CheckOnly builds.
    $obj = "$obj/trace"
}
$src = 'app/src/main/cpp'
New-Item -ItemType Directory -Force $out,$obj | Out-Null
$targetArg = '--target=aarch64-none-linux-android31'
& $compiler $targetArg -shared -nostdlib '-Wl,-soname,libcdsprpc.so' "$src/moss_link_stub.c" -o "$obj/libcdsprpc.so"
if ($LASTEXITCODE) { throw 'MOSS link stub failed' }
$flags = @($targetArg, '-DANDROID','-DNDEBUG','-O3','-fPIC','-shared','-fvisibility=hidden','-Iengine/src',
    '-ffunction-sections','-fdata-sections','-fstack-protector-strong','-D_FORTIFY_SOURCE=2',
    '-Wl,--gc-sections,-z,max-page-size=16384,-z,defs,-soname,libmosscore.so',"-Wl,--version-script=$src/moss_core.map",'-s')
if ($TraceMismatch -or $TraceGroups) { $flags += '-DMOSS_TRACE_MISMATCH' }
if ($TraceGroups) { $flags += @('-DMOSS_TRACE_GROUPS','-lz') }
& $compiler @flags "$src/moss_core.c" engine/src/kipc_stub.c "-L$obj" -lcdsprpc -llog -latomic -lm -ldl -o "$obj/libmosscore.so"
if ($LASTEXITCODE) { throw 'MOSS core build failed' }
if (!$CheckOnly -and !$TraceMismatch -and !$TraceGroups) { Copy-Item -LiteralPath "$obj/libmosscore.so" -Destination "$out/libmosscore.so" }
