param([string]$Ndk = 'build/ndkparts/android-ndk-r28c')
$ErrorActionPreference = 'Stop'
$compiler = (Resolve-Path "$Ndk/toolchains/llvm/prebuilt/windows-x86_64/bin/clang.exe").Path
$out = 'app/src/main/jniLibs/arm64-v8a'
$obj = 'build/moss-qte'
$src = 'app/src/main/cpp'
New-Item -ItemType Directory -Force $out,$obj | Out-Null
$targetArg = '--target=aarch64-none-linux-android31'
& $compiler $targetArg -shared -nostdlib '-Wl,-soname,libcdsprpc.so' "$src/moss_link_stub.c" -o "$obj/libcdsprpc.so"
if ($LASTEXITCODE) { throw 'MOSS QTE link stub failed' }
$flags = @($targetArg, '-DANDROID','-DNDEBUG','-O3','-fPIC','-shared','-fvisibility=hidden','-Iengine/src',
    '-ffunction-sections','-fdata-sections','-fstack-protector-strong','-D_FORTIFY_SOURCE=2',
    '-Wl,--gc-sections,-z,max-page-size=16384,-z,defs,-soname,libmossqte.so',"-Wl,--version-script=$src/moss_qte.map",'-s')
& $compiler @flags "$src/moss_qte.c" engine/src/kipc_stub.c "-L$obj" -lcdsprpc -llog -latomic -lm -ldl -o "$obj/libmossqte.so"
if ($LASTEXITCODE) { throw 'MOSS QTE build failed' }
Copy-Item -LiteralPath "$obj/libmossqte.so" -Destination "$out/libmossqte.so"
