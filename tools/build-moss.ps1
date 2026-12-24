# Optional arm64 host kernels. Never rebuild or overwrite Kengine/DSP.
param([string]$Ndk = 'build/ndkparts/android-ndk-r28c')
$ErrorActionPreference = 'Stop'
$compiler = (Resolve-Path "$Ndk/toolchains/llvm/prebuilt/windows-x86_64/bin/clang.exe").Path
$out = 'app/src/main/jniLibs/arm64-v8a'
New-Item -ItemType Directory -Force $out | Out-Null
$flags = @('--target=aarch64-none-linux-android31', '-std=c11', '-O3', '-fPIC', '-shared', '-fvisibility=hidden',
    '-fno-fast-math', '-ffp-contract=off', '-fno-math-errno', '-fstack-protector-strong', '-D_FORTIFY_SOURCE=2',
    '-Wl,-z,max-page-size=16384,-z,defs,-soname,libmossbridge.so', '-Wall', '-Werror')
& $compiler @flags app/src/main/cpp/moss_bridge.c -lm -o "$out/libmossbridge.so"
if ($LASTEXITCODE) { throw 'MOSS host kernel build failed' }
