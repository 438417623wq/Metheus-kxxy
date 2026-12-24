# Build the arm64 local-chat workers and package the accelerator plugins.
param(
    [string]$Ndk = 'build/ndkparts/android-ndk-r28c',
    [string]$Source = 'build/llama.cpp-b13559',
    [string]$Build = 'build/chat-arm',
    [string]$FastBuild = 'build/chat-arm-fast'
)
$ErrorActionPreference = 'Stop'

$Ndk = (Resolve-Path $Ndk).Path
$Source = (Resolve-Path $Source).Path
$toolchain = (Resolve-Path "$Ndk/toolchains/llvm/prebuilt/windows-x86_64").Path
$cmake = (Resolve-Path 'build/cmake-3.31.6-windows-x86_64/bin/cmake.exe').Path
$ninja = (Resolve-Path 'build/ninja.exe').Path
$clang = "$toolchain/bin/clang++.exe"
$sysroot = "$toolchain/sysroot"

function Build-Llama([string]$Dir, [string]$Arch) {
    New-Item -ItemType Directory -Force $Dir | Out-Null
    $configure = @(
        '-S', $Source, '-B', $Dir, '-G', 'Ninja',
        "-DCMAKE_MAKE_PROGRAM=$ninja",
        "-DCMAKE_TOOLCHAIN_FILE=$Ndk/build/cmake/android.toolchain.cmake",
        '-DANDROID_ABI=arm64-v8a', '-DANDROID_PLATFORM=android-31', '-DANDROID_STL=c++_static',
        '-DCMAKE_BUILD_TYPE=Release', '-DBUILD_SHARED_LIBS=OFF',
        '-DGGML_CPU=ON', "-DGGML_CPU_ARM_ARCH=$Arch", '-DGGML_CPU_REPACK=ON',
        '-DGGML_OPENMP=OFF', '-DGGML_NATIVE=OFF', '-DGGML_ACCELERATE=OFF',
        '-DGGML_BUILD_TESTS=OFF', '-DGGML_BUILD_EXAMPLES=OFF',
        '-DLLAMA_BUILD_COMMON=OFF', '-DLLAMA_BUILD_TOOLS=OFF', '-DLLAMA_BUILD_SERVER=OFF',
        '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF'
    )
    & $cmake @configure
    if ($LASTEXITCODE) { throw "llama.cpp configure failed: $Dir" }
    & $cmake --build $Dir --config Release --target llama
    if ($LASTEXITCODE) { throw "llama.cpp build failed: $Dir" }
}

function Link-Worker([string]$Dir, [string]$Arch, [string]$Output) {
    $flags = @(
        '--target=aarch64-none-linux-android31', "--sysroot=$sysroot", '-std=c++17', "-march=$Arch",
        '-O3', '-DNDEBUG', '-fstack-protector-strong', '-D_FORTIFY_SOURCE=2', '-static-libstdc++',
        '-Wl,--gc-sections,-z,max-page-size=16384', '-s', "-I$Source/include", "-I$Source/ggml/include",
        'app/src/main/cpp/chat_worker.cpp', "$Dir/src/libllama.a", "$Dir/ggml/src/libggml.a",
        "$Dir/ggml/src/libggml-cpu.a", "$Dir/ggml/src/libggml-base.a",
        '-lm', '-ldl', '-pthread', '-latomic', '-o', $Output
    )
    & $clang @flags
    if ($LASTEXITCODE) { throw "chat worker link failed: $Output" }
}

Build-Llama $Build 'armv8-a'
Build-Llama $FastBuild 'armv8.2-a+dotprod+i8mm+fp16'
$generic = Join-Path $Build 'bin/chat-worker'
$fast = Join-Path $FastBuild 'bin/chat-worker'
New-Item -ItemType Directory -Force "$Build/bin", "$FastBuild/bin", 'app/src/main/jniLibs/arm64-v8a' | Out-Null
Link-Worker $Build 'armv8-a' $generic
Link-Worker $FastBuild 'armv8.2-a+dotprod+i8mm+fp16' $fast
Copy-Item -LiteralPath $generic -Destination 'app/src/main/jniLibs/arm64-v8a/libchatcompletion.so' -Force
Copy-Item -LiteralPath $fast -Destination 'app/src/main/jniLibs/arm64-v8a/libchatcompletion-fast.so' -Force

# Only load accelerator plugins on demand. Give their b13559 base a private
# SONAME (same length) so the image engine keeps its own ggml ABI.
$archive = 'build/snap13559.tar.gz'
if (!(Test-Path $archive)) {
    Invoke-WebRequest 'https://github.com/ggml-org/llama.cpp/releases/download/b13559/llama-b13559-bin-android-arm64-snapdragon.tar.gz' -OutFile $archive
}
if ((Get-FileHash $archive).Hash -ne '463926981ff378a8d9fb5470d3729c0c4a33a35cf54929397dfc6b892cfdfcc4') { throw 'Invalid Snapdragon archive' }
$dest = 'app/src/main/jniLibs/arm64-v8a'
$srcLib = 'build/snap/llama-b13559/lib'
New-Item -ItemType Directory -Force build/snap,app/src/main/assets/licenses | Out-Null
tar -xf $archive -C build/snap
if ($LASTEXITCODE) { throw 'Unable to unpack plugins' }
$latin = [Text.Encoding]::GetEncoding(28591)
foreach ($part in 'base','hexagon','opencl') {
    $from = "libggml-$part.so"
    $to = Join-Path $dest ($from.Replace('libggml-base.so','libchat-base.so'))
    & "$toolchain/bin/llvm-strip.exe" --strip-debug -o $to "$srcLib/$from"
    if ($LASTEXITCODE) { throw 'Strip failed' }
    $elf = $latin.GetString([IO.File]::ReadAllBytes($to))
    if (!$elf.Contains('libggml-base.so')) { throw 'Unexpected dependency' }
    [IO.File]::WriteAllBytes($to,$latin.GetBytes($elf.Replace('libggml-base.so','libchat-base.so')))
}
Copy-Item "$srcLib/libggml-htp-*.so","$srcLib/libadreno-opencl-kernels.so" -Destination $dest -Force
Copy-Item "$srcLib/LICENSE-adreno-opencl-kernels.txt" -Destination app/src/main/assets/licenses -Force
Copy-Item "$Source/LICENSE" -Destination app/src/main/assets/licenses/llama.cpp.txt -Force
