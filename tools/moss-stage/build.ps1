# Run from the repository root after :app:assembleGithubRelease. No APK or jniLibs writes.
param([string]$Sdk = 'E:/android-sdk', [string]$BuildTools = '35.0.0',
      [string]$Out = 'build/moss-core/q4-512/stage-check/probe', [switch]$Speed)
$ErrorActionPreference = 'Stop'
$android = "$Sdk/platforms/android-35/android.jar"
$cache = if ($env:GRADLE_USER_HOME) { $env:GRADLE_USER_HOME } else { "$HOME/.gradle" }
function Get-GradleJar($group, $name, $ver) {
    $path = "$cache/caches/modules-2/files-2.1/$group/$name/$ver"
    $jar = Get-ChildItem $path -Recurse -Filter "$name-$ver.jar" -File | Select-Object -First 1
    if (!$jar) { throw "Missing $name-$ver.jar under $path" }
    $jar.FullName
}
$stdlib = Get-GradleJar org.jetbrains.kotlin kotlin-stdlib 2.3.21
$classes = (Resolve-Path 'app/build/tmp/kotlin-classes/githubRelease').Path
$java = (Resolve-Path 'app/build/intermediates/javac/githubRelease/compileGithubReleaseJavaWithJavac/classes').Path
$apk = (Resolve-Path 'app/build/outputs/apk/github/release/app-github-release.apk').Path
if (Get-ChildItem "$Out/staged" -File -ErrorAction SilentlyContinue) { throw "Choose a fresh -Out to preserve $Out/staged" }
New-Item -ItemType Directory -Force "$Out/classes","$Out/staged" | Out-Null

if ($Speed) {
    # No modified app classes in the release timing probe.
    & javac -encoding UTF-8 --release 11 -cp "$android;$stdlib;$classes;$java" `
        -d "$Out/classes" "$PSScriptRoot/SpeedBench.java"
    if ($LASTEXITCODE) { throw 'Speed probe compilation failed' }
} else {
    $compiler = @(
        Get-GradleJar org.jetbrains.kotlin kotlin-compiler-embeddable 2.3.0
        Get-GradleJar org.jetbrains.kotlin kotlin-script-runtime 2.3.0
        Get-GradleJar org.jetbrains.kotlin kotlin-reflect 1.6.10
        Get-GradleJar org.jetbrains.kotlinx kotlinx-coroutines-core-jvm 1.8.0
        Get-GradleJar org.jetbrains annotations '13.0'
        $stdlib
    ) -join ';'
    # Only this copy precedes the APK on the probe's class path. Fail on changed anchors.
    $source = Get-Content 'app/src/main/java/dev/kroma/open/MossGen.kt' -Raw -Encoding UTF8
    function Add-StageTrace($anchor, $call) {
        if ([regex]::Matches($script:source, [regex]::Escape($anchor)).Count -ne 1) { throw "Expected one $anchor" }
        $script:source = $script:source.Replace($anchor, "StageBench.$call`n$anchor")
    }
    Add-StageTrace 'val ntxt = if (useCfg)' 'trace("refiner", txt)'
    Add-StageTrace 'val mods = if (fast)' 'trace("input", x)'
    Add-StageTrace 'val blocksStart =' 'sequence("blocks_in", seq, n + t)'
    Add-StageTrace 'val headStart =' 'sequence("blocks_out", seq, n + t)'
    Add-StageTrace 'if (useTea && !skippedStep)' 'trace("velocity", v)'
    Add-StageTrace 'fs.step(x, den, i)' 'trace("den_before_sampler", den)'
    Add-StageTrace 'if (eng?.core != null && x.any' 'trace("x_after_sampler", x)'
    $source | Set-Content "$Out/MossGen.kt" -Encoding UTF8
    # D8 from build-tools 35 writes Kotlin metadata through 2.0.
    & java -cp $compiler org.jetbrains.kotlin.cli.jvm.K2JVMCompiler -language-version 2.0 -no-stdlib -no-reflect -jvm-target 17 `
        -module-name app_githubRelease "-Xfriend-paths=$classes" -classpath "$classes;$java;$android;$stdlib" `
        -d "$Out/classes" "$Out/MossGen.kt" "$PSScriptRoot/StageBench.kt"
    if ($LASTEXITCODE) { throw 'Kotlin probe compilation failed' }
}
$files = (Get-ChildItem "$Out/classes" -Recurse -Filter '*.class').FullName
& "$Sdk/build-tools/$BuildTools/d8.bat" --min-api 31 --lib $android --classpath $stdlib --classpath $classes `
    --output "$Out/staged" $files
if ($LASTEXITCODE) { throw 'Probe dex failed' }
Copy-Item $apk "$Out/staged/app.apk"
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [IO.Compression.ZipFile]::OpenRead($apk)
try {
    foreach ($name in 'kblock','kengine','kengine_skel_v81','moss_skel_v81','mossbridge','mosscore','mossqte') {
        $entry = $zip.GetEntry("lib/arm64-v8a/lib$name.so")
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, "$Out/staged/lib$name.so")
    }
} finally { $zip.Dispose() }
Get-ChildItem "$Out/staged" -File | ForEach-Object {
    (Get-FileHash $_.FullName).Hash.ToLower() + '  ' + $_.Name
} | Set-Content "$Out/staged/hashes" -Encoding ascii
