param(
    [string]$Apk = 'app/build/outputs/apk/github/release/app-github-release.apk',
    [string]$BuildTools = "$env:LOCALAPPDATA/Android/Sdk/build-tools/35.0.0",
    [string]$Stable = 'Metheus-kxxy-0.19.3-moss-release.apk'
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
function Get-MossSigner([string]$File) {
    $report = & "$BuildTools/apksigner.bat" verify --verbose --print-certs $File
    if ($LASTEXITCODE) { throw "APK signature failed for $File" }
    $cert = @($report | Where-Object { $_ -match '^Signer #\d+ certificate SHA-256 digest: [0-9a-f]{64}$' })
    if ($cert.Count -ne 1) { throw 'Expected one signing certificate' }
    return ($cert[0] -split ' ')[-1]
}
function Get-MossLibraryHashes([string]$File) {
    $zip = [IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $File).Path)
    $result = @{}
    try {
        foreach ($e in $zip.Entries) {
            if ($e.FullName -notmatch '^lib/arm64-v8a/(.+\.so)$') { continue }
            $name = $e.Name
            if ($result.ContainsKey($name)) { throw "Duplicate native library $name" }
            $s = $e.Open()
            try { $result[$name] = (Get-FileHash -InputStream $s -Algorithm SHA256).Hash }
            finally { $s.Dispose() }
        }
    } finally { $zip.Dispose() }
    return $result
}
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $expected = '5827AC9DA071D033159F1FB01AC59C6412BC63E221433C646263C2EBF47AFD7E'
    if ((Get-FileHash -LiteralPath $Stable).Hash -ne $expected) { throw 'Stable reference APK changed' }
    $signer = Get-MossSigner $Apk
    if ($signer -ne (Get-MossSigner $Stable)) { throw 'Signing certificate mismatch' }
    $meta = & "$BuildTools/aapt2.exe" dump badging $Apk
    if ($LASTEXITCODE -or $meta[0] -notlike "package: name='dev.kroma.open.kxxy' versionCode='1906' versionName='0.19.6'*" -or
        $meta -contains 'application-debuggable' -or $meta -notcontains "native-code: 'arm64-v8a'") { throw 'Wrong package, build type, version or ABI' }
    & "$BuildTools/zipalign.exe" -c -P 16 4 $Apk
    if ($LASTEXITCODE) { throw 'APK alignment failed' }
    $base = Get-MossLibraryHashes $Stable
    $test = Get-MossLibraryHashes $Apk
    if ($test.ContainsKey('libcdsprpc.so')) { throw 'Do not package the link stub' }
    foreach ($name in $base.Keys) {
        if ($name -notlike 'libmoss*' -and $base[$name] -ne $test[$name]) { throw "Changed stock library $name" }
    }
    foreach ($name in $test.Keys) {
        if (!$base.ContainsKey($name) -and $name -ne 'libmoss_skel_v81.so') { throw "Unexpected library $name" }
    }
    foreach ($name in 'libkengine.so','libkengine_skel_v81.so','libmosscore.so','libmossbridge.so','libmossqte.so','libmoss_skel_v81.so') {
        $local = (Get-FileHash -LiteralPath "app/src/main/jniLibs/arm64-v8a/$name").Hash
        if ($local -ne $test[$name]) { throw "APK does not contain the local $name" }
        Write-Output "$name $local"
    }
    Write-Output "Signer SHA256 $signer"
    Write-Output ("APK SHA256 " + (Get-FileHash -LiteralPath $Apk).Hash)
    Write-Output 'PASS dev.kroma.open.kxxy release 0.19.6 (1906) arm64-v8a'
} finally { Pop-Location }
