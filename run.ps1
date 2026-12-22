[CmdletBinding()]
param(
    [ValidateRange(1, [int]::MaxValue)]
    [int]$Jobs = 1
)

$ErrorActionPreference = 'Stop'

Push-Location -LiteralPath $PSScriptRoot
try {
    & cmake --preset msvc-debug
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }

    & cmake --build build-msvc-debug --config Debug --parallel $Jobs -- /nodeReuse:false
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }

    $executable = Join-Path $PSScriptRoot 'build-msvc-debug\Debug\vulkan-starter-app.exe'
    $application = Start-Process -FilePath $executable -WorkingDirectory $PSScriptRoot -Wait -PassThru
    exit $application.ExitCode
} finally {
    Pop-Location
}
