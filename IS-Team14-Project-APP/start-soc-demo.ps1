param(
    [ValidateSet("real")]
    [string]$Detector = "real",
    [string]$Upstream
)

$pythonPath = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) {
    throw 'The APP virtual environment is missing. Install the APP requirements in .venv first.'
}

Push-Location -LiteralPath $PSScriptRoot
try {
    $launchArguments = @('-B', '-m', 'soc_demo.run_local')
    if ($Upstream) { $launchArguments += @('--upstream', $Upstream) }
    & $pythonPath @launchArguments
    $socExitCode = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $socExitCode
