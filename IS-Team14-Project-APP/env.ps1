# Load from the app directory: . .\env.ps1
$env:GATEWAY_UPSTREAM = 'http://127.0.0.1:9000'
$env:GATEWAY_ALLOWED_HOSTS = 'localhost,127.0.0.1,[::1]'
$env:GATEWAY_MODE = 'observe'
$env:MODEL_FAILURE_POLICY = 'closed'
$env:TRAINING_REPO = Split-Path -Parent $PSScriptRoot
# Enable detection once the files from the README have been extracted.
$checkpointDir = Join-Path $PSScriptRoot 'artifacts\secbert-frozen'
$probeBankDir = Join-Path $PSScriptRoot 'artifacts\secbert-concepts\bank'
$checkpointFiles = 'metadata.json', 'model.pt', 'embedding_head.pt', 'backbone_config\config.json', 'tokenizer\tokenizer.json', 'tokenizer\tokenizer_config.json'
$missingCheckpointFiles = $checkpointFiles | Where-Object {
    -not (Test-Path -LiteralPath (Join-Path $checkpointDir $_) -PathType Leaf)
}
$env:SECBERT_CHECKPOINT = if (-not $missingCheckpointFiles) { $checkpointDir } else { '' }
$env:SECBERT_PROBE_BANK = if ($env:SECBERT_CHECKPOINT -and
    (Test-Path -LiteralPath (Join-Path $probeBankDir 'concept_bank.npz') -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $probeBankDir 'probe_report.json') -PathType Leaf)) {
    $probeBankDir
} else { '' }
$env:SECBERT_DEVICE = 'cpu'
# Optional real libModSecurity 3 + OWASP CRS comparison (usually Linux/WSL).
$env:OWASP_CRS = ''
$env:CRS_PARANOIA = '1'
$env:GATEWAY_MAX_BODY = '1048576'
$env:GATEWAY_MAX_RESPONSE = '8388608'
$env:GATEWAY_UPSTREAM_TIMEOUT = '5'
$env:MODEL_TIMEOUT = '5'
$env:MODEL_STARTUP_TIMEOUT = '120'
$env:CRS_TIMEOUT = '2'
$env:CRS_STARTUP_TIMEOUT = '30'
