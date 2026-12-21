# Creates .venv in the vLLM checkout and installs what the scheduler needs.
# Run from the repository root. Requires uv and Python 3.11.
# Everything lands in .venv; no system file or vLLM source file is changed.
param([string]$Python = "3.11")
$ErrorActionPreference = "Stop"

function Invoke-Checked {
    & $args[0] $args[1..($args.Count - 1)]
    if ($LASTEXITCODE -ne 0) { throw "failed: $args" }
}

if (-not (Test-Path "requirements\common.txt")) { throw "run this from the repository root" }
$py = ".venv\Scripts\python.exe"

Invoke-Checked uv venv --python $Python .venv
# common.txt skips llguidance and xgrammar on Windows (it matches x86_64, not AMD64).
Invoke-Checked uv pip install --python $py -r requirements\common.txt `
    "torch==2.14.0+cpu" torchvision torchaudio "numba==0.65.0" `
    "llguidance>=1.7.0,<1.8.0" "xgrammar==0.2.9" msvc-runtime `
    pytest pytest-asyncio pytest-timeout tblib `
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match

$site = ".venv\Lib\site-packages"
Copy-Item "kv-chaos\windows\vllm_win_shim.py", "kv-chaos\windows\vllm_win_cpu.py" $site
Set-Content "$site\vllm_win_shim.pth" "import vllm_win_shim" -Encoding ascii

# Config and tokenizer files only. No weights.
$code = "from huggingface_hub import snapshot_download as d; " +
    "d('facebook/opt-125m', allow_patterns=['*.json', 'merges.txt'])"
Invoke-Checked $py -c $code
Write-Output "Ready. Try: $py kv-chaos\chaos_driver.py --target-connector nixl --runs 50 --keep-going"
