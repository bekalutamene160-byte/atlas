# ============================================================
# ATLAS one-shot: setup -> test -> serve -> (push when ready)
# Run from the extracted project folder (the one containing pyproject.toml)
# Usage:
#   .\setup_test_push.ps1 -Mode setup     # venv + install + .env (mock)
#   .\setup_test_push.ps1 -Mode test      # 279 tests + 28 E2E checks
#   .\setup_test_push.ps1 -Mode serve     # localhost:8000 server
#   .\setup_test_push.ps1 -Mode push -RepoUrl https://github.com/USER/REPO.git
# ============================================================
param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('setup','test','serve','push')]
    [string]$Mode,
    [string]$RepoUrl = ""
)

$ErrorActionPreference = "Stop"
Write-Host "==> ATLAS $Mode" -ForegroundColor Cyan

switch ($Mode) {

  'setup' {
    python --version
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -e .
    pip install pytest pytest-asyncio pytest-cov httpx
    if (-not (Test-Path .env)) {
      Copy-Item .env.example .env
      # Force mock mode for offline local testing
      (Get-Content .env) `
        -replace 'ATLAS_LLM_PROVIDER=.*', 'ATLAS_LLM_PROVIDER=mock' `
        -replace 'ATLAS_EMBEDDING_PROVIDER=.*', 'ATLAS_EMBEDDING_PROVIDER=mock' `
        -replace 'ATLAS_GROQ_API_KEY=.*', 'ATLAS_GROQ_API_KEY=dummy-key-for-local-test' `
        -replace 'ATLAS_JINA_API_KEY=.*', 'ATLAS_JINA_API_KEY=dummy-key-for-local-test' `
        | Set-Content .env
      Write-Host "==> .env created in MOCK mode (no API keys needed)" -ForegroundColor Yellow
    }
    Write-Host "==> setup complete" -ForegroundColor Green
  }

  'test' {
    .\.venv\Scripts\Activate.ps1
    Write-Host "--- unit + integration tests (expect 279 passed) ---"
    python -m pytest tests/ -q
    if ($LASTEXITCODE -ne 0) { throw "pytest failed" }
    Write-Host "--- end-to-end verification (expect 28 passed, 0 failed) ---"
    python scripts/e2e_verify.py
    if ($LASTEXITCODE -ne 0) { throw "e2e_verify failed" }
    Write-Host "==> ALL TESTS GREEN" -ForegroundColor Green
  }

  'serve' {
    .\.venv\Scripts\Activate.ps1
    Write-Host "==> http://localhost:8000/ui  (Ctrl+C to stop)" -ForegroundColor Yellow
    python -m uvicorn atlas.api.main:app --reload --port 8000
  }

  'push' {
    if ($RepoUrl -eq "") { throw "Usage: .\setup_test_push.ps1 -Mode push -RepoUrl https://github.com/USER/REPO.git" }
    if (-not (Test-Path .git)) { git init }
    git add -A
    if (-not (git log -1 2>$null)) {
      git commit -m "ATLAS: Phase 1+2+3 fixes, security hardening, UI/UX redesign (279 tests + 28 E2E green)"
    } else {
      git commit -m "ATLAS: Phase 3 security + UI/UX redesign (279 tests + 28 E2E green)" 
    }
    git branch -M main
    git remote remove origin 2>$null
    git remote add origin $RepoUrl
    git push -u origin main
    Write-Host "==> pushed to $RepoUrl" -ForegroundColor Green
  }
}
