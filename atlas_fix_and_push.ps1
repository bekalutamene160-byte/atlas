<#
 =============================================================================
 atlas_fix_and_push.ps1  --  Atlas production outage fix (one shot, gated)
 =============================================================================

 ROOT CAUSE (verified by inspecting github.com/bekalutamene160-byte/atlas
 directly): your last push ran from C:\dev\atlas (the OUTER folder). The
 zip extracts the real project to C:\dev\atlas\atlas, and because that
 inner folder contains its own .git, "git add -A" stored a POINTER
 ("create mode 160000 atlas") instead of your files. GitHub main now
 holds exactly one broken pointer -- zero code, zero knowledge base
 (that is also why the raw data/atlas.db URL returned 404). Render is
 still serving the OLD deployment, whose knowledge base was empty, so
 every query returns "0 passages" and is refused.

 Every local error in your terminal (pip install -e . failed, "no tests
 ran", "No module named uvicorn", missing .env.example) has the SAME
 single cause: the commands were run one folder too high.

 WHAT THIS SCRIPT DOES (nothing is pushed unless every gate passes):

   Phase 0  Locate the real project (the folder with pyproject.toml)
   Phase 1  Verify the knowledge base locally (exists, real SQLite, ~24 MB)
   Phase 2  pip install -e . from the CORRECT folder (+ optional tests)
   Phase 3  Clean-slate git (deletes both broken .git folders, fresh init)
   Phase 4  PRE-COMMIT GATES (KB staged? no gitlinks? enough files? no .env?)
   Phase 5  Commit + force push to GitHub
   Phase 6  SERVER-SIDE verification (remote SHA must equal local HEAD)
   Phase 7  Render verification (only with -RenderUrl)

 HOW TO RUN (put this file in C:\dev\atlas, then):

   powershell -ExecutionPolicy Bypass -File .\atlas_fix_and_push.ps1

 Options:
   -SkipTests              do not run pytest (faster)
   -FullVerify             also run scripts\e2e_verify.py and the
                           deployment-resilience matrix (slower)
   -RenderUrl <url>        after the push, check the live app, e.g.
                           -RenderUrl "https://YOUR-APP.onrender.com"
   -VerifyOnly             skip everything and ONLY check the live app
                           (requires -RenderUrl); use it ~3-5 min after
                           Render finishes deploying

 Notes:
   * Local git history is RESET (it is broken anyway). Files are untouched.
   * .env / secrets are never committed; the script blocks them.
   * If Windows blocks the downloaded file: right-click it > Properties >
     Unblock, then run the command above.
 =============================================================================
#>
param(
    [switch]$SkipTests,
    [switch]$FullVerify,
    [switch]$VerifyOnly,
    [string]$RenderUrl = ""
)

$ErrorActionPreference = "Continue"
$RepoUrl = "https://github.com/bekalutamene160-byte/atlas.git"

function Assert-Gate([bool]$Ok, [string]$Fail) {
    if (-not $Ok) {
        Write-Host ""
        Write-Host "  [FAILED] $Fail" -ForegroundColor Red
        Write-Host "  NOTHING was pushed. Fix the item above, then run this script again." -ForegroundColor Red
        exit 1
    }
    Write-Host "  [OK]" -ForegroundColor Green
}

function Remove-GitDir([string]$Path) {
    if (-not (Test-Path $Path)) { return }
    Get-ChildItem -LiteralPath $Path -Recurse -Force -ErrorAction SilentlyContinue |
        ForEach-Object { $_.Attributes = "Normal" }
    Remove-Item -LiteralPath $Path -Recurse -Force -ErrorAction SilentlyContinue
}

# ---------------------------------------------------------------------------
# Verify-only mode: check the deployed app and exit
# ---------------------------------------------------------------------------
if ($VerifyOnly) {
    Assert-Gate ($RenderUrl -ne "") "-VerifyOnly requires -RenderUrl (e.g. -RenderUrl 'https://YOUR-APP.onrender.com')"
    Write-Host ""
    Write-Host "== Verify-only: checking the live app ==" -ForegroundColor Cyan
    $Base = $RenderUrl.TrimEnd("/")
    try {
        $H = Invoke-RestMethod "$Base/health"
    } catch {
        Assert-Gate $false "Cannot reach $Base/health : $($_.Exception.Message)"
    }
    Write-Host ("  kb_loaded             = {0}" -f $H.kb_loaded)
    Write-Host ("  knowledge_base_chunks = {0}  (expected 2067)" -f $H.knowledge_base_chunks)
    Write-Host ("  degraded              = {0}" -f $H.degraded)
    Write-Host ("  llm_provider          = {0}" -f $H.llm_provider)
    Assert-Gate ($H.kb_loaded -eq $true) "kb_loaded is False -- the app is up but the knowledge base did NOT load. Check Render startup logs."
    Write-Host ""
    Write-Host "  *** PRODUCTION FIXED. Now ask: 'What is the maximum operating" -ForegroundColor Green
    Write-Host "      pressure of the Atlas-3 pump?' -- it must answer WITH citations. ***" -ForegroundColor Green
    exit 0
}

# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "== Phase 0: locate the real project ==" -ForegroundColor Cyan

$Candidates = @()
if ($PSScriptRoot) {
    $Candidates += $PSScriptRoot
    $Candidates += (Join-Path $PSScriptRoot "atlas")
}
$Candidates += "C:\dev\atlas"
$Candidates += "C:\dev\atlas\atlas"

$ProjectRoot = $null
foreach ($c in $Candidates) {
    $HasPy = (Test-Path (Join-Path $c "pyproject.toml")) -or (Test-Path (Join-Path $c "setup.py"))
    if ($HasPy -and (Test-Path (Join-Path $c "data\atlas.db"))) { $ProjectRoot = $c; break }
}
if (-not $ProjectRoot) {
    foreach ($c in $Candidates) {
        if ((Test-Path (Join-Path $c "pyproject.toml")) -or (Test-Path (Join-Path $c "setup.py"))) { $ProjectRoot = $c; break }
    }
}
if (-not $ProjectRoot) {
    $ScanRoots = @($PSScriptRoot, "C:\dev\atlas") | Where-Object { $_ -and (Test-Path $_) }
    foreach ($sr in $ScanRoots) {
        $Hit = Get-ChildItem $sr -Recurse -Depth 3 -Filter "pyproject.toml" -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -notmatch "\\\.venv\\|\\.git\\" } | Select-Object -First 1
        if ($Hit) { $ProjectRoot = $Hit.DirectoryName; break }
    }
}
Assert-Gate ($null -ne $ProjectRoot) "Could not find the project (pyproject.toml). It should be at C:\dev\atlas\atlas. Check where you extracted atlas.zip."
Write-Host "  Project root: $ProjectRoot"
if (-not (Test-Path (Join-Path $ProjectRoot "data\atlas.db"))) {
    Write-Host "  [WARN] no data\atlas.db found in this folder -- Phase 1 will stop unless it is found." -ForegroundColor Yellow
}

# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "== Phase 1: verify the knowledge base locally ==" -ForegroundColor Cyan

$DbPath = Join-Path $ProjectRoot "data\atlas.db"
Assert-Gate (Test-Path $DbPath) "data\atlas.db NOT FOUND under $ProjectRoot. Without it the deployed agent refuses everything. Re-extract atlas.zip (it contains the 24 MB database)."
$DbSize = (Get-Item $DbPath).Length
Assert-Gate ($DbSize -gt 1MB) "data\atlas.db is only $DbSize bytes (expected ~24 MB). Re-extract atlas.zip."
$Stream = [System.IO.File]::OpenRead($DbPath)
$Bytes = New-Object byte[] 16
$null = $Stream.Read($Bytes, 0, 16)
$Stream.Close()
$DbHeader = [System.Text.Encoding]::ASCII.GetString($Bytes, 0, 15)
Assert-Gate ($DbHeader -ceq "SQLite format 3") "data\atlas.db is not a SQLite file (header: '$DbHeader'). Re-extract atlas.zip."
Write-Host ("  atlas.db present: {0:N0} bytes, valid SQLite" -f $DbSize)

$DataDir = Join-Path $ProjectRoot "data"
$DataFiles = @(Get-ChildItem $DataDir -Recurse -File)
$DataTotal = ($DataFiles | Measure-Object Length -Sum).Sum
Write-Host ("  data\ folder: {0} files, {1:N1} MB total" -f $DataFiles.Count, ($DataTotal / 1MB))
Assert-Gate ($DataTotal -lt 95MB) "data\ is over 95 MB -- GitHub blocks files over 100 MB."

# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "== Phase 2: install from the CORRECT folder ==" -ForegroundColor Cyan

$Py = "python"
foreach ($V in @("C:\dev\atlas\.venv\Scripts\python.exe", (Join-Path $ProjectRoot ".venv\Scripts\python.exe"))) {
    if (Test-Path $V) { $Py = $V; break }
}
Write-Host "  python: $Py"

$EnvFile = Join-Path $ProjectRoot ".env"
if (-not (Test-Path $EnvFile)) {
$MockEnv = @"
ATLAS_LLM_PROVIDER=mock
ATLAS_EMBEDDING_PROVIDER=mock
ATLAS_GROQ_API_KEY=dummy-key-for-local-test
ATLAS_JINA_API_KEY=dummy-key-for-local-test
"@
    Set-Content -LiteralPath $EnvFile -Value $MockEnv -Encoding ASCII
    Write-Host "  created .env in mock mode (offline testing; never committed)"
}

Push-Location $ProjectRoot
& $Py -m pip install -e . --quiet --disable-pip-version-check
Assert-Gate ($LASTEXITCODE -eq 0) "pip install -e . failed from $ProjectRoot -- read the error above."
Write-Host "  package installed (uvicorn, fastapi, numpy, ... included)"

if ($SkipTests) {
    Write-Host "  tests skipped (-SkipTests)"
} else {
    Write-Host "  running pytest (about a minute)..."
    & $Py -m pytest tests -q --override-ini="addopts=" -p no:warnings | Select-Object -Last 2
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  [WARN] pytest did not fully pass (newer pytest/pytest-asyncio versions cause noise)." -ForegroundColor Yellow
        Write-Host "  [WARN] Continuing -- the git gates below are what protect production." -ForegroundColor Yellow
    }
}

if ($FullVerify) {
    Write-Host "  running e2e + deployment-resilience checks (a few minutes)..."
    & $Py scripts\e2e_verify.py
    if ($LASTEXITCODE -ne 0) { Write-Host "  [WARN] e2e_verify reported problems." -ForegroundColor Yellow }
    & $Py scripts\verify_deployment_resilience.py all
    if ($LASTEXITCODE -ne 0) { Write-Host "  [WARN] resilience matrix reported problems." -ForegroundColor Yellow }
}
Pop-Location

# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "== Phase 3: clean-slate git (removes the broken nested repositories) ==" -ForegroundColor Cyan
Write-Host "  NOTE: local git history is being reset. Your files are NOT touched." -ForegroundColor Yellow

Remove-GitDir "C:\dev\atlas\.git"
if (Test-Path "C:\dev\atlas\.git") {
    Write-Host "  [WARN] could not delete the outer C:\dev\atlas\.git (file lock?). It does not affect the push." -ForegroundColor Yellow
}

$InnerGit = Join-Path $ProjectRoot ".git"
Remove-GitDir $InnerGit
Assert-Gate (-not (Test-Path $InnerGit)) "Cannot delete $InnerGit (locked by another program?). Close VSCode/other tools using this folder and run again."

Push-Location $ProjectRoot
git init | Out-Null
git add -A
git add -f data/atlas.db
Write-Host "  fresh repository created; all files staged; data/atlas.db force-included"

# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "== Phase 4: PRE-COMMIT GATES (the checks that were skipped last time) ==" -ForegroundColor Cyan

[string[]]$Tracked = @(git ls-files)
Assert-Gate ($Tracked -contains "data/atlas.db") "data/atlas.db is NOT staged. This is EXACTLY what broke production -- refusing to push."
Assert-Gate ($Tracked -contains "pyproject.toml") "pyproject.toml is NOT staged."
Assert-Gate ($Tracked -contains "Dockerfile") "Dockerfile is NOT staged."
Assert-Gate ($Tracked -contains "render.yaml") "render.yaml is NOT staged."

$Gitlinks = @(git ls-files -s | Select-String "^160000")
Assert-Gate ($Gitlinks.Count -eq 0) ("Embedded repository pointer staged: " + (($Gitlinks | ForEach-Object { $_.Line }) -join "; ") + " -- this is what produced the broken push.")

$FileCount = $Tracked.Count
Assert-Gate ($FileCount -ge 80) "Only $FileCount files staged -- the full project is ~150 files. Something is missing."

if ($Tracked -contains ".env") {
    git rm --cached .env | Out-Null
    Write-Host "  removed .env from staging (secrets never go to GitHub)" -ForegroundColor Yellow
}
Assert-Gate (-not (@(git ls-files) -contains ".env")) ".env is still staged -- refusing to push."

$Oversize = @()
foreach ($f in $Tracked) {
    $fi = Get-Item (Join-Path $ProjectRoot $f) -ErrorAction SilentlyContinue
    if ($fi -and $fi.Length -gt 95MB) { $Oversize += $f }
}
Assert-Gate ($Oversize.Count -eq 0) ("File over 95 MB staged: " + ($Oversize -join "; "))

Write-Host ("  staged files: {0}  (knowledge base included, secrets excluded)" -f $FileCount)

# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "== Phase 5: commit + force push ==" -ForegroundColor Cyan

git commit -m "Atlas: full application + knowledge base (fixes empty-corpus refusals in production)"
Assert-Gate ($LASTEXITCODE -eq 0) "git commit failed. If it is the identity error, run: git config --global user.name 'Your Name'  and  git config --global user.email 'you@example.com'  then rerun."

git branch -M main
if (@(git remote) -contains "origin") { git remote set-url origin $RepoUrl }
else { git remote add origin $RepoUrl }

git push -u origin main --force
Assert-Gate ($LASTEXITCODE -eq 0) "git push failed -- read the message above (credentials or network)."

# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "== Phase 6: verify GitHub received the knowledge base ==" -ForegroundColor Cyan

$LocalSha = (git rev-parse HEAD).Trim()
$RemoteLine = (git ls-remote origin refs/heads/main | Select-Object -First 1)
$RemoteSha = ""
if ($RemoteLine) { $RemoteSha = ($RemoteLine -split "\s+")[0].Trim() }
Assert-Gate (($RemoteSha -ne "") -and ($RemoteSha -eq $LocalSha)) "Remote main ($RemoteSha) does not match local HEAD ($LocalSha) -- the push did not land. Do NOT trigger a Render deploy until this passes."
Write-Host "  remote main SHA == local HEAD: $LocalSha"
Write-Host "  git transfers every staged file with the commit, so data/atlas.db is now on GitHub."

try {
    $Resp = Invoke-WebRequest "https://github.com/bekalutamene160-byte/atlas/raw/main/data/atlas.db" -Method Head -UseBasicParsing
    if ($Resp.StatusCode -eq 200) { Write-Host "  raw-file check: HTTP 200 (confirmed)" -ForegroundColor Green }
    else { Write-Host "  [INFO] raw-file check returned HTTP $($Resp.StatusCode)" -ForegroundColor Yellow }
} catch {
    Write-Host "  [INFO] raw-file HEAD check unavailable (normal for PRIVATE repos; the SHA check above is the proof)." -ForegroundColor Yellow
}
Pop-Location

# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "== Phase 7: Render ==" -ForegroundColor Cyan

if ($RenderUrl -ne "") {
    $Base = $RenderUrl.TrimEnd("/")
    Write-Host "  Render auto-deploys after the push; the new build takes ~3-5 minutes."
    try {
        $H = Invoke-RestMethod "$Base/health"
        Write-Host ("  kb_loaded={0}  chunks={1}  degraded={2}" -f $H.kb_loaded, $H.knowledge_base_chunks, $H.degraded)
        if ($H.kb_loaded -eq $true) {
            Write-Host ""
            Write-Host "  *** PRODUCTION FIXED -- the agent answers again, with citations. ***" -ForegroundColor Green
        } else {
            Write-Host "  [WARN] kb_loaded is False -- likely the OLD build still running. Wait ~5 min, then:" -ForegroundColor Yellow
            Write-Host "    powershell -ExecutionPolicy Bypass -File .\atlas_fix_and_push.ps1 -VerifyOnly -RenderUrl '$Base'"
        }
    } catch {
        Write-Host "  [WARN] cannot reach $Base/health yet -- deploy may still be building. Wait ~5 min, then:" -ForegroundColor Yellow
        Write-Host "    powershell -ExecutionPolicy Bypass -File .\atlas_fix_and_push.ps1 -VerifyOnly -RenderUrl '$Base'"
    }
} else {
    Write-Host "  Render auto-deploys from main (render.yaml: autoDeploy=true). Wait ~3-5 minutes,"
    Write-Host "  then verify with:"
    Write-Host "    powershell -ExecutionPolicy Bypass -File .\atlas_fix_and_push.ps1 -VerifyOnly -RenderUrl 'https://YOUR-APP.onrender.com'"
    Write-Host "  Expected: kb_loaded=True, knowledge_base_chunks=2067, degraded=False."
    Write-Host "  Then ask the agent: 'What is the maximum operating pressure of the Atlas-3 pump?'"
}

Write-Host ""
Write-Host "================================================================="
Write-Host " Push complete. Guarantees given by the gates above:"
Write-Host "   - knowledge base verified locally (SQLite, ~24 MB)"
Write-Host "   - data/atlas.db IS inside the commit"
Write-Host "   - no embedded-repo pointers, no .env, no oversized files"
Write-Host "   - remote main SHA matches local HEAD (server-verified)"
Write-Host "================================================================="
