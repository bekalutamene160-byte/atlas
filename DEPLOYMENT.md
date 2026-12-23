
# Deployment Guide — ATLAS on Render

This guide walks you through deploying ATLAS to Render's free tier. No Docker installation required on your laptop — Render builds and runs the container on their servers.

## Prerequisites

1. A GitHub account with your ATLAS repo pushed
2. A [Render account](https://render.com) (free tier is fine)
3. Your API keys ready:
   - `GROQ_API_KEY` from [console.groq.com](https://console.groq.com)
   - `JINA_API_KEY` from [jina.ai](https://jina.ai)

## Step-by-Step Deployment

### Step 1: Ensure your repo is ready

Verify these files exist in your repo root:
```
Dockerfile
render.yaml
requirements.txt
.env.example
src/atlas/
data/atlas.db        ← the KNOWLEDGE BASE — must be committed (see warning below)
data/corpus/         ← fallback corpus (.txt/.md files, also committed)
```

> **CRITICAL — do not skip this check.** `data/atlas.db` is the vector
> store: 2,067 embedded chunks from the 8 corpus documents. It is the
> **only** copy of the corpus that ships with the repo (the source PDFs
> are gitignored for size). If it is missing from the GitHub repo, the
> deployment comes up with an EMPTY knowledge base and **every query is
> refused with "0 passages"** while looking like the app works.
>
> Verify before pushing:
> ```bash
> git check-ignore -v data/atlas.db     # must print NOTHING (not ignored)
> git ls-files data/atlas.db            # must print: data/atlas.db (tracked)
> ```
> If either check fails, run `git add -f data/atlas.db` and commit again.
> A regression test (`tests/unit/test_repo_safety.py`) fails the suite if
> the file is ever re-added to `.gitignore`.

### Step 2: Commit and push to GitHub

```bash
git add .
git add -f data/atlas.db   # safety net — never let the KB slip out of the push
git commit -m "Deployment: knowledge base + self-healing startup guards"
git push origin main
```

### Step 3: Create a Render web service

1. Go to [dashboard.render.com](https://dashboard.render.com)
2. Click **New +** → **Web Service**
3. Connect your GitHub account if you haven't
4. Select your `atlas` repository
5. Render reads `render.yaml` and pre-fills the config

### Step 4: Configure environment variables

In the Render dashboard, scroll to **Environment** and add:

| Key | Value | Notes |
|-----|-------|-------|
| `GROQ_API_KEY` | `gsk_your_real_key` | Secret — never commit this |
| `JINA_API_KEY` | `jln_your_real_key` | Secret — never commit this |

Leave the other env vars as defaults from `render.yaml`.

### Step 5: Deploy

1. Click **Create Web Service**
2. Wait 3-5 minutes for the build to complete
3. You'll see logs like:
   ```
   ==> Building from Dockerfile...
   ==> Installing dependencies...
   ==> Deploying...
   ==> Your service is live at https://atlas-rag-agent.onrender.com
   ```

### Step 6: Verify deployment

```bash
# Health check — MUST show kb_loaded: true and a non-zero chunk count
curl https://atlas-rag-agent.onrender.com/health
# Expected: {"status":"ok",...,"knowledge_base_chunks":2067,"kb_loaded":true,"degraded":false}

# List the indexed documents (must list 8 documents, not an empty array)
curl https://atlas-rag-agent.onrender.com/sources

# Test chat — a question the corpus definitely answers
curl -X POST https://atlas-rag-agent.onrender.com/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the maximum operating pressure of the Atlas-3 pump?"}'
# Expected: status "completed" with citations — the Atlas-3 spec says 5 MPa
```

If `/health` shows `"kb_loaded": false`, the knowledge base did not make
it into the deployment — see **Troubleshooting → Every query is refused**
below. Do not debug the LLM, the prompts, or the retrieval logic first:
this is almost always the missing `data/atlas.db`.

### Step 7: Check logs if something fails

In the Render dashboard:
1. Click your service name
2. Go to **Logs** tab
3. Look for errors in real-time

Common issues:
- **`GROQ_API_KEY not set`** → you forgot Step 4
- **`ModuleNotFoundError`** → check `requirements.txt` has all dependencies
- **`FileNotFoundError` involving `data/`** → the `data/` folder isn't committed

## Post-Deployment

### Custom domain (optional)

1. In Render dashboard → Settings → Custom Domains
2. Add your domain (e.g., `atlas.yourdomain.com`)
3. Add the CNAME record Render gives you to your DNS provider

### Upgrade to paid tier (when ready)

The free tier sleeps after 15 minutes of inactivity. For a portfolio demo, this is fine. For production:
- **Starter ($7/mo)**: always-on, no sleep
- **Standard ($25/mo)**: 2GB RAM, faster CPU

### Monitor usage

- Render dashboard shows CPU/RAM/recent requests
- Groq console shows token usage: [console.groq.com/settings/limits](https://console.groq.com/settings/limits)
- Set up alerts in Render for 5xx errors

## Troubleshooting

### Every query is refused ("out of scope", "0 passages") but localhost works

This is the classic **missing knowledge base** failure, first seen after the
December 2026 force-push:

**Why it happens:** `data/atlas.db` was listed in `.gitignore`, so a fresh
`git init && git add .` skipped it. The GitHub repo (and therefore the
Render deployment) had no vector store. The app started fine, created an
empty SQLite file, and then every retrieval returned 0 passages — so the
agent correctly refused everything that looked unsupported. Locally the
file existed on disk, which is why localhost worked.

**How to confirm:**
```bash
curl https://<your-app>.onrender.com/health
# "kb_loaded": false, "knowledge_base_chunks": 0  → confirmed
curl https://github.com/<you>/atlas/raw/main/data/atlas.db -o /dev/null -w '%{http_code}\n'
# 404 → the file is not in the repo
```

**Fix:** commit the file and push:
```bash
git add -f data/atlas.db
git commit -m "Fix: ship the knowledge base (data/atlas.db) with the repo"
git push origin main
```
Render auto-deploys; after ~3 minutes `/health` shows `kb_loaded: true`.

**Safety nets now built in (so this cannot happen silently again):**
1. `.gitignore` no longer ignores `data/atlas.db`, and
   `tests/unit/test_repo_safety.py` fails the test suite if it is ever
   re-added.
2. **Self-healing startup:** if the vector store loads 0 chunks, the app
   automatically re-ingests `data/corpus` with the configured embedder —
   a deployment missing the DB but containing the corpus text files
   still answers questions about that corpus.
3. **Honest failure mode:** if the KB is still empty, chats return
   "knowledge base is empty — this is a configuration issue, not
   out of scope", the UI shows an amber banner, and `/health` reports
   `degraded: true`.

### Build fails

Check the build logs in Render. Common causes:
- Missing dependency in `requirements.txt`
- Syntax error in Python code
- Dockerfile syntax error

### App starts but crashes immediately

Check the runtime logs. Common causes:
- Missing env var (`GROQ_API_KEY`, `JINA_API_KEY`)
- Port mismatch (Render provides `$PORT`, your app must listen on it)

### Health check fails

- Verify `/health` endpoint returns 200
- Check that the agent initializes successfully on startup
- Look at startup logs for errors

### 502 Bad Gateway

- Your app crashed — check logs
- The first request after sleep takes 30+ seconds — upgrade to paid tier or send a warmup request

## Rollback

Render keeps your last 5 deploys. To rollback:
1. Dashboard → your service → **Deploys** tab
2. Find the last working deploy
3. Click **Rollback to this deploy**
````
