# Deployment

Backend (FastAPI) → **Render**. Frontend (React + Vite) → **Vercel**. Both deploy from this GitHub repository.

```
Browser ──► Vercel (static React build) ──HTTPS──► Render (FastAPI + model.joblib)
              VITE_API_URL = Render URL               ALLOWED_ORIGINS = Vercel URL
```

## 1. Backend on Render

1. Push this repository to GitHub.
2. Render dashboard → **New → Blueprint** → select the repository. Render reads `render.yaml` at the repo root.
3. When asked for `ALLOWED_ORIGINS`, enter your frontend URL (you can come back to this after step 2 of the
   frontend; use `http://localhost:5173` for now).
4. Deploy. The build runs `pip install -r backend/requirements.txt`; the start command is
   `uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT`; the health check is `/health`.
5. Check `https://<your-service>.onrender.com/health` → `{"status":"ok", ...}` and `/docs` for the interactive API.

Manual alternative (no Blueprint): New → Web Service → Python, root directory empty, build and start commands as above,
environment variables `PYTHON_VERSION=3.13.1` and `ALLOWED_ORIGINS=...`.

**Free tier note:** the service sleeps after ~15 minutes idle; the first request then takes ~30-60 s. The frontend shows
a "waking up" state and retries automatically.

## 2. Frontend on Vercel

1. Vercel → **Add New → Project** → import the repository.
2. **Root Directory: `frontend`**. Framework preset: Vite (auto-detected; `frontend/vercel.json` also sets it).
3. Environment variable: `VITE_API_URL = https://<your-service>.onrender.com` (no trailing slash).
4. Deploy. `vercel.json` rewrites client-side routes (`/estimate`, `/analytics`, …) to `index.html`.

## 3. Connect them

Back in Render → the service → Environment → set `ALLOWED_ORIGINS` to the Vercel production URL, e.g.
`https://autovaluate.vercel.app` (comma-separate several; no trailing slash) → Save (redeploys).

Verify: open the Vercel URL → Estimate → submit. In the browser dev-tools Network tab the `predict` request must go to the
Render URL (not `localhost`) and return 200.

## Environment variables

| Where | Variable | Purpose | Example |
|---|---|---|---|
| Render | `ALLOWED_ORIGINS` | CORS allow-list (comma-separated) | `https://autovaluate.vercel.app` |
| Render | `PYTHON_VERSION` | Python runtime | `3.13.1` |
| Render | `ARTIFACT_DIR` *(optional)* | Where `model.joblib` lives | `artifacts` (default) |
| Vercel | `VITE_API_URL` | Backend base URL baked into the build | `https://autovaluate-api.onrender.com` |

No secrets or API keys are needed.

## Retraining and redeploying

```bash
python -m src.train          # rewrites artifacts/ and frontend/public/analytics.json
python -m src.report         # regenerates reports/RESULTS.md
pytest                       # must pass
git add artifacts frontend/public/analytics.json reports && git commit -m "Retrain model" && git push
```
Both services redeploy automatically on push. If you upgrade scikit-learn or CatBoost, retrain first: the pickled
pipeline must be loaded with the library versions it was saved with (pinned in `backend/requirements.txt`).
