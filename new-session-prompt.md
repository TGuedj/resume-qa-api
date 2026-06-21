# Project Context: ML Landscape Explorer

## What this project is

This is an **AI Research Landscape Mapper** — a full-stack app that maps an entire ML research field from a single search query. Inspired by @chrisoh.zip's Instagram reel.

**How it works (4-step pipeline):**
1. **Search arXiv** — fetches candidate papers matching the user's topic
2. **LLM Reranking** — scores each paper's relevance to the topic (0.0–1.0)
3. **Structured Extraction** — extracts problem, method, results, and contribution from each paper
4. **Landscape Synthesis** — synthesizes all papers into clusters, relationships, tensions, open problems, and a suggested reading order

All 4 steps stream progress to the frontend in real-time via Server-Sent Events (SSE).

## Tech Stack

**Backend (Python):**
- FastAPI — single SSE endpoint at `GET /api/explore?topic=...&max_results=10`
- `arxiv` Python package — searches arXiv API
- `openai` Python package — calls OpenAI API (default model: `gpt-4o-mini`) for reranking, extraction, and synthesis
- Health check at `GET /api/health`

**Frontend (TypeScript):**
- Next.js 15 (App Router) + React 19
- Tailwind CSS 3
- Proxies `/api/*` requests to the backend via `next.config.ts` rewrites

## Project Structure

```
app/
  __init__.py
  main.py             — FastAPI app, SSE streaming endpoint, 4-step pipeline orchestration
  arxiv_client.py     — Paper dataclass + search_papers() function
  llm_pipeline.py     — rerank_papers(), extract_paper_info(), synthesize_landscape()

frontend/
  package.json
  next.config.ts      — proxies /api/* to localhost:8000
  tailwind.config.ts
  tsconfig.json
  postcss.config.mjs
  src/
    types.ts           — Paper, Landscape, Cluster, Relationship, PipelineStep interfaces
    app/
      layout.tsx       — root layout, dark theme
      page.tsx         — main page: search, pipeline progress, results display
      globals.css      — Tailwind imports + pulse animation
    components/
      SearchForm.tsx       — topic input + paper count selector
      PipelineProgress.tsx — 4-step progress indicator with animations
      PaperCard.tsx        — paper display with relevance score, extracted insights, expandable abstract
      LandscapeView.tsx    — tabbed view: Overview, Clusters, Tensions & Gaps, Reading Map

.env.example          — OPENAI_API_KEY and LLM_MODEL
requirements.txt      — fastapi, uvicorn, arxiv, openai, pydantic
Dockerfile            — Python 3.11 slim container for backend
.gitignore
```

## How to run locally

```bash
# 1. Backend
cp .env.example .env          # then edit .env and add your real OPENAI_API_KEY
pip install -r requirements.txt
uvicorn app.main:app --reload  # runs on http://localhost:8000

# 2. Frontend (separate terminal)
cd frontend
npm install
npm run dev                    # runs on http://localhost:3000
```

Open http://localhost:3000 and search any ML topic (e.g., "retrieval augmented generation").

## Key design decisions

- **LLM client is lazily initialized** (`@lru_cache` in `llm_pipeline.py`) so the app doesn't crash on import without an API key
- **SSE streaming** — the backend yields events as each pipeline step starts/completes, so the frontend shows real-time progress
- **OpenAI JSON mode** — all LLM calls use `response_format={"type": "json_object"}` for reliable structured output
- **Frontend proxying** — Next.js rewrites `/api/*` to the FastAPI backend, avoiding CORS issues in development
- **No database** — stateless; each search runs the full pipeline fresh

## Things to watch for

- The `arxiv` Python package can return HTTP 403 if rate-limited — the app surfaces this as an error in the UI
- The OpenAI API key must be set in `.env` for the LLM steps to work (steps 2-4)
- The `LLM_MODEL` env var defaults to `gpt-4o-mini` but can be changed to any OpenAI-compatible model
- The frontend `package-lock.json` was not pushed to this repo — run `npm install` to generate it

## What might need fixing

- Verify `npm install` and `npm run dev` work cleanly (may need lockfile generation)
- Verify `pip install -r requirements.txt` resolves correctly on your Python version
- Test the full pipeline end-to-end with a real OpenAI API key
- The app was built and type-checked successfully (Next.js build passed) but hasn't been tested with live API calls in a browser yet
