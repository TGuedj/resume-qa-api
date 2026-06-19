import json
import asyncio
from typing import AsyncGenerator

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.arxiv_client import search_papers
from app.llm_pipeline import rerank_papers, extract_paper_info, synthesize_landscape

app = FastAPI(
    title="Research Landscape Mapper",
    description="AI agent that maps an entire ML research field from a single search",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def run_pipeline(topic: str, max_results: int) -> AsyncGenerator[str, None]:
    """Run the 4-step research mapping pipeline, streaming progress via SSE."""

    # Step 1: Search arXiv
    yield sse_event("step", {"step": 1, "name": "Searching arXiv", "status": "running"})
    try:
        papers = await asyncio.to_thread(search_papers, topic, max_results)
        yield sse_event("step", {
            "step": 1,
            "name": "Searching arXiv",
            "status": "completed",
            "data": {"count": len(papers), "papers": [p.to_dict() for p in papers]},
        })
    except Exception as e:
        yield sse_event("error", {"step": 1, "message": str(e)})
        return

    if not papers:
        yield sse_event("error", {"step": 1, "message": "No papers found for this topic."})
        return

    # Step 2: LLM Reranking
    yield sse_event("step", {"step": 2, "name": "Reranking by relevance", "status": "running"})
    try:
        papers = await asyncio.to_thread(rerank_papers, topic, papers)
        yield sse_event("step", {
            "step": 2,
            "name": "Reranking by relevance",
            "status": "completed",
            "data": {"papers": [p.to_dict() for p in papers]},
        })
    except Exception as e:
        yield sse_event("error", {"step": 2, "message": str(e)})
        return

    # Step 3: Structured Extraction
    yield sse_event("step", {"step": 3, "name": "Extracting insights", "status": "running"})
    try:
        for i, paper in enumerate(papers):
            papers[i] = await asyncio.to_thread(extract_paper_info, paper)
            yield sse_event("extraction_progress", {
                "current": i + 1,
                "total": len(papers),
                "paper": papers[i].to_dict(),
            })
        yield sse_event("step", {
            "step": 3,
            "name": "Extracting insights",
            "status": "completed",
            "data": {"papers": [p.to_dict() for p in papers]},
        })
    except Exception as e:
        yield sse_event("error", {"step": 3, "message": str(e)})
        return

    # Step 4: Landscape Synthesis
    yield sse_event("step", {"step": 4, "name": "Synthesizing landscape", "status": "running"})
    try:
        landscape = await asyncio.to_thread(synthesize_landscape, topic, papers)
        yield sse_event("step", {
            "step": 4,
            "name": "Synthesizing landscape",
            "status": "completed",
            "data": {"landscape": landscape},
        })
    except Exception as e:
        yield sse_event("error", {"step": 4, "message": str(e)})
        return

    # Final result
    yield sse_event("complete", {
        "topic": topic,
        "papers": [p.to_dict() for p in papers],
        "landscape": landscape,
    })


@app.get("/api/explore")
async def explore(
    topic: str = Query(..., description="ML research topic to explore"),
    max_results: int = Query(10, ge=1, le=30, description="Number of papers to fetch"),
):
    """Stream the 4-step research mapping pipeline via Server-Sent Events."""
    return StreamingResponse(
        run_pipeline(topic, max_results),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/health")
async def health():
    return {"status": "ok"}
