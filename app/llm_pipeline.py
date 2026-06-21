import json
import os
from functools import lru_cache

from openai import OpenAI

from app.arxiv_client import Paper

MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")


@lru_cache(maxsize=1)
def _get_client() -> OpenAI:
    return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def rerank_papers(topic: str, papers: list[Paper]) -> list[Paper]:
    """Use LLM to rerank papers by semantic relevance to the topic."""
    papers_text = "\n".join(
        f"{i + 1}. [{p.arxiv_id}] {p.title}\nAbstract: {p.abstract[:300]}..."
        for i, p in enumerate(papers)
    )

    response = _get_client().chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a research paper relevance ranker. Given a research topic "
                    "and a list of papers, score each paper's relevance from 0.0 to 1.0. "
                    'Return a JSON object with a "rankings" key containing an array of '
                    'objects with "arxiv_id" and "score" fields, sorted by relevance descending.'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Topic: {topic}\n\nPapers:\n{papers_text}\n\n"
                    'Return JSON: {{"rankings": [{{"arxiv_id": "...", "score": 0.0-1.0}}]}}'
                ),
            },
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )

    result = json.loads(response.choices[0].message.content)
    rankings = result.get("rankings", [])
    scores = {item["arxiv_id"]: item["score"] for item in rankings}

    for paper in papers:
        paper.relevance_score = scores.get(paper.arxiv_id, 0.5)

    papers.sort(key=lambda p: p.relevance_score or 0, reverse=True)
    return papers


def extract_paper_info(paper: Paper) -> Paper:
    """Extract structured information from a single paper."""
    response = _get_client().chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a research paper analyzer. Extract structured information "
                    'from the paper. Return a JSON object with keys: "problem" (what problem '
                    'does this solve?), "method" (what approach/method is used?), "results" '
                    '(what are the key findings?), "contribution" (what is the main '
                    "contribution?). Keep each field to 1-2 sentences."
                ),
            },
            {
                "role": "user",
                "content": f"Title: {paper.title}\n\nAbstract: {paper.abstract}",
            },
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )

    paper.summary = json.loads(response.choices[0].message.content)
    return paper


def synthesize_landscape(topic: str, papers: list[Paper]) -> dict:
    """Synthesize all analyzed papers into a research landscape."""
    papers_text = "\n\n".join(
        f"Paper [{p.arxiv_id}]: {p.title}\n"
        f"Problem: {p.summary.get('problem', 'N/A')}\n"
        f"Method: {p.summary.get('method', 'N/A')}\n"
        f"Results: {p.summary.get('results', 'N/A')}\n"
        f"Contribution: {p.summary.get('contribution', 'N/A')}"
        for p in papers
        if p.summary
    )

    response = _get_client().chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a research landscape analyst. Given analyzed papers on a "
                    "topic, synthesize them into a research landscape. Return a JSON object with:\n"
                    '- "overview": 2-3 sentence overview of the research field\n'
                    '- "clusters": array of {"name", "description", "paper_ids": ["arxiv_id", ...]}\n'
                    '- "relationships": array of {"from": "cluster", "to": "cluster", "description"}\n'
                    '- "tensions": array of {"description": "competing approaches or debates"}\n'
                    '- "open_problems": array of {"description": "unsolved problems or future directions"}\n'
                    '- "reading_order": array of {"arxiv_id", "reason": "why read in this order"}'
                ),
            },
            {
                "role": "user",
                "content": f"Topic: {topic}\n\nPapers:\n{papers_text}",
            },
        ],
        response_format={"type": "json_object"},
        temperature=0.3,
    )

    return json.loads(response.choices[0].message.content)
