from dataclasses import dataclass, asdict
from typing import Optional, Any

import arxiv


@dataclass
class Paper:
    title: str
    authors: list[str]
    abstract: str
    arxiv_id: str
    arxiv_url: str
    pdf_url: str
    published: str
    categories: list[str]
    relevance_score: Optional[float] = None
    summary: Optional[dict[str, str]] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def search_papers(topic: str, max_results: int = 10) -> list[Paper]:
    """Search arXiv for papers on the given topic."""
    query = f"all:{topic}"
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
        sort_order=arxiv.SortOrder.Descending,
    )

    client = arxiv.Client()
    papers: list[Paper] = []
    for result in client.results(search):
        arxiv_id = result.entry_id.split("/abs/")[-1]
        papers.append(
            Paper(
                title=result.title.replace("\n", " "),
                authors=[a.name for a in result.authors],
                abstract=result.summary.replace("\n", " "),
                arxiv_id=arxiv_id,
                arxiv_url=result.entry_id,
                pdf_url=result.pdf_url,
                published=result.published.strftime("%Y-%m-%d"),
                categories=list(result.categories),
            )
        )
    return papers
