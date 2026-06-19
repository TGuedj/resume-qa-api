export interface Paper {
  title: string;
  authors: string[];
  abstract: string;
  arxiv_id: string;
  arxiv_url: string;
  pdf_url: string;
  published: string;
  categories: string[];
  relevance_score: number | null;
  summary: {
    problem: string;
    method: string;
    results: string;
    contribution: string;
  } | null;
}

export interface Cluster {
  name: string;
  description: string;
  paper_ids: string[];
}

export interface Relationship {
  from: string;
  to: string;
  description: string;
}

export interface Landscape {
  overview: string;
  clusters: Cluster[];
  relationships: Relationship[];
  tensions: { description: string }[];
  open_problems: { description: string }[];
  reading_order: { arxiv_id: string; reason: string }[];
}

export interface PipelineStep {
  step: number;
  name: string;
  status: "pending" | "running" | "completed" | "error";
}
