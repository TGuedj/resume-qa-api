"use client";

import { useState, useCallback } from "react";
import SearchForm from "@/components/SearchForm";
import PipelineProgress from "@/components/PipelineProgress";
import PaperCard from "@/components/PaperCard";
import LandscapeView from "@/components/LandscapeView";
import { Paper, Landscape, PipelineStep } from "@/types";

const INITIAL_STEPS: PipelineStep[] = [
  { step: 1, name: "Searching arXiv", status: "pending" },
  { step: 2, name: "Reranking", status: "pending" },
  { step: 3, name: "Extracting", status: "pending" },
  { step: 4, name: "Synthesizing", status: "pending" },
];

export default function Home() {
  const [steps, setSteps] = useState<PipelineStep[]>(INITIAL_STEPS);
  const [papers, setPapers] = useState<Paper[]>([]);
  const [landscape, setLandscape] = useState<Landscape | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [topic, setTopic] = useState<string>("");
  const [extractionProgress, setExtractionProgress] = useState<{
    current: number;
    total: number;
  } | null>(null);

  const handleSearch = useCallback(async (searchTopic: string, maxResults: number) => {
    setIsLoading(true);
    setError(null);
    setTopic(searchTopic);
    setPapers([]);
    setLandscape(null);
    setExtractionProgress(null);
    setSteps(INITIAL_STEPS.map((s) => ({ ...s, status: "pending" })));

    try {
      const params = new URLSearchParams({
        topic: searchTopic,
        max_results: maxResults.toString(),
      });

      const response = await fetch(`/api/explore?${params}`);
      if (!response.ok) throw new Error(`Server error: ${response.status}`);

      const reader = response.body?.getReader();
      if (!reader) throw new Error("No response stream");

      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        let eventType = "";
        for (const line of lines) {
          if (line.startsWith("event: ")) {
            eventType = line.slice(7);
          } else if (line.startsWith("data: ")) {
            const data = JSON.parse(line.slice(6));

            if (eventType === "step") {
              setSteps((prev) =>
                prev.map((s) =>
                  s.step === data.step
                    ? { ...s, name: data.name, status: data.status }
                    : s
                )
              );

              if (data.status === "completed" && data.data?.papers) {
                setPapers(data.data.papers);
              }
              if (data.status === "completed" && data.data?.landscape) {
                setLandscape(data.data.landscape);
              }
            } else if (eventType === "extraction_progress") {
              setExtractionProgress({
                current: data.current,
                total: data.total,
              });
            } else if (eventType === "error") {
              setError(data.message);
              setSteps((prev) =>
                prev.map((s) =>
                  s.step === data.step ? { ...s, status: "error" } : s
                )
              );
            } else if (eventType === "complete") {
              setPapers(data.papers);
              setLandscape(data.landscape);
            }
          }
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "An error occurred");
    } finally {
      setIsLoading(false);
    }
  }, []);

  const hasResults = papers.length > 0 || landscape;

  return (
    <main className="min-h-screen">
      {/* Header */}
      <div className="border-b border-gray-800 bg-gray-950/80 backdrop-blur-sm sticky top-0 z-10">
        <div className="max-w-5xl mx-auto px-4 py-4">
          <div className="flex items-center gap-3 mb-1">
            <div className="w-8 h-8 rounded-lg bg-blue-600 flex items-center justify-center">
              <svg className="w-4 h-4 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 20l-5.447-2.724A1 1 0 013 16.382V5.618a1 1 0 011.447-.894L9 7m0 13l6-3m-6 3V7m6 10l4.553 2.276A1 1 0 0021 18.382V7.618a1 1 0 00-.553-.894L15 4m0 13V4m0 0L9 7" />
              </svg>
            </div>
            <h1 className="text-lg font-semibold text-gray-100">
              Research Landscape Mapper
            </h1>
          </div>
          <p className="text-xs text-gray-500 ml-11">
            Enter a topic. arXiv handles retrieval; the LLM reads, ranks, and synthesizes.
          </p>
        </div>
      </div>

      <div className="max-w-5xl mx-auto px-4 py-8 space-y-8">
        {/* Search */}
        <SearchForm onSearch={handleSearch} isLoading={isLoading} />

        {/* Pipeline Progress */}
        {(isLoading || hasResults) && (
          <PipelineProgress
            steps={steps}
            extractionProgress={extractionProgress ?? undefined}
          />
        )}

        {/* Error */}
        {error && (
          <div className="max-w-2xl mx-auto bg-red-950/30 border border-red-900/50 rounded-lg p-4 text-sm text-red-400">
            {error}
          </div>
        )}

        {/* Results */}
        {hasResults && (
          <div className="space-y-8">
            {/* Landscape */}
            {landscape && (
              <section>
                <h2 className="text-lg font-semibold text-gray-200 mb-4">
                  Research Landscape: {topic}
                </h2>
                <LandscapeView landscape={landscape} papers={papers} />
              </section>
            )}

            {/* Papers */}
            {papers.length > 0 && (
              <section>
                <h2 className="text-lg font-semibold text-gray-200 mb-4">
                  Papers ({papers.length})
                </h2>
                <div className="space-y-3">
                  {papers.map((paper, i) => (
                    <PaperCard key={paper.arxiv_id} paper={paper} index={i} />
                  ))}
                </div>
              </section>
            )}
          </div>
        )}

        {/* Empty State */}
        {!isLoading && !hasResults && !error && (
          <div className="text-center py-20">
            <div className="w-16 h-16 rounded-2xl bg-gray-900 border border-gray-800 flex items-center justify-center mx-auto mb-4">
              <svg className="w-8 h-8 text-gray-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
              </svg>
            </div>
            <h3 className="text-gray-400 font-medium">Search any ML research topic</h3>
            <p className="text-sm text-gray-600 mt-1 max-w-md mx-auto">
              The pipeline will search arXiv, rerank by relevance, extract structured insights
              from each paper, and synthesize a research landscape.
            </p>
            <div className="flex flex-wrap justify-center gap-2 mt-6">
              {[
                "retrieval augmented generation",
                "diffusion policy learning",
                "vision language models",
                "neural radiance fields",
              ].map((example) => (
                <button
                  key={example}
                  onClick={() => handleSearch(example, 10)}
                  className="px-3 py-1.5 bg-gray-900 border border-gray-800 rounded-full text-xs text-gray-400 hover:text-gray-200 hover:border-gray-600 transition-colors"
                >
                  {example}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    </main>
  );
}
