"use client";

import { useState } from "react";
import { Paper } from "@/types";

interface PaperCardProps {
  paper: Paper;
  index: number;
}

export default function PaperCard({ paper, index }: PaperCardProps) {
  const [expanded, setExpanded] = useState(false);

  return (
    <div className="bg-gray-900 border border-gray-800 rounded-lg p-4 hover:border-gray-600 transition-colors">
      <div className="flex items-start gap-3">
        <div className="flex-shrink-0 w-8 h-8 rounded-full bg-gray-800 flex items-center justify-center text-sm font-mono text-gray-400">
          {index + 1}
        </div>
        <div className="flex-1 min-w-0">
          <div className="flex items-start justify-between gap-2">
            <h3 className="font-medium text-gray-100 text-sm leading-snug">
              {paper.title}
            </h3>
            {paper.relevance_score !== null && (
              <span
                className={`flex-shrink-0 text-xs px-2 py-0.5 rounded-full font-mono ${
                  paper.relevance_score >= 0.8
                    ? "bg-green-900/50 text-green-400"
                    : paper.relevance_score >= 0.5
                    ? "bg-yellow-900/50 text-yellow-400"
                    : "bg-gray-800 text-gray-400"
                }`}
              >
                {paper.relevance_score.toFixed(2)}
              </span>
            )}
          </div>

          <div className="flex items-center gap-2 mt-1 text-xs text-gray-500">
            <span>{paper.published}</span>
            <span>|</span>
            <span className="truncate">
              {paper.authors.slice(0, 3).join(", ")}
              {paper.authors.length > 3 && ` +${paper.authors.length - 3}`}
            </span>
          </div>

          {paper.summary && (
            <div className="mt-3 grid grid-cols-2 gap-2">
              {(["problem", "method", "results", "contribution"] as const).map((key) => (
                <div key={key} className="bg-gray-950 rounded p-2">
                  <span className="text-[10px] uppercase tracking-wider text-gray-500 font-medium">
                    {key}
                  </span>
                  <p className="text-xs text-gray-300 mt-0.5 leading-relaxed">
                    {paper.summary![key]}
                  </p>
                </div>
              ))}
            </div>
          )}

          <button
            onClick={() => setExpanded(!expanded)}
            className="text-xs text-gray-500 hover:text-gray-300 mt-2 transition-colors"
          >
            {expanded ? "Hide abstract" : "Show abstract"}
          </button>

          {expanded && (
            <p className="text-xs text-gray-400 mt-2 leading-relaxed">
              {paper.abstract}
            </p>
          )}

          <div className="flex gap-2 mt-2">
            <a
              href={paper.arxiv_url}
              target="_blank"
              rel="noopener noreferrer"
              className="text-xs text-blue-400 hover:text-blue-300"
            >
              arXiv
            </a>
            <a
              href={paper.pdf_url}
              target="_blank"
              rel="noopener noreferrer"
              className="text-xs text-blue-400 hover:text-blue-300"
            >
              PDF
            </a>
          </div>
        </div>
      </div>
    </div>
  );
}
