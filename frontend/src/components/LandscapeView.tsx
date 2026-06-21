"use client";

import { useState } from "react";
import { Landscape, Paper } from "@/types";

interface LandscapeViewProps {
  landscape: Landscape;
  papers: Paper[];
}

type Tab = "overview" | "clusters" | "tensions" | "reading";

export default function LandscapeView({ landscape, papers }: LandscapeViewProps) {
  const [activeTab, setActiveTab] = useState<Tab>("overview");

  const paperMap = new Map(papers.map((p) => [p.arxiv_id, p]));

  const tabs: { id: Tab; label: string }[] = [
    { id: "overview", label: "Overview" },
    { id: "clusters", label: "Clusters" },
    { id: "tensions", label: "Tensions & Gaps" },
    { id: "reading", label: "Reading Map" },
  ];

  return (
    <div className="bg-gray-900 border border-gray-800 rounded-lg overflow-hidden">
      <div className="flex border-b border-gray-800">
        {tabs.map((tab) => (
          <button
            key={tab.id}
            onClick={() => setActiveTab(tab.id)}
            className={`px-4 py-3 text-sm font-medium transition-colors ${
              activeTab === tab.id
                ? "text-blue-400 border-b-2 border-blue-400 bg-gray-950"
                : "text-gray-500 hover:text-gray-300"
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      <div className="p-6">
        {activeTab === "overview" && (
          <div className="space-y-4">
            <p className="text-gray-300 leading-relaxed">{landscape.overview}</p>
            {landscape.relationships.length > 0 && (
              <div className="mt-4">
                <h4 className="text-sm font-medium text-gray-400 mb-3">Connections</h4>
                <div className="space-y-2">
                  {landscape.relationships.map((rel, i) => (
                    <div key={i} className="flex items-center gap-2 text-sm">
                      <span className="px-2 py-1 bg-blue-900/30 text-blue-400 rounded text-xs">
                        {rel.from}
                      </span>
                      <svg className="w-4 h-4 text-gray-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M17 8l4 4m0 0l-4 4m4-4H3" />
                      </svg>
                      <span className="px-2 py-1 bg-purple-900/30 text-purple-400 rounded text-xs">
                        {rel.to}
                      </span>
                      <span className="text-gray-500 text-xs">{rel.description}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {activeTab === "clusters" && (
          <div className="grid gap-4 md:grid-cols-2">
            {landscape.clusters.map((cluster, i) => {
              const colors = [
                "border-blue-500/30 bg-blue-950/20",
                "border-purple-500/30 bg-purple-950/20",
                "border-green-500/30 bg-green-950/20",
                "border-orange-500/30 bg-orange-950/20",
                "border-pink-500/30 bg-pink-950/20",
                "border-cyan-500/30 bg-cyan-950/20",
              ];
              const color = colors[i % colors.length];
              return (
                <div key={i} className={`border rounded-lg p-4 ${color}`}>
                  <h4 className="font-medium text-gray-200 text-sm">{cluster.name}</h4>
                  <p className="text-xs text-gray-400 mt-1">{cluster.description}</p>
                  <div className="mt-3 space-y-1">
                    {cluster.paper_ids.map((id) => {
                      const paper = paperMap.get(id);
                      return (
                        <div key={id} className="text-xs text-gray-500 truncate">
                          {paper ? paper.title : id}
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {activeTab === "tensions" && (
          <div className="space-y-6">
            {landscape.tensions.length > 0 && (
              <div>
                <h4 className="text-sm font-medium text-red-400 mb-3">Tensions & Debates</h4>
                <div className="space-y-2">
                  {landscape.tensions.map((t, i) => (
                    <div key={i} className="flex gap-2 text-sm text-gray-300 bg-red-950/10 border border-red-900/20 rounded p-3">
                      <span className="text-red-500 mt-0.5">!</span>
                      <span>{t.description}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
            {landscape.open_problems.length > 0 && (
              <div>
                <h4 className="text-sm font-medium text-yellow-400 mb-3">Open Problems</h4>
                <div className="space-y-2">
                  {landscape.open_problems.map((p, i) => (
                    <div key={i} className="flex gap-2 text-sm text-gray-300 bg-yellow-950/10 border border-yellow-900/20 rounded p-3">
                      <span className="text-yellow-500 mt-0.5">?</span>
                      <span>{p.description}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {activeTab === "reading" && (
          <div className="space-y-3">
            <p className="text-xs text-gray-500 mb-4">
              Suggested reading order to build understanding progressively
            </p>
            {landscape.reading_order.map((item, i) => {
              const paper = paperMap.get(item.arxiv_id);
              return (
                <div key={i} className="flex gap-3 items-start">
                  <div className="flex-shrink-0 w-7 h-7 rounded-full bg-blue-600 flex items-center justify-center text-xs font-bold text-white">
                    {i + 1}
                  </div>
                  <div className="flex-1">
                    <div className="text-sm text-gray-200">
                      {paper ? (
                        <a href={paper.arxiv_url} target="_blank" rel="noopener noreferrer" className="hover:text-blue-400 transition-colors">
                          {paper.title}
                        </a>
                      ) : (
                        item.arxiv_id
                      )}
                    </div>
                    <p className="text-xs text-gray-500 mt-0.5">{item.reason}</p>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
