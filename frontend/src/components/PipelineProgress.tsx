"use client";

import { PipelineStep } from "@/types";

interface PipelineProgressProps {
  steps: PipelineStep[];
  extractionProgress?: { current: number; total: number };
}

const STEP_ICONS = ["1", "2", "3", "4"];

export default function PipelineProgress({ steps, extractionProgress }: PipelineProgressProps) {
  return (
    <div className="w-full max-w-2xl mx-auto">
      <div className="flex items-center justify-between">
        {steps.map((step, i) => (
          <div key={step.step} className="flex items-center flex-1">
            <div className="flex flex-col items-center gap-2">
              <div
                className={`w-10 h-10 rounded-full flex items-center justify-center text-sm font-bold transition-all duration-500 ${
                  step.status === "completed"
                    ? "bg-green-500 text-white"
                    : step.status === "running"
                    ? "bg-blue-500 text-white animate-pulse-dot"
                    : step.status === "error"
                    ? "bg-red-500 text-white"
                    : "bg-gray-800 text-gray-500 border border-gray-700"
                }`}
              >
                {step.status === "completed" ? (
                  <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
                  </svg>
                ) : (
                  STEP_ICONS[i]
                )}
              </div>
              <span
                className={`text-xs text-center max-w-[100px] ${
                  step.status === "running"
                    ? "text-blue-400"
                    : step.status === "completed"
                    ? "text-green-400"
                    : "text-gray-500"
                }`}
              >
                {step.name}
                {step.status === "running" && step.step === 3 && extractionProgress && (
                  <span className="block text-[10px] mt-0.5">
                    {extractionProgress.current}/{extractionProgress.total}
                  </span>
                )}
              </span>
            </div>
            {i < steps.length - 1 && (
              <div
                className={`flex-1 h-0.5 mx-2 mt-[-20px] transition-all duration-500 ${
                  step.status === "completed" ? "bg-green-500" : "bg-gray-800"
                }`}
              />
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
