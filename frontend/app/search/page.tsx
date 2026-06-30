"use client";

import { Search, FileText, ChevronRight, MessageSquare, AlertCircle, Maximize2, Shield } from "lucide-react";

export default function SearchStudio() {
  return (
    <div className="h-full flex flex-col">
      <header className="px-6 py-4 border-b border-border bg-background flex justify-between items-center shrink-0">
        <div>
          <h1 className="text-xl font-heading font-medium tracking-tight">Search Studio</h1>
        </div>
        <div className="flex gap-4 items-center">
          <span className="text-sm text-muted flex items-center gap-2">
            <Shield className="w-4 h-4 text-success" />
            Access Level: Executive
          </span>
        </div>
      </header>

      <div className="flex-1 flex overflow-hidden">
        {/* Left Panel: Retrieved Sources */}
        <div className="w-1/4 border-r border-border bg-background flex flex-col overflow-hidden">
          <div className="p-4 border-b border-border bg-surface">
            <h2 className="text-sm font-semibold text-muted uppercase tracking-wider mb-2">Retrieved Sources</h2>
            <div className="text-xs text-muted">Found 48 documents in 1.2s</div>
          </div>
          <div className="flex-1 overflow-y-auto p-4 space-y-3">
            {[
              { title: "Q3 2025 Financial Report.pdf", score: "98%", type: "PDF" },
              { title: "Engineering All-Hands Deck", score: "92%", type: "Slide" },
              { title: "SOC2 Compliance Guidelines", score: "88%", type: "Doc" },
              { title: "Project Phoenix Architecture", score: "81%", type: "Wiki" },
              { title: "HR Vacation Policy Update", score: "76%", type: "Doc" },
            ].map((doc, i) => (
              <div key={i} className="p-3 bg-surface border border-border rounded cursor-pointer hover:border-success transition-colors">
                <div className="flex justify-between items-start mb-2">
                  <div className="flex items-center gap-2">
                    <FileText className="w-4 h-4 text-muted" />
                    <span className="text-sm font-medium text-foreground truncate max-w-[150px]">{doc.title}</span>
                  </div>
                  <span className="text-xs font-mono text-success bg-success/10 px-1.5 py-0.5 rounded">{doc.score}</span>
                </div>
                <div className="text-xs text-muted flex justify-between">
                  <span>Type: {doc.type}</span>
                  <span className="text-primary hover:underline flex items-center">View <ChevronRight className="w-3 h-3" /></span>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Center Panel: Conversation / Workspace */}
        <div className="w-2/4 flex flex-col bg-background">
          <div className="flex-1 p-6 overflow-y-auto space-y-6">
            <div className="flex gap-4">
              <div className="w-8 h-8 rounded bg-surface-elevated border border-border flex items-center justify-center shrink-0">
                <span className="text-xs font-semibold">JD</span>
              </div>
              <div className="flex-1 pt-1">
                <p className="text-foreground text-lg">What were our total infrastructure costs for Project Phoenix in Q3?</p>
              </div>
            </div>

            <div className="flex gap-4">
              <div className="w-8 h-8 rounded bg-success text-success-foreground flex items-center justify-center shrink-0">
                <span className="text-xs font-bold font-heading">O</span>
              </div>
              <div className="flex-1 bg-surface border border-border/50 rounded-2xl p-6">
                <div className="prose prose-invert max-w-none text-sm text-foreground leading-relaxed">
                  <p className="mb-4">Based on the retrieved financial documents, the total infrastructure costs for Project Phoenix in Q3 2025 were <strong>$1.42 million</strong>.</p>
                  <p className="mb-4">This cost is broken down into the following categories:</p>
                  <ul className="list-disc pl-5 mb-4 text-muted">
                    <li><span className="text-foreground">Compute (AWS EC2):</span> $850k <span className="text-primary cursor-pointer hover:underline">[1]</span></li>
                    <li><span className="text-foreground">Storage (S3):</span> $320k <span className="text-primary cursor-pointer hover:underline">[1]</span></li>
                    <li><span className="text-foreground">Vector Database (Qdrant Cloud):</span> $180k <span className="text-primary cursor-pointer hover:underline">[2]</span></li>
                    <li><span className="text-foreground">Network/Egress:</span> $70k <span className="text-primary cursor-pointer hover:underline">[1]</span></li>
                  </ul>
                  <div className="p-3 bg-surface-elevated border border-warning/30 rounded flex gap-3 mt-6">
                    <AlertCircle className="w-5 h-5 text-warning shrink-0" />
                    <p className="text-xs text-muted">This represents a 15% increase from Q2, primarily driven by scaling the vector database clusters in September.</p>
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div className="p-6 border-t border-border bg-surface">
            <div className="relative">
              <textarea 
                placeholder="Ask a follow-up question..."
                className="w-full bg-background border border-border rounded-lg p-4 pr-12 text-sm text-foreground resize-none focus:outline-none focus:border-success transition-colors placeholder:text-muted"
                rows={3}
              />
              <button className="absolute bottom-4 right-4 p-2 bg-success text-success-foreground rounded hover:opacity-90 transition-opacity">
                <MessageSquare className="w-4 h-4" />
              </button>
            </div>
          </div>
        </div>

        {/* Right Panel: Evidence Inspector */}
        <div className="w-1/4 border-l border-border bg-background flex flex-col">
          <div className="p-4 border-b border-border bg-surface flex justify-between items-center">
            <h2 className="text-sm font-semibold text-muted uppercase tracking-wider">Evidence Inspector</h2>
            <button className="text-muted hover:text-foreground transition-colors"><Maximize2 className="w-4 h-4" /></button>
          </div>
          
          <div className="flex-1 p-4 overflow-y-auto space-y-6">
            <div>
              <h3 className="text-xs font-semibold text-foreground mb-3 flex items-center gap-2">
                <span className="bg-primary text-primary-foreground w-5 h-5 rounded-full flex items-center justify-center text-[10px]">1</span>
                Q3 2025 Financial Report.pdf
              </h3>
              <div className="bg-surface border border-border rounded p-3 text-xs text-muted leading-relaxed relative">
                <div className="absolute -left-[1px] top-4 w-1 h-8 bg-success rounded-r"></div>
                "...Project Phoenix infrastructure scaling resulted in total Q3 expenditures of <span className="bg-success/20 text-success px-1 rounded">$1.42M</span>. Breakdown: AWS Compute $850k, Storage $320k, Network $70k..."
              </div>
              <div className="mt-2 grid grid-cols-2 gap-2">
                <div className="bg-surface-elevated px-2 py-1.5 rounded border border-border flex justify-between">
                  <span className="text-[10px] text-muted">Retrieval</span>
                  <span className="text-[10px] font-mono text-success">0.94</span>
                </div>
                <div className="bg-surface-elevated px-2 py-1.5 rounded border border-border flex justify-between">
                  <span className="text-[10px] text-muted">Rerank</span>
                  <span className="text-[10px] font-mono text-success">0.98</span>
                </div>
              </div>
            </div>

            <div>
              <h3 className="text-xs font-semibold text-foreground mb-3 flex items-center gap-2">
                <span className="bg-primary text-primary-foreground w-5 h-5 rounded-full flex items-center justify-center text-[10px]">2</span>
                Project Phoenix Architecture
              </h3>
              <div className="bg-surface border border-border rounded p-3 text-xs text-muted leading-relaxed relative">
                <div className="absolute -left-[1px] top-4 w-1 h-8 bg-success rounded-r"></div>
                "...migrating to Qdrant Cloud enterprise clusters in late August to handle the 400M vector milestone. Q3 billing for the vector store alone reached <span className="bg-success/20 text-success px-1 rounded">$180k</span>..."
              </div>
              <div className="mt-2 grid grid-cols-2 gap-2">
                <div className="bg-surface-elevated px-2 py-1.5 rounded border border-border flex justify-between">
                  <span className="text-[10px] text-muted">Retrieval</span>
                  <span className="text-[10px] font-mono text-success">0.89</span>
                </div>
                <div className="bg-surface-elevated px-2 py-1.5 rounded border border-border flex justify-between">
                  <span className="text-[10px] text-muted">Rerank</span>
                  <span className="text-[10px] font-mono text-success">0.91</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
