import { CheckCircle2, XCircle, AlertTriangle, Play, ChevronRight } from "lucide-react";

export default function EvaluationLab() {
  return (
    <div className="p-8 pb-24 max-w-[1600px] mx-auto space-y-8">
      <header className="flex justify-between items-end mb-10">
        <div>
          <h1 className="text-4xl font-heading font-medium tracking-tight mb-2">Evaluation Lab</h1>
          <p className="text-muted text-sm">Measure and experiment with retrieval and answer quality.</p>
        </div>
        <div className="flex gap-4">
          <button className="flex items-center gap-2 bg-primary text-primary-foreground px-4 py-2 rounded text-sm font-medium hover:opacity-90 transition-opacity">
            <Play className="w-4 h-4 fill-current" />
            Run Benchmark
          </button>
        </div>
      </header>

      {/* Metrics Dashboard */}
      <div className="grid grid-cols-7 gap-4 mb-8">
        {[
          { label: "Recall@K", value: "0.89", color: "text-success" },
          { label: "MRR", value: "0.82", color: "text-success" },
          { label: "NDCG", value: "0.85", color: "text-success" },
          { label: "Faithfulness", value: "0.98", color: "text-success" },
          { label: "Relevancy", value: "0.92", color: "text-success" },
          { label: "Ctx Precision", value: "0.74", color: "text-warning" },
          { label: "Ctx Recall", value: "0.91", color: "text-success" },
        ].map((metric, i) => (
          <div key={i} className="bg-surface border border-border/50 rounded-2xl p-6 text-center">
            <div className="text-sm text-muted mb-2">{metric.label}</div>
            <div className={`font-mono text-2xl ${metric.color}`}>{metric.value}</div>
          </div>
        ))}
      </div>

      <div className="flex gap-6">
        {/* Left Side: Test Cases */}
        <div className="w-1/3 flex flex-col gap-4">
          <h2 className="font-heading text-lg">Failed Test Cases (3)</h2>
          {[
            { q: "What is the capital expense policy?", reason: "Low Context Precision", score: "0.62" },
            { q: "Explain the architecture of Orion.", reason: "Hallucination Detected", score: "0.45" },
            { q: "Who is responsible for SOC2?", reason: "Missing Expected Answer", score: "0.55" },
          ].map((tc, i) => (
            <div key={i} className={`p-4 rounded border cursor-pointer transition-colors ${i === 0 ? "bg-surface-elevated border-success" : "bg-surface border-border hover:border-muted"}`}>
              <div className="font-medium text-foreground mb-2">{tc.q}</div>
              <div className="flex justify-between items-center text-xs">
                <span className="flex items-center gap-1 text-warning"><AlertTriangle className="w-3 h-3" /> {tc.reason}</span>
                <span className="font-mono text-destructive">{tc.score}</span>
              </div>
            </div>
          ))}
        </div>

        {/* Right Side: Investigation Panel */}
        <div className="w-2/3 bg-surface border border-border/50 rounded-2xl flex flex-col overflow-hidden">
          <div className="p-6 border-b border-border bg-surface-elevated flex justify-between items-center">
            <h2 className="font-heading text-lg">Failure Investigation</h2>
            <span className="text-xs font-mono bg-warning/10 text-warning px-2 py-1 rounded border border-warning/20">TestCase-482</span>
          </div>

          <div className="p-6 space-y-6 overflow-y-auto">
            {/* Split Answers */}
            <div className="grid grid-cols-2 gap-6">
              <div>
                <h3 className="text-sm font-semibold text-muted uppercase tracking-wider mb-3 flex items-center gap-2">
                  <CheckCircle2 className="w-4 h-4 text-success" /> Expected Answer
                </h3>
                <div className="bg-background border border-border rounded p-4 text-sm text-foreground leading-relaxed">
                  The capital expense policy requires VP approval for any purchase over $10,000, and CFO approval for purchases over $50,000. Hardware requests must be routed through IT Procurement.
                </div>
              </div>
              <div>
                <h3 className="text-sm font-semibold text-muted uppercase tracking-wider mb-3 flex items-center gap-2">
                  <XCircle className="w-4 h-4 text-destructive" /> Generated Answer
                </h3>
                <div className="bg-background border border-destructive/30 rounded p-4 text-sm text-foreground leading-relaxed relative">
                  The capital expense policy states that employees can expense items up to $5,000 with manager approval. <span className="bg-destructive/20 text-destructive px-1 rounded underline decoration-destructive/50">Hardware requests can be made directly to vendors.</span>
                </div>
              </div>
            </div>

            {/* Judge Analysis */}
            <div>
              <h3 className="text-sm font-semibold text-muted uppercase tracking-wider mb-3">LLM-as-a-Judge Analysis</h3>
              <div className="bg-surface-elevated border border-border rounded p-4 text-sm">
                <p className="text-foreground mb-2"><strong>Verdict: FAIL (Hallucination)</strong></p>
                <p className="text-muted">The generated answer contradicts the retrieved evidence regarding hardware requests. The model hallucinated the statement that hardware requests can be made directly to vendors, whereas the source document explicitly states they must be routed through IT Procurement.</p>
              </div>
            </div>

            {/* Evidence Trace */}
            <div>
              <h3 className="text-sm font-semibold text-muted uppercase tracking-wider mb-3">Evidence Trace</h3>
              <div className="bg-background border border-border rounded p-4">
                <div className="flex items-center gap-2 mb-2">
                  <span className="bg-primary text-primary-foreground w-5 h-5 rounded-full flex items-center justify-center text-[10px]">1</span>
                  <span className="text-sm font-medium">Finance_Policies_2025.pdf</span>
                </div>
                <p className="text-xs text-muted pl-7">"...All IT hardware acquisitions are subject to the centralized purchasing protocol and must be routed through IT Procurement. Direct vendor purchases are strictly prohibited to maintain compliance..."</p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
