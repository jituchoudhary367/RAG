import { LayoutGrid, List, Network, MoreHorizontal, ShieldAlert, ShieldCheck } from "lucide-react";

const collections = [
  { name: "Engineering Wiki", count: "12,405", fresh: 98, lastSync: "2 mins ago", quality: "High", access: "Internal", sensitive: false },
  { name: "HR Policies & Benefits", count: "342", fresh: 100, lastSync: "1 hour ago", quality: "Very High", access: "Public", sensitive: false },
  { name: "Q3 Financials", count: "89", fresh: 100, lastSync: "12 hours ago", quality: "Perfect", access: "Restricted", sensitive: true },
  { name: "Customer Support Logs", count: "2.1M", fresh: 85, lastSync: "45 mins ago", quality: "Medium", access: "Internal", sensitive: true },
  { name: "Marketing Assets", count: "4,102", fresh: 92, lastSync: "3 hours ago", quality: "High", access: "Internal", sensitive: false },
  { name: "Legal Contracts", count: "1,204", fresh: 99, lastSync: "1 day ago", quality: "Very High", access: "Restricted", sensitive: true },
];

export default function KnowledgeIntelligence() {
  return (
    <div className="p-8 pb-24 max-w-[1600px] mx-auto space-y-8">
      <header className="flex justify-between items-end mb-10">
        <div>
          <h1 className="text-4xl font-heading font-medium tracking-tight mb-2">Knowledge Intelligence</h1>
          <p className="text-muted text-sm">Explore, manage, and audit organizational knowledge collections.</p>
        </div>
        <div className="flex gap-2 bg-surface p-1 rounded border border-border">
          <button className="p-2 bg-surface-elevated text-foreground rounded shadow-sm"><LayoutGrid className="w-4 h-4" /></button>
          <button className="p-2 text-muted hover:text-foreground rounded"><List className="w-4 h-4" /></button>
          <button className="p-2 text-muted hover:text-foreground rounded"><Network className="w-4 h-4" /></button>
        </div>
      </header>

      <div className="grid grid-cols-3 gap-6">
        {collections.map((col, i) => (
          <div key={i} className="bg-surface border border-border/50 rounded-2xl p-8 hover:border-success/50 transition-colors cursor-pointer group">
            <div className="flex justify-between items-start mb-4">
              <h3 className="font-heading text-lg text-foreground group-hover:text-success transition-colors">{col.name}</h3>
              <button className="text-muted hover:text-foreground">
                <MoreHorizontal className="w-4 h-4" />
              </button>
            </div>
            
            <div className="grid grid-cols-2 gap-4 mb-6">
              <div>
                <div className="text-xs text-muted mb-1">Documents</div>
                <div className="font-mono text-foreground">{col.count}</div>
              </div>
              <div>
                <div className="text-xs text-muted mb-1">Last Sync</div>
                <div className="font-mono text-foreground text-sm">{col.lastSync}</div>
              </div>
            </div>

            <div className="space-y-3 pt-4 border-t border-border">
              <div className="flex justify-between items-center text-sm">
                <span className="text-muted">Freshness Score</span>
                <span className={`font-mono ${col.fresh > 95 ? "text-success" : "text-warning"}`}>{col.fresh}%</span>
              </div>
              <div className="flex justify-between items-center text-sm">
                <span className="text-muted">Retrieval Quality</span>
                <span className="text-foreground">{col.quality}</span>
              </div>
              <div className="flex justify-between items-center text-sm">
                <span className="text-muted">Access Level</span>
                <span className="flex items-center gap-1.5">
                  {col.sensitive ? <ShieldAlert className="w-3.5 h-3.5 text-destructive" /> : <ShieldCheck className="w-3.5 h-3.5 text-success" />}
                  <span className={col.sensitive ? "text-destructive" : "text-muted"}>{col.access}</span>
                </span>
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
