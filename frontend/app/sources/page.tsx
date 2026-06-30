import { Server, CheckCircle2, XCircle, AlertCircle, RefreshCw, Power } from "lucide-react";

const sources = [
  { name: "Confluence Server", type: "Wiki", docs: "12,405", lastSync: "10 mins ago", status: "Healthy", state: "Active" },
  { name: "SharePoint Global", type: "Document Management", docs: "89,120", lastSync: "1 hour ago", status: "Healthy", state: "Active" },
  { name: "Slack Enterprise Grid", type: "Communications", docs: "2.1M", lastSync: "3 hours ago", status: "Warning", state: "Active", issue: "Rate limits detected on 2 channels" },
  { name: "Jira Cloud", type: "Ticketing", docs: "450k", lastSync: "12 hours ago", status: "Healthy", state: "Active" },
  { name: "PostgreSQL (Prod)", type: "Database", docs: "3.2M rows", lastSync: "1 day ago", status: "Healthy", state: "Paused" },
  { name: "AWS S3 Archives", type: "Object Storage", docs: "18,400", lastSync: "2 days ago", status: "Error", state: "Failed", issue: "Invalid IAM credentials" },
  { name: "Notion HQ", type: "Wiki", docs: "5,302", lastSync: "45 mins ago", status: "Healthy", state: "Active" },
  { name: "Zendesk Support", type: "Ticketing", docs: "1.2M", lastSync: "5 mins ago", status: "Healthy", state: "Active" },
];

export default function DataSources() {
  return (
    <div className="p-8 pb-24 max-w-[1600px] mx-auto space-y-8">
      <header className="flex justify-between items-end mb-10">
        <div>
          <h1 className="text-4xl font-heading font-medium tracking-tight mb-2">Data Sources</h1>
          <p className="text-muted text-sm">Manage enterprise knowledge ingestion pipelines and connectors.</p>
        </div>
        <div className="flex gap-4">
          <button className="bg-foreground text-background px-4 py-2 rounded text-sm font-medium hover:opacity-90 transition-opacity">
            + Add Connector
          </button>
        </div>
      </header>

      <div className="grid grid-cols-4 gap-6 mb-8">
        <div className="bg-surface border border-border/50 rounded-2xl p-6">
          <div className="text-sm text-muted mb-2">Active Pipelines</div>
          <div className="text-3xl font-heading text-foreground">24</div>
        </div>
        <div className="bg-surface border border-border/50 rounded-2xl p-6">
          <div className="text-sm text-muted mb-2">Documents Ingested (24h)</div>
          <div className="text-3xl font-heading text-success">+142k</div>
        </div>
        <div className="bg-surface border border-border/50 rounded-2xl p-6">
          <div className="text-sm text-muted mb-2">Failed Jobs</div>
          <div className="text-3xl font-heading text-destructive">3</div>
        </div>
        <div className="bg-surface border border-border/50 rounded-2xl p-6">
          <div className="text-sm text-muted mb-2">Avg Sync Latency</div>
          <div className="text-3xl font-heading text-foreground">45s</div>
        </div>
      </div>

      <div className="bg-surface border border-border/50 rounded-2xl overflow-hidden">
        <div className="px-6 py-4 border-b border-border bg-surface-elevated flex justify-between items-center">
          <h2 className="font-heading text-lg">Connected Systems</h2>
          <div className="text-sm text-muted">Showing {sources.length} connectors</div>
        </div>
        
        <table className="w-full text-left border-collapse">
          <thead>
            <tr className="border-b border-border text-muted text-sm">
              <th className="px-6 py-4 font-normal">Source Name</th>
              <th className="px-6 py-4 font-normal">Type</th>
              <th className="px-6 py-4 font-normal">Documents</th>
              <th className="px-6 py-4 font-normal">Last Sync</th>
              <th className="px-6 py-4 font-normal">Status</th>
              <th className="px-6 py-4 font-normal text-right">Actions</th>
            </tr>
          </thead>
          <tbody className="text-sm">
            {sources.map((src, i) => (
              <tr key={i} className="border-b border-border hover:bg-surface-elevated transition-colors group">
                <td className="px-6 py-4">
                  <div className="flex items-center gap-3">
                    <Server className="w-4 h-4 text-muted" />
                    <div>
                      <div className="font-medium text-foreground">{src.name}</div>
                      {src.issue && <div className="text-xs text-destructive mt-1">{src.issue}</div>}
                    </div>
                  </div>
                </td>
                <td className="px-6 py-4 text-muted">{src.type}</td>
                <td className="px-6 py-4 font-mono">{src.docs}</td>
                <td className="px-6 py-4 text-muted">{src.lastSync}</td>
                <td className="px-6 py-4">
                  <div className="flex items-center gap-1.5">
                    {src.status === "Healthy" && <CheckCircle2 className="w-4 h-4 text-success" />}
                    {src.status === "Warning" && <AlertCircle className="w-4 h-4 text-warning" />}
                    {src.status === "Error" && <XCircle className="w-4 h-4 text-destructive" />}
                    <span className={
                      src.status === "Healthy" ? "text-success" : 
                      src.status === "Warning" ? "text-warning" : "text-destructive"
                    }>{src.status}</span>
                  </div>
                </td>
                <td className="px-6 py-4 text-right">
                  <div className="flex items-center justify-end gap-3 opacity-0 group-hover:opacity-100 transition-opacity">
                    <button className="text-muted hover:text-foreground" title="Sync Now"><RefreshCw className="w-4 h-4" /></button>
                    <button className="text-muted hover:text-destructive" title="Pause Connector"><Power className="w-4 h-4" /></button>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
