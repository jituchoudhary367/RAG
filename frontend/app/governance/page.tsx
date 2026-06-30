import { ShieldAlert, ShieldCheck, FileKey, History, Users, EyeOff } from "lucide-react";

const auditLogs = [
  { action: "Document Access Denied", user: "m.scott@enterprise.com", resource: "Q4_Merger_Draft_v2.pdf", time: "12 mins ago", severity: "High" },
  { action: "PII Detected & Redacted", user: "System", resource: "Customer_Feedback_Q3.csv", time: "45 mins ago", severity: "Medium" },
  { action: "Role Modified", user: "Admin", resource: "Analyst Group", time: "2 hours ago", severity: "Low" },
  { action: "Data Export", user: "j.doe@enterprise.com", resource: "250 Search Results", time: "5 hours ago", severity: "Medium" },
  { action: "New Collection Added", user: "d.schrute@enterprise.com", resource: "Farm Operations Wiki", time: "1 day ago", severity: "Low" },
];

export default function Governance() {
  return (
    <div className="p-8 pb-24 max-w-[1600px] mx-auto space-y-8">
      <header className="flex justify-between items-end mb-10">
        <div>
          <h1 className="text-4xl font-heading font-medium tracking-tight mb-2">Governance & Security</h1>
          <p className="text-muted text-sm">Control access, monitor compliance, and enforce enterprise policies.</p>
        </div>
        <div className="flex gap-4">
          <div className="text-right">
            <div className="text-sm text-muted mb-1">Compliance Status</div>
            <div className="text-3xl font-heading text-success flex items-center gap-2 justify-end">
              <ShieldCheck className="w-6 h-6" /> Passing
            </div>
          </div>
        </div>
      </header>

      <div className="grid grid-cols-3 gap-6 mb-8">
        <div className="bg-surface border border-border/50 rounded-2xl p-8">
          <div className="flex items-center gap-3 mb-4">
            <div className="p-2 bg-primary/10 rounded">
              <Users className="w-5 h-5 text-primary" />
            </div>
            <h2 className="font-heading text-lg text-foreground">Access Control (RBAC)</h2>
          </div>
          <p className="text-sm text-muted mb-4">Manage roles and workspace permissions.</p>
          <div className="space-y-2">
            <div className="flex justify-between text-sm text-foreground"><span>Active Roles</span><span className="font-mono">12</span></div>
            <div className="flex justify-between text-sm text-foreground"><span>Total Users</span><span className="font-mono">1,450</span></div>
            <div className="flex justify-between text-sm text-warning"><span>Pending Requests</span><span className="font-mono">8</span></div>
          </div>
        </div>

        <div className="bg-surface border border-border/50 rounded-2xl p-8">
          <div className="flex items-center gap-3 mb-4">
            <div className="p-2 bg-success/10 rounded">
              <EyeOff className="w-5 h-5 text-success" />
            </div>
            <h2 className="font-heading text-lg text-foreground">PII Detection</h2>
          </div>
          <p className="text-sm text-muted mb-4">Automated redaction of sensitive entities.</p>
          <div className="space-y-2">
            <div className="flex justify-between text-sm text-foreground"><span>Entities Scanned</span><span className="font-mono">12.4M</span></div>
            <div className="flex justify-between text-sm text-success"><span>Redacted Strings</span><span className="font-mono">45,210</span></div>
            <div className="flex justify-between text-sm text-foreground"><span>Active Patterns</span><span className="font-mono">SSN, CC, Email</span></div>
          </div>
        </div>

        <div className="bg-surface border border-border/50 rounded-2xl p-8">
          <div className="flex items-center gap-3 mb-4">
            <div className="p-2 bg-destructive/10 rounded">
              <FileKey className="w-5 h-5 text-destructive" />
            </div>
            <h2 className="font-heading text-lg text-foreground">Retention Policies</h2>
          </div>
          <p className="text-sm text-muted mb-4">Automated document lifecycle management.</p>
          <div className="space-y-2">
            <div className="flex justify-between text-sm text-foreground"><span>Docs Purged (30d)</span><span className="font-mono">1,240</span></div>
            <div className="flex justify-between text-sm text-foreground"><span>Legal Holds</span><span className="font-mono text-destructive">3 Active</span></div>
            <div className="flex justify-between text-sm text-foreground"><span>Default Retention</span><span className="font-mono">7 Years</span></div>
          </div>
        </div>
      </div>

      {/* Audit Logs */}
      <div className="bg-surface border border-border/50 rounded-2xl overflow-hidden flex flex-col h-[400px]">
        <div className="px-6 py-4 border-b border-border bg-surface-elevated flex justify-between items-center shrink-0">
          <div className="flex items-center gap-2">
            <History className="w-4 h-4 text-muted" />
            <h2 className="font-heading text-lg">System Audit Logs</h2>
          </div>
          <div className="flex gap-2">
            <input type="text" placeholder="Filter logs..." className="bg-background border border-border rounded px-3 py-1 text-sm text-foreground focus:outline-none focus:border-success" />
            <button className="bg-surface-elevated hover:bg-surface text-xs px-3 rounded transition-colors border border-border">Export CSV</button>
          </div>
        </div>
        
        <div className="flex-1 overflow-y-auto p-4 space-y-2">
          {auditLogs.map((log, i) => (
            <div key={i} className="flex items-center justify-between p-3 bg-background border border-border rounded hover:border-muted transition-colors">
              <div className="flex items-center gap-4">
                <div className="w-2 h-2 rounded-full" style={{ backgroundColor: log.severity === 'High' ? 'var(--destructive)' : log.severity === 'Medium' ? 'var(--warning)' : 'var(--muted)' }}></div>
                <div>
                  <div className="text-sm font-medium text-foreground">{log.action}</div>
                  <div className="text-xs text-muted flex gap-2">
                    <span>User: <span className="font-mono text-foreground">{log.user}</span></span>
                    <span>•</span>
                    <span>Resource: {log.resource}</span>
                  </div>
                </div>
              </div>
              <div className="text-xs text-muted font-mono">{log.time}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
