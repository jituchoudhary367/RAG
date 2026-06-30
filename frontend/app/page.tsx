"use client";

import { Activity, ArrowUpRight, ArrowDownRight, Database, Zap, AlertTriangle, CheckCircle2, Clock } from "lucide-react";
import { AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from "recharts";
import { useTheme } from "next-themes";
import { useEffect, useState } from "react";

const performanceData = [
  { time: "08:00", queries: 120, latency: 150 },
  { time: "09:00", queries: 350, latency: 180 },
  { time: "10:00", queries: 800, latency: 220 },
  { time: "11:00", queries: 1200, latency: 250 },
  { time: "12:00", queries: 950, latency: 190 },
  { time: "13:00", queries: 1100, latency: 210 },
  { time: "14:00", queries: 1400, latency: 280 },
];

export default function CommandCenter() {
  const { theme, resolvedTheme } = useTheme();
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    setMounted(true);
  }, []);

  const getSuccessColor = () => mounted && resolvedTheme === 'light' ? '#008A2E' : '#3FB950';

  return (
    <div className="p-8 pb-24 max-w-[1600px] mx-auto space-y-8">
      <header className="flex justify-between items-end mb-10">
        <div>
          <h1 className="text-4xl font-heading font-medium tracking-tight mb-2">Command Center</h1>
          <p className="text-muted text-sm">Executive overview of the enterprise knowledge ecosystem.</p>
        </div>
        <div className="flex gap-4">
          <div className="text-right">
            <div className="text-sm text-muted mb-1">Knowledge Health</div>
            <div className="text-3xl font-heading text-success">98.4%</div>
          </div>
        </div>
      </header>

      {/* Core Metrics Grid */}
      <section className="grid grid-cols-4 gap-4">
        {[
          { label: "Total Documents", value: "2.4M", trend: "+12k today", up: true, icon: Database },
          { label: "Active Collections", value: "148", trend: "+2 this week", up: true, icon: Activity },
          { label: "Retrieval Success", value: "96.2%", trend: "+0.4% this week", up: true, icon: Zap },
          { label: "Avg Latency", value: "214ms", trend: "-12ms this week", up: true, icon: Clock },
        ].map((metric, i) => (
          <div key={i} className="bg-surface border border-border/50 rounded-2xl p-6 relative overflow-hidden group">
            <div className="absolute top-0 right-0 p-5 opacity-10 group-hover:opacity-20 transition-opacity">
              <metric.icon className="w-16 h-16" />
            </div>
            <div className="relative z-10">
              <div className="text-sm font-medium text-muted mb-3">{metric.label}</div>
              <div className="text-4xl font-heading tracking-tight text-foreground mb-3">{metric.value}</div>
              <div className={`text-xs font-medium flex items-center gap-1 ${metric.up ? "text-success" : "text-destructive"}`}>
                {metric.up ? <ArrowUpRight className="w-3 h-3" /> : <ArrowDownRight className="w-3 h-3" />}
                {metric.trend}
              </div>
            </div>
          </div>
        ))}
      </section>

      {/* Secondary Metrics */}
      <section className="grid grid-cols-4 gap-4">
        <div className="bg-surface border border-border/50 rounded-2xl p-5 flex justify-between items-center">
          <span className="text-sm text-muted">Embedding Coverage</span>
          <span className="font-heading text-lg">99.8%</span>
        </div>
        <div className="bg-surface border border-border/50 rounded-2xl p-5 flex justify-between items-center">
          <span className="text-sm text-muted">Hallucination Rate</span>
          <span className="font-heading text-lg text-success">0.4%</span>
        </div>
        <div className="bg-surface border border-border/50 rounded-2xl p-5 flex justify-between items-center">
          <span className="text-sm text-muted">Failed Syncs</span>
          <span className="font-heading text-lg text-warning">3</span>
        </div>
        <div className="bg-surface border border-border/50 rounded-2xl p-5 flex justify-between items-center">
          <span className="text-sm text-muted">Monthly Cost</span>
          <span className="font-heading text-lg">$4,280</span>
        </div>
      </section>

      <div className="grid grid-cols-3 gap-6 pt-4">
        {/* Main Chart Area */}
        <div className="col-span-2 bg-surface border border-border/50 rounded-2xl p-8">
          <h2 className="text-xl font-heading mb-6 flex items-center justify-between">
            Live Retrieval Performance
            <span className="flex items-center gap-2 text-xs font-sans text-success bg-success/10 px-2 py-1 rounded border border-success/20">
              <span className="w-1.5 h-1.5 rounded-full bg-success animate-pulse"></span>
              Live System Nominal
            </span>
          </h2>
          <div className="h-[300px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={performanceData}>
                <defs>
                  <linearGradient id="colorQueries" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor={getSuccessColor()} stopOpacity={0.3} />
                    <stop offset="95%" stopColor={getSuccessColor()} stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" vertical={false} />
                <XAxis dataKey="time" stroke="var(--muted)" fontSize={12} tickLine={false} axisLine={false} />
                <YAxis stroke="var(--muted)" fontSize={12} tickLine={false} axisLine={false} />
                <Tooltip 
                  contentStyle={{ backgroundColor: "var(--surface-elevated)", border: "1px solid var(--border)", borderRadius: "4px" }}
                  itemStyle={{ color: "var(--foreground)" }}
                />
                <Area type="monotone" dataKey="queries" stroke={getSuccessColor()} strokeWidth={2} fillOpacity={1} fill="url(#colorQueries)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Right Column */}
        <div className="space-y-6">
          {/* Top Queries */}
          <div className="bg-surface border border-border/50 rounded-2xl p-8">
            <h2 className="text-lg font-heading mb-4">Top Queries (1h)</h2>
            <ul className="space-y-3">
              {[
                { q: "Q3 Earnings Report 2026", count: 48 },
                { q: "Engineering Onboarding Guide", count: 32 },
                { q: "Security Compliance SOC2", count: 28 },
                { q: "HR Vacation Policy Update", count: 21 },
                { q: "API Rate Limits", count: 15 },
              ].map((item, i) => (
                <li key={i} className="flex justify-between items-center text-sm">
                  <span className="text-foreground truncate pr-4">{item.q}</span>
                  <span className="text-muted font-mono text-xs bg-surface-elevated px-2 py-0.5 rounded border border-border">{item.count}</span>
                </li>
              ))}
            </ul>
          </div>

          {/* System Status */}
          <div className="bg-surface border border-border/50 rounded-2xl p-8">
            <h2 className="text-lg font-heading mb-4">System Status</h2>
            <ul className="space-y-4">
              {[
                { service: "PostgreSQL Database", status: "Healthy", icon: CheckCircle2, color: "text-success" },
                { service: "Qdrant Vector Store", status: "Healthy", icon: CheckCircle2, color: "text-success" },
                { service: "OpenAI Embeddings API", status: "Degraded", icon: AlertTriangle, color: "text-warning" },
                { service: "Confluence Sync", status: "Healthy", icon: CheckCircle2, color: "text-success" },
              ].map((sys, i) => (
                <li key={i} className="flex items-center gap-3">
                  <sys.icon className={`w-4 h-4 ${sys.color}`} />
                  <span className="text-sm flex-1">{sys.service}</span>
                  <span className={`text-xs font-mono ${sys.color}`}>{sys.status}</span>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
}
