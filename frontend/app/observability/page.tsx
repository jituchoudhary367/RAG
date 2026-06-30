"use client";

import { Activity, Zap, Server, BarChart2 } from "lucide-react";
import { AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, BarChart, Bar } from "recharts";
import { useTheme } from "next-themes";
import { useEffect, useState } from "react";

const timeSeriesData = [
  { time: "00:00", p95: 120, cost: 2.1, tokens: 15 },
  { time: "04:00", p95: 110, cost: 1.8, tokens: 12 },
  { time: "08:00", p95: 180, cost: 4.5, tokens: 35 },
  { time: "12:00", p95: 250, cost: 8.2, tokens: 68 },
  { time: "16:00", p95: 210, cost: 6.1, tokens: 45 },
  { time: "20:00", p95: 140, cost: 3.2, tokens: 22 },
];

export default function Observability() {
  const { theme, resolvedTheme } = useTheme();
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    setMounted(true);
  }, []);

  const getSuccessColor = () => mounted && resolvedTheme === 'light' ? '#008A2E' : '#3FB950';
  const getPrimaryColor = () => '#1863dc';
  const getWarningColor = () => mounted && resolvedTheme === 'light' ? '#B57B0E' : '#D29922';

  return (
    <div className="p-8 pb-24 max-w-[1600px] mx-auto space-y-8">
      <header className="flex justify-between items-end mb-10">
        <div>
          <h1 className="text-4xl font-heading font-medium tracking-tight mb-2">Observability</h1>
          <p className="text-muted text-sm">Monitor production RAG performance, latency, and economics.</p>
        </div>
        <div className="flex gap-2">
          <select className="bg-surface border border-border text-foreground text-sm rounded px-3 py-1.5 focus:outline-none">
            <option>Last 24 Hours</option>
            <option>Last 7 Days</option>
            <option>Last 30 Days</option>
          </select>
        </div>
      </header>

      {/* Top Metrics */}
      <div className="grid grid-cols-4 gap-6 mb-8">
        {[
          { label: "p95 Latency", value: "214ms", status: "Nominal", icon: Activity, color: "text-success" },
          { label: "Daily Token Usage", value: "4.2M", status: "+12%", icon: Zap, color: "text-warning" },
          { label: "Daily Cost", value: "$142.50", status: "Nominal", icon: BarChart2, color: "text-success" },
          { label: "Error Rate", value: "0.02%", status: "Nominal", icon: Server, color: "text-success" },
        ].map((metric, i) => (
          <div key={i} className="bg-surface border border-border/50 rounded-2xl p-6 flex justify-between items-center">
            <div>
              <div className="text-sm text-muted mb-1">{metric.label}</div>
              <div className="text-2xl font-heading text-foreground">{metric.value}</div>
            </div>
            <div className="text-right">
              <metric.icon className={`w-6 h-6 mb-2 ${metric.color} ml-auto`} />
              <div className="text-xs text-muted">{metric.status}</div>
            </div>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-2 gap-6">
        {/* Latency Chart */}
        <div className="bg-surface border border-border/50 rounded-2xl p-8">
          <h2 className="text-lg font-heading mb-6">P95 Latency (ms)</h2>
          <div className="h-[250px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={timeSeriesData}>
                <defs>
                  <linearGradient id="colorP95" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor={getPrimaryColor()} stopOpacity={0.3} />
                    <stop offset="95%" stopColor={getPrimaryColor()} stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" vertical={false} />
                <XAxis dataKey="time" stroke="var(--muted)" fontSize={12} tickLine={false} axisLine={false} />
                <YAxis stroke="var(--muted)" fontSize={12} tickLine={false} axisLine={false} />
                <Tooltip contentStyle={{ backgroundColor: "var(--surface-elevated)", border: "1px solid var(--border)", borderRadius: "4px" }} itemStyle={{ color: "var(--foreground)" }} />
                <Area type="monotone" dataKey="p95" stroke={getPrimaryColor()} strokeWidth={2} fillOpacity={1} fill="url(#colorP95)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Cost Chart */}
        <div className="bg-surface border border-border/50 rounded-2xl p-8">
          <h2 className="text-lg font-heading mb-6">Hourly Cost ($)</h2>
          <div className="h-[250px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={timeSeriesData}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" vertical={false} />
                <XAxis dataKey="time" stroke="var(--muted)" fontSize={12} tickLine={false} axisLine={false} />
                <YAxis stroke="var(--muted)" fontSize={12} tickLine={false} axisLine={false} />
                <Tooltip cursor={{fill: 'var(--surface-elevated)'}} contentStyle={{ backgroundColor: "var(--surface-elevated)", border: "1px solid var(--border)", borderRadius: "4px" }} itemStyle={{ color: "var(--foreground)" }} />
                <Bar dataKey="cost" fill={getSuccessColor()} radius={[2, 2, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Token Usage Chart */}
        <div className="bg-surface border border-border/50 rounded-2xl p-8">
          <h2 className="text-lg font-heading mb-6">Token Usage (Millions)</h2>
          <div className="h-[250px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={timeSeriesData}>
                <defs>
                  <linearGradient id="colorTokens" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor={getWarningColor()} stopOpacity={0.3} />
                    <stop offset="95%" stopColor={getWarningColor()} stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" vertical={false} />
                <XAxis dataKey="time" stroke="var(--muted)" fontSize={12} tickLine={false} axisLine={false} />
                <YAxis stroke="var(--muted)" fontSize={12} tickLine={false} axisLine={false} />
                <Tooltip contentStyle={{ backgroundColor: "var(--surface-elevated)", border: "1px solid var(--border)", borderRadius: "4px" }} itemStyle={{ color: "var(--foreground)" }} />
                <Area type="step" dataKey="tokens" stroke={getWarningColor()} strokeWidth={2} fillOpacity={1} fill="url(#colorTokens)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Traces Feed */}
        <div className="bg-surface border border-border/50 rounded-2xl p-8 flex flex-col">
          <h2 className="text-lg font-heading mb-4">Recent Slow Traces {'>'} 1000ms</h2>
          <div className="flex-1 overflow-y-auto space-y-3">
            {[
              { id: "trc_9a8b7c", latency: "1450ms", user: "jd@enterprise.com", step: "Generation" },
              { id: "trc_2x4y6z", latency: "1220ms", user: "system_batch", step: "Retrieval" },
              { id: "trc_5p1q8r", latency: "1105ms", user: "ak@enterprise.com", step: "Reranking" },
              { id: "trc_3m9n4b", latency: "1050ms", user: "jd@enterprise.com", step: "Generation" },
            ].map((trace, i) => (
              <div key={i} className="flex justify-between items-center p-3 bg-surface-elevated border border-border rounded">
                <div>
                  <div className="text-xs font-mono text-primary mb-1">{trace.id}</div>
                  <div className="text-xs text-muted">{trace.user}</div>
                </div>
                <div className="text-right">
                  <div className="text-sm text-warning font-mono">{trace.latency}</div>
                  <div className="text-[10px] text-muted uppercase">{trace.step}</div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
