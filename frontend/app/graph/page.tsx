"use client";

import { useEffect, useState } from "react";
import dynamic from "next/dynamic";
import { FolderTree, Maximize2, Layers } from "lucide-react";
import { useTheme } from "next-themes";

// Dynamically import react-force-graph-2d to avoid SSR issues
const ForceGraph2D = dynamic(() => import("react-force-graph-2d"), { ssr: false });

const graphData = {
  nodes: [
    { id: "ORION", group: 1, val: 30, colorLight: "#008A2E", colorDark: "#3FB950" }, // Central
    
    // Departments
    { id: "Engineering", group: 2, val: 20, colorLight: "#1863dc", colorDark: "#1863dc" },
    { id: "Finance", group: 2, val: 18, colorLight: "#1863dc", colorDark: "#1863dc" },
    { id: "HR", group: 2, val: 15, colorLight: "#1863dc", colorDark: "#1863dc" },
    
    // Topics/Entities
    { id: "Project Phoenix", group: 3, val: 10, colorLight: "#B57B0E", colorDark: "#D29922" },
    { id: "Q3 Earnings", group: 3, val: 12, colorLight: "#B57B0E", colorDark: "#D29922" },
    { id: "SOC2 Compliance", group: 3, val: 14, colorLight: "#B57B0E", colorDark: "#D29922" },
    { id: "Onboarding Policy", group: 3, val: 8, colorLight: "#B57B0E", colorDark: "#D29922" },
    
    // Documents
    { id: "Architecture_v2.pdf", group: 4, val: 5, colorLight: "#75758A", colorDark: "#8A8A8A" },
    { id: "Q3_Report_Final.pdf", group: 4, val: 6, colorLight: "#75758A", colorDark: "#8A8A8A" },
    { id: "Security_Audit_2025.docx", group: 4, val: 7, colorLight: "#75758A", colorDark: "#8A8A8A" },
    { id: "Employee_Handbook.pdf", group: 4, val: 5, colorLight: "#75758A", colorDark: "#8A8A8A" },
  ],
  links: [
    { source: "ORION", target: "Engineering" },
    { source: "ORION", target: "Finance" },
    { source: "ORION", target: "HR" },
    { source: "Engineering", target: "Project Phoenix" },
    { source: "Engineering", target: "SOC2 Compliance" },
    { source: "Finance", target: "Q3 Earnings" },
    { source: "HR", target: "Onboarding Policy" },
    { source: "Project Phoenix", target: "Architecture_v2.pdf" },
    { source: "Q3 Earnings", target: "Q3_Report_Final.pdf" },
    { source: "SOC2 Compliance", target: "Security_Audit_2025.docx" },
    { source: "Onboarding Policy", target: "Employee_Handbook.pdf" },
    { source: "Finance", target: "Project Phoenix" },
    { source: "HR", target: "SOC2 Compliance" },
  ]
};

export default function KnowledgeGraph() {
  const [dimensions, setDimensions] = useState({ width: 800, height: 600 });
  const { theme, resolvedTheme } = useTheme();
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    setMounted(true);
    const updateDimensions = () => {
      const container = document.getElementById("graph-container");
      if (container) {
        setDimensions({
          width: container.clientWidth,
          height: container.clientHeight
        });
      }
    };
    
    updateDimensions();
    window.addEventListener("resize", updateDimensions);
    return () => window.removeEventListener("resize", updateDimensions);
  }, []);

  const isLight = mounted && resolvedTheme === 'light';

  return (
    <div className="h-full flex flex-col p-8 pb-8 max-w-[1600px] mx-auto">
      <header className="flex justify-between items-end mb-6 shrink-0">
        <div>
          <h1 className="text-4xl font-heading font-medium tracking-tight mb-2">Knowledge Graph</h1>
          <p className="text-muted text-sm">Interactive visualization of enterprise entities and relationships.</p>
        </div>
        <div className="flex gap-2">
          <button className="bg-surface border border-border text-foreground p-2 rounded hover:bg-surface-elevated transition-colors" title="Toggle Layers">
            <Layers className="w-5 h-5" />
          </button>
          <button className="bg-surface border border-border text-foreground p-2 rounded hover:bg-surface-elevated transition-colors" title="Fullscreen">
            <Maximize2 className="w-5 h-5" />
          </button>
        </div>
      </header>

      <div className="flex-1 bg-background border border-border rounded overflow-hidden relative flex" id="graph-container">
        {/* Left Sidebar Overlay */}
        <div className="absolute top-4 left-4 w-64 bg-surface/90 backdrop-blur border border-border rounded p-4 z-10">
          <h3 className="text-sm font-heading font-semibold mb-3 flex items-center gap-2 text-foreground">
            <FolderTree className="w-4 h-4 text-success" /> Graph Legend
          </h3>
          <ul className="space-y-3 text-xs text-foreground">
            <li className="flex items-center gap-2">
              <span className="w-3 h-3 rounded-full bg-success"></span> Central Hub
            </li>
            <li className="flex items-center gap-2">
              <span className="w-3 h-3 rounded-full bg-primary"></span> Departments
            </li>
            <li className="flex items-center gap-2">
              <span className="w-3 h-3 rounded-full bg-warning"></span> Topics / Entities
            </li>
            <li className="flex items-center gap-2">
              <span className="w-3 h-3 rounded-full bg-muted"></span> Documents
            </li>
          </ul>

          <div className="mt-6 border-t border-border pt-4">
            <h4 className="text-xs font-semibold text-muted uppercase tracking-wider mb-2">Selected Node</h4>
            <div className="text-muted text-xs italic">Hover or click a node to inspect...</div>
          </div>
        </div>

        {/* Force Graph Canvas */}
        <div className="flex-1 cursor-crosshair">
          {mounted && (
            <ForceGraph2D
              width={dimensions.width}
              height={dimensions.height}
              graphData={graphData}
              nodeLabel="id"
              nodeColor={(node: any) => isLight ? node.colorLight : node.colorDark}
              linkColor={() => isLight ? "rgba(229, 231, 235, 1)" : "rgba(34, 34, 34, 1)"} // border color
              backgroundColor={isLight ? "#FFFFFF" : "#0A0A0A"}
              nodeRelSize={6}
              linkWidth={1.5}
              // @ts-ignore
              nodeCanvasObject={(node, ctx, globalScale) => {
                const label = node.id as string;
                const fontSize = 12/globalScale;
                ctx.font = `${fontSize}px Sans-Serif`;
                const textWidth = ctx.measureText(label).width;
                const bckgDimensions = [textWidth, fontSize].map(n => n + fontSize * 0.2); 
                
                ctx.fillStyle = isLight ? 'rgba(255, 255, 255, 0.8)' : 'rgba(10, 10, 10, 0.8)';
                ctx.fillRect(
                  (node.x || 0) - bckgDimensions[0] / 2, 
                  (node.y || 0) - bckgDimensions[1] / 2, 
                  bckgDimensions[0], 
                  bckgDimensions[1]
                );
                
                ctx.textAlign = 'center';
                ctx.textBaseline = 'middle';
                const nodeColor = isLight ? (node as any).colorLight : (node as any).colorDark;
                ctx.fillStyle = nodeColor;
                ctx.fillText(label, node.x || 0, node.y || 0);
                
                node.__bckgDimensions = bckgDimensions; 
              }}
              nodePointerAreaPaint={(node, color, ctx) => {
                ctx.fillStyle = color;
                const bckgDimensions = node.__bckgDimensions as number[];
                bckgDimensions && ctx.fillRect(
                  (node.x || 0) - bckgDimensions[0] / 2, 
                  (node.y || 0) - bckgDimensions[1] / 2, 
                  bckgDimensions[0], 
                  bckgDimensions[1]
                );
              }}
            />
          )}
        </div>
      </div>
    </div>
  );
}
