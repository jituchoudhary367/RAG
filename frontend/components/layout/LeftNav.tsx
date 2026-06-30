"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  BrainCircuit,
  Search,
  Database,
  FlaskConical,
  BarChart2,
  ShieldCheck,
  FolderTree,
  Settings,
  Hexagon
} from "lucide-react";
import clsx from "clsx";

const NAV_ITEMS = [
  { name: "Command Center", href: "/", icon: Activity },
  { name: "Knowledge Intelligence", href: "/knowledge", icon: BrainCircuit },
  { name: "Search Studio", href: "/search", icon: Search },
  { name: "Data Sources", href: "/sources", icon: Database },
  { name: "Evaluation Lab", href: "/evaluation", icon: FlaskConical },
  { name: "Observability", href: "/observability", icon: BarChart2 },
  { name: "Governance", href: "/governance", icon: ShieldCheck },
  { name: "Knowledge Graph", href: "/graph", icon: FolderTree },
];

const SECONDARY_NAV_ITEMS = [
  { name: "Workspace", href: "/workspace", icon: Hexagon },
  { name: "Admin", href: "/admin", icon: Settings },
];

export function LeftNav() {
  const pathname = usePathname();

  return (
    <aside className="w-64 border-r border-border bg-background h-full flex flex-col py-6">
      <div className="px-6 mb-10 flex items-center gap-3 text-foreground">
        <div className="w-8 h-8 bg-success rounded-sm flex items-center justify-center font-bold text-success-foreground">
          O
        </div>
        <span className="font-heading font-semibold text-xl tracking-tight">ORION</span>
      </div>

      <div className="flex-1 overflow-y-auto">
        <div className="mb-8">
          <div className="px-6 mb-3 text-[11px] font-mono tracking-wider text-muted uppercase">
            Platform
          </div>
          <nav className="flex flex-col gap-1 px-3">
            {NAV_ITEMS.map((item) => {
              const isActive = pathname === item.href;
              return (
                <Link
                  key={item.name}
                  href={item.href}
                  className={clsx(
                    "flex items-center gap-3 px-3 py-2 text-sm transition-colors",
                    isActive
                      ? "text-foreground font-medium"
                      : "text-muted font-normal hover:text-foreground"
                  )}
                >
                  {isActive ? (
                    <div className="w-2 h-2 rounded-full bg-[#F05C42] shrink-0" />
                  ) : (
                    <div className="w-2 h-2 shrink-0" />
                  )}
                  {item.name}
                </Link>
              );
            })}
          </nav>
        </div>

        <div>
          <div className="px-6 mb-3 text-[11px] font-mono tracking-wider text-muted uppercase">
            Settings
          </div>
          <nav className="flex flex-col gap-1 px-3">
            {SECONDARY_NAV_ITEMS.map((item) => {
              const isActive = pathname === item.href;
              return (
                <Link
                  key={item.name}
                  href={item.href}
                  className={clsx(
                    "flex items-center gap-3 px-3 py-2 text-sm transition-colors",
                    isActive
                      ? "text-foreground font-medium"
                      : "text-muted font-normal hover:text-foreground"
                  )}
                >
                  {isActive ? (
                    <div className="w-2 h-2 rounded-full bg-[#F05C42] shrink-0" />
                  ) : (
                    <div className="w-2 h-2 shrink-0" />
                  )}
                  {item.name}
                </Link>
              );
            })}
          </nav>
        </div>
      </div>
    </aside>
  );
}
