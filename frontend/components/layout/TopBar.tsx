"use client";

import { Search, Bell, Plus, ChevronDown, Sun, Moon } from "lucide-react";
import { useTheme } from "next-themes";
import { useEffect, useState } from "react";

export function TopBar() {
  const { theme, setTheme, resolvedTheme } = useTheme();
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    setMounted(true);
  }, []);

  return (
    <header className="h-16 border-b border-border bg-background flex items-center justify-between px-6">
      <div className="flex items-center gap-6 flex-1">
        <div className="relative w-96">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted" />
          <input
            type="text"
            placeholder="Search across all organizational knowledge..."
            className="w-full bg-surface border border-border rounded py-2 pl-10 pr-4 text-sm text-foreground focus:outline-none focus:border-success transition-colors placeholder:text-muted"
          />
        </div>
      </div>

      <div className="flex items-center gap-4">
        <button className="flex items-center gap-2 text-sm text-foreground hover:text-foreground px-3 py-1.5 rounded hover:bg-surface transition-colors border border-transparent hover:border-border">
          <span>Global Enterprise</span>
          <ChevronDown className="w-4 h-4 text-muted" />
        </button>

        <div className="w-px h-6 bg-border"></div>

        <button className="flex items-center gap-1.5 bg-foreground text-background px-3 py-1.5 rounded text-sm font-medium hover:opacity-90 transition-opacity">
          <Plus className="w-4 h-4" />
          New Query
        </button>

        <button 
          onClick={() => setTheme(resolvedTheme === 'dark' ? 'light' : 'dark')}
          className="w-8 h-8 flex items-center justify-center rounded hover:bg-surface text-muted hover:text-foreground transition-colors"
        >
          {mounted && (
            resolvedTheme === 'dark' ? <Sun className="w-5 h-5" /> : <Moon className="w-5 h-5" />
          )}
        </button>

        <button className="w-8 h-8 flex items-center justify-center rounded hover:bg-surface text-muted hover:text-foreground transition-colors relative">
          <Bell className="w-5 h-5" />
          <span className="absolute top-1.5 right-1.5 w-2 h-2 bg-destructive rounded-full border-2 border-background"></span>
        </button>

        <button className="w-8 h-8 rounded-full bg-surface-elevated border border-border flex items-center justify-center text-xs font-semibold text-foreground">
          JD
        </button>
      </div>
    </header>
  );
}
