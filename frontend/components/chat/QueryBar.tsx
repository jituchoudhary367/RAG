'use client'

import { useRef, useState } from 'react'

interface QueryBarProps {
  onSubmit: (query: string, workspace: string) => void
  isLoading: boolean
}

const WORKSPACES = ['HR & Policies', 'IT Policies', 'Compliance', 'Finance', 'All Workspaces']

export default function QueryBar({ onSubmit, isLoading }: QueryBarProps) {
  const [query, setQuery] = useState('')
  const [workspace, setWorkspace] = useState('HR & Policies')
  const [showWsDropdown, setShowWsDropdown] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  const handleSubmit = () => {
    if (!query.trim() || isLoading) return
    onSubmit(query.trim(), workspace)
  }

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) handleSubmit()
    if (e.key === 'Enter' && !e.shiftKey) handleSubmit()
  }

  return (
    <div className="flex items-center gap-3 px-6 py-4 border-b bg-white border-gray-200">
      {/* Search Input */}
      <div className="flex-1 flex items-center gap-3 px-4 py-3 rounded-lg border border-gray-200 bg-[#f9fafb] focus-within:bg-white focus-within:ring-2 focus-within:ring-blue-100 focus-within:border-blue-400 transition-all duration-200">
        <input
          ref={inputRef}
          value={query}
          onChange={e => setQuery(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="What is the company policy on remote work and how many days per week are allowed?"
          className="flex-1 bg-transparent text-[14px] text-gray-900 outline-none placeholder:text-gray-400 font-medium"
          disabled={isLoading}
        />
        <span className="text-[11px] font-semibold text-gray-400 px-2 py-1 rounded bg-white border border-gray-200 shadow-sm">
          ⌘ K
        </span>
      </div>

      {/* Options button */}
      <button className="w-11 h-11 rounded-lg flex items-center justify-center transition-all duration-150 border border-gray-200 bg-white hover:bg-gray-50 text-gray-500">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
          <circle cx="12" cy="12" r="1.5"/><circle cx="19" cy="12" r="1.5"/><circle cx="5" cy="12" r="1.5"/>
        </svg>
      </button>

      {/* Ask Button */}
      <button
        onClick={handleSubmit}
        disabled={!query.trim() || isLoading}
        className="flex items-center gap-2 px-6 py-3 rounded-lg text-[14px] font-semibold transition-all duration-150 active:scale-95 disabled:opacity-50 disabled:cursor-not-allowed bg-[#0f172a] text-white hover:bg-black"
      >
        {isLoading ? (
          <div className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin-slow" />
        ) : (
          <span>Ask</span>
        )}
        {!isLoading && (
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
            <path d="M5 12h14M12 5l7 7-7 7"/>
          </svg>
        )}
      </button>

      {/* Workspace Selector */}
      <div className="relative ml-2 pl-4 border-l border-gray-200">
        <button
          onClick={() => setShowWsDropdown(v => !v)}
          className="flex items-center gap-2 px-3 py-2 rounded-md text-[13px] font-medium transition-all duration-150 border border-gray-200 bg-white hover:bg-gray-50 text-gray-700 min-w-[140px]"
        >
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/>
          </svg>
          <span className="flex-1 text-left truncate">{workspace}</span>
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
            <polyline points="6 9 12 15 18 9"/>
          </svg>
        </button>

        {showWsDropdown && (
          <div className="absolute right-0 top-full mt-2 w-48 rounded-lg overflow-hidden z-50 animate-fade-in-up bg-white border border-gray-200 shadow-lg">
            {WORKSPACES.map(ws => (
              <button
                key={ws}
                onClick={() => { setWorkspace(ws); setShowWsDropdown(false) }}
                className="w-full text-left px-4 py-2.5 text-[13px] font-medium transition-all duration-100 hover:bg-gray-50 text-gray-700"
                style={{
                  background: workspace === ws ? '#f9fafb' : 'transparent',
                  color: workspace === ws ? '#111827' : '#374151',
                }}
              >
                {ws}
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Notifications & Avatar */}
      <button className="w-10 h-10 rounded-full flex items-center justify-center text-gray-400 hover:text-gray-600 transition-colors ml-1">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
          <path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9M13.73 21a2 2 0 0 1-3.46 0"/>
        </svg>
      </button>
      <div className="w-10 h-10 rounded-full flex items-center justify-center text-[13px] font-bold text-white shrink-0 bg-gradient-to-br from-indigo-500 to-purple-600 shadow-sm border border-indigo-200">
        RV
      </div>
    </div>
  )
}
