'use client'

import { useState } from 'react'

const LIBRARIES = [
  { name: 'HR Policies', count: 128, enabled: true },
  { name: 'Employee Handbook', count: 96, enabled: true },
  { name: 'IT Policies', count: 74, enabled: true },
  { name: 'Benefits & Comp', count: 52, enabled: false },
  { name: 'Compliance', count: 63, enabled: true },
  { name: 'Finance', count: 41, enabled: false },
  { name: 'Archived', count: 18, enabled: false },
]

export default function DocumentLibraries() {
  const [libraries, setLibraries] = useState(LIBRARIES)

  const toggle = (index: number) => {
    setLibraries(prev =>
      prev.map((lib, i) => (i === index ? { ...lib, enabled: !lib.enabled } : lib))
    )
  }

  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex items-center justify-between mb-2">
        <span className="text-[10px] font-bold tracking-widest uppercase"
              style={{ color: '#6b7280' }}>
          DOCUMENT LIBRARIES
        </span>
        <button
          className="w-4 h-4 rounded flex items-center justify-center hover:opacity-80 transition-opacity"
          style={{ color: '#6b7280' }}
        >
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
            <line x1="12" y1="5" x2="12" y2="19"/>
            <line x1="5" y1="12" x2="19" y2="12"/>
          </svg>
        </button>
      </div>

      {libraries.map((lib, i) => (
        <div
          key={lib.name}
          className="flex items-center gap-3 py-1.5 px-2 rounded-md group cursor-pointer transition-all duration-150 hover:bg-gray-50"
          style={{ opacity: lib.enabled ? 1 : 0.6 }}
          onClick={() => toggle(i)}
        >
          {/* Folder icon */}
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8"
               style={{ color: lib.enabled ? '#4b5563' : '#9ca3af', flexShrink: 0 }}>
            <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/>
          </svg>

          <span className="flex-1 text-[13px] truncate" style={{ color: '#374151', fontWeight: 500 }}>
            {lib.name}
          </span>

          {/* Toggle */}
          <div
            className="w-7 h-[14px] rounded-full relative transition-all duration-200 shrink-0"
            style={{ background: lib.enabled ? 'var(--accent-green)' : '#e5e7eb' }}
          >
            <div
              className="absolute top-[2px] w-[10px] h-[10px] rounded-full bg-white transition-all duration-200 shadow-sm"
              style={{ left: lib.enabled ? '16px' : '2px' }}
            />
          </div>

          <span className="text-[11px] w-6 text-right font-medium" style={{ color: '#6b7280' }}>
            {lib.count}
          </span>
        </div>
      ))}
    </div>
  )
}
