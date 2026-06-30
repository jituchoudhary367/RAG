'use client'

import { useState } from 'react'

interface SourceViewerProps {
  chunk: any | null
  citations: any[]
}

const TABS = ['Source Viewer', 'Document Map', 'Metadata']

export default function SourceViewer({ chunk, citations }: SourceViewerProps) {
  const [activeTab, setActiveTab] = useState('Source Viewer')

  if (!chunk) return null

  const score = chunk.final_score || chunk.vector_score || 0
  const scorePct = Math.round(score * 100)

  return (
    <div className="flex flex-col w-[380px] shrink-0 border-l bg-[#fafafa] border-gray-200 overflow-hidden animate-slide-in-right">
      {/* Tabs */}
      <div className="flex px-4 pt-3 border-b border-gray-200">
        {TABS.map(tab => (
          <button
            key={tab}
            onClick={() => setActiveTab(tab)}
            className="px-4 py-3 text-[12px] font-bold tracking-wide transition-all duration-150 border-b-2"
            style={{
              borderColor: activeTab === tab ? '#ea580c' : 'transparent',
              color: activeTab === tab ? '#111827' : '#6b7280',
            }}
          >
            {tab}
          </button>
        ))}
      </div>

      <div className="flex-1 overflow-y-auto">
        {activeTab === 'Source Viewer' && (
          <SourceViewerContent chunk={chunk} scorePct={scorePct} />
        )}
        {activeTab === 'Metadata' && (
          <MetadataPanel chunk={chunk} citations={citations} />
        )}
        {activeTab === 'Document Map' && (
          <DocumentMapPanel chunk={chunk} />
        )}
      </div>
    </div>
  )
}

function SourceViewerContent({ chunk, scorePct }: { chunk: any; scorePct: number }) {
  return (
    <div className="p-6 flex flex-col gap-6">
      {/* Document Header */}
      <div className="flex items-start justify-between">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-lg flex items-center justify-center shrink-0 border border-gray-200 bg-white shadow-sm">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0f172a" strokeWidth="1.5">
              <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
              <polyline points="14 2 14 8 20 8"/>
            </svg>
          </div>
          <div>
            <div className="text-[14px] font-bold text-gray-900 leading-tight">
              {chunk.source || 'Document'}
            </div>
            <div className="text-[11px] font-medium text-gray-500 uppercase tracking-wide mt-1">
              {chunk.section || 'Section'}{chunk.page ? ` / Page ${chunk.page}` : ''}
            </div>
          </div>
        </div>
        <div className="flex items-center gap-1.5">
          <button className="w-8 h-8 rounded-md flex items-center justify-center hover:bg-gray-100 text-gray-500 transition-colors">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><polyline points="15 18 9 12 15 6"/></svg>
          </button>
          <button className="w-8 h-8 rounded-md flex items-center justify-center hover:bg-gray-100 text-gray-500 transition-colors">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><polyline points="9 18 15 12 9 6"/></svg>
          </button>
          <button className="w-8 h-8 rounded-md flex items-center justify-center hover:bg-gray-100 text-gray-500 transition-colors">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><circle cx="12" cy="12" r="1.5"/><circle cx="19" cy="12" r="1.5"/><circle cx="5" cy="12" r="1.5"/></svg>
          </button>
        </div>
      </div>

      {/* Text Content with highlight */}
      <div className="rounded-xl p-5 text-[13px] leading-[1.8] bg-white border border-gray-200 shadow-sm text-gray-700">
        <p>
          {chunk.chunk_text?.split(chunk.chunk_text?.slice(20, 60) || '').map((part: string, i: number) => (
            <span key={i}>
              {i === 1 ? (
                <mark className="highlight-orange">
                  {chunk.chunk_text?.slice(20, 60)}
                </mark>
              ) : null}
              {part}
            </span>
          )) || chunk.chunk_text}
        </p>
      </div>

      {/* Zoom / page controls */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#9ca3af" strokeWidth="2">
            <circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>
          </svg>
          <span className="text-[12px] font-medium text-gray-500">120%</span>
          <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="#9ca3af" strokeWidth="2.5">
            <polyline points="6 9 12 15 18 9"/>
          </svg>
        </div>
        <button className="w-8 h-8 rounded-md flex items-center justify-center hover:bg-gray-100 text-gray-500 transition-colors">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M8 3H5a2 2 0 0 0-2 2v3m18 0V5a2 2 0 0 0-2-2h-3m0 18h3a2 2 0 0 0 2-2v-3M3 16v3a2 2 0 0 0 2 2h3"/>
          </svg>
        </button>
      </div>

      {/* Source Details */}
      <div>
        <div className="text-[11px] font-bold mb-3 uppercase tracking-wider text-gray-500">
          Source Details
        </div>
        <div className="flex flex-col gap-2">
          {[
            ['Document', chunk.source || 'N/A'],
            ['Library', chunk.metadata?.workspace || 'Default'],
            ['Version', chunk.metadata?.version || 'v1'],
            ['Last Updated', 'May 15, 2024'],
            ['Content Type', 'Policy Document'],
            ['Owner', chunk.metadata?.author || 'N/A'],
          ].map(([label, value]) => (
            <div key={label} className="flex justify-between text-[12px]">
              <span className="text-gray-500 font-medium">{label}</span>
              <span className="text-gray-900 font-medium">{value}</span>
            </div>
          ))}
        </div>
      </div>

      {/* Relevance Breakdown Donut */}
      <RelevanceBreakdown scorePct={scorePct} />

      {/* Extracted Concepts */}
      <ExtractedConcepts text={chunk.chunk_text || ''} />

      {/* Open in KB button */}
      <button className="mt-2 flex items-center justify-center gap-2 w-full py-3 rounded-lg text-[13px] font-bold tracking-wide transition-all duration-150 border active:scale-95 bg-white border-gray-300 text-gray-700 hover:bg-gray-50 shadow-sm">
        Open in Knowledge Base
        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
          <path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6M15 3h6v6M10 14L21 3"/>
        </svg>
      </button>
    </div>
  )
}

function RelevanceBreakdown({ scorePct }: { scorePct: number }) {
  const circumference = 2 * Math.PI * 45
  const breakdown = [
    { label: 'Keyword Match', value: 92 },
    { label: 'Semantic Match', value: 94 },
    { label: 'Context Relevance', value: 96 },
    { label: 'Recency', value: 90 },
  ]

  return (
    <div className="mt-2">
      <div className="text-[11px] font-bold mb-4 uppercase tracking-wider text-gray-500">
        Relevance Breakdown
      </div>
      <div className="flex items-center gap-6">
        {/* Donut */}
        <div className="relative w-[84px] h-[84px] shrink-0">
          <svg viewBox="0 0 100 100" className="w-full h-full -rotate-90">
            <circle cx="50" cy="50" r="45" fill="none" stroke="#f3f4f6" strokeWidth="10"/>
            <circle
              cx="50" cy="50" r="45" fill="none"
              stroke="#ea580c" strokeWidth="10"
              strokeLinecap="round"
              strokeDasharray={circumference}
              strokeDashoffset={circumference - (circumference * scorePct) / 100}
              className="transition-all duration-700"
            />
          </svg>
          <div className="absolute inset-0 flex flex-col items-center justify-center">
            <span className="text-[18px] font-black text-gray-900 leading-none">{scorePct}%</span>
            <span className="text-[9px] font-bold uppercase tracking-wider text-gray-500 mt-1">Overall</span>
          </div>
        </div>

        {/* Breakdown list */}
        <div className="flex flex-col gap-2 flex-1">
          {breakdown.map(({ label, value }) => (
            <div key={label} className="flex items-center justify-between text-[12px]">
              <div className="flex items-center gap-2">
                <div className="w-1.5 h-1.5 rounded-full bg-[#ea580c]" />
                <span className="text-gray-600 font-medium">{label}</span>
              </div>
              <span className="text-gray-900 font-bold">{value}%</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

function ExtractedConcepts({ text }: { text: string }) {
  const words = text.toLowerCase().split(/\W+/).filter(w => w.length > 4)
  const freq: Record<string, number> = {}
  words.forEach(w => { freq[w] = (freq[w] || 0) + 1 })
  const concepts = Object.entries(freq)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 6)
    .map(([word]) => word)

  if (concepts.length === 0) return null

  return (
    <div className="mt-2">
      <div className="text-[11px] font-bold mb-3 uppercase tracking-wider text-gray-500">
        Extracted Concepts
      </div>
      <div className="flex flex-wrap gap-2">
        {concepts.map(concept => (
          <span
            key={concept}
            className="px-2.5 py-1 rounded-md text-[11px] font-medium bg-white border border-gray-200 text-gray-600 shadow-sm"
          >
            {concept}
          </span>
        ))}
      </div>
    </div>
  )
}

function MetadataPanel({ chunk, citations }: { chunk: any; citations: any[] }) {
  return (
    <div className="p-6 flex flex-col gap-4">
      <div className="text-[13px] font-bold text-gray-900">Document Metadata</div>
      <div className="flex flex-col gap-3">
        {Object.entries(chunk.metadata || {}).map(([k, v]) => (
          <div key={k} className="flex justify-between text-[12px]">
            <span className="text-gray-500 font-medium">{k}</span>
            <span className="text-gray-900 font-medium">{String(v)}</span>
          </div>
        ))}
      </div>
    </div>
  )
}

function DocumentMapPanel({ chunk }: { chunk: any }) {
  return (
    <div className="p-6">
      <div className="text-[13px] font-bold text-gray-900 mb-4">Document Structure</div>
      <div className="flex flex-col gap-2 text-[12px] font-medium text-gray-600">
        <div className="pl-0 flex items-center gap-2">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>
          {chunk.source || 'Document'}
        </div>
        <div className="pl-6 border-l-2 border-gray-200 ml-1.5 flex items-center gap-2 py-1">
          <div className="w-2 h-0.5 bg-gray-200" />
          {chunk.section || 'Section'}
        </div>
        {chunk.page && (
          <div className="pl-6 border-l-2 border-gray-200 ml-1.5 flex items-center gap-2 py-1">
            <div className="w-2 h-0.5 bg-gray-200" />
            Page {chunk.page}
          </div>
        )}
      </div>
    </div>
  )
}
