'use client'

interface EvidenceSourcesProps {
  chunks: any[]
  onSelectChunk: (index: number) => void
  selectedChunk: number | null
}

function scoreColor(score: number): string {
  if (score >= 0.85) return '#c2410c' // High relevance orange
  if (score >= 0.70) return '#ea580c' // Mid relevance orange
  return '#ef4444' // Low relevance red
}

function scorePct(score: number): string {
  return `${Math.round(score * 100)}%`
}

export default function EvidenceSources({ chunks, onSelectChunk, selectedChunk }: EvidenceSourcesProps) {
  if (!chunks || chunks.length === 0) return null

  return (
    <div className="bg-white border border-gray-200 rounded-xl p-6 animate-fade-in-up shadow-sm">
      {/* Header */}
      <div className="flex items-center justify-between mb-5">
        <h3 className="text-[15px] font-bold text-gray-900">
          Evidence Sources
        </h3>
        <div className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-gray-500">
          Relevance
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
            <polyline points="6 9 12 15 18 9"/>
          </svg>
        </div>
      </div>

      {/* Evidence Grid */}
      <div className="grid grid-cols-2 gap-4">
        {chunks.slice(0, 4).map((chunk, i) => (
          <EvidenceCard
            key={chunk.chunk_id || i}
            rank={i + 1}
            chunk={chunk}
            isSelected={selectedChunk === i}
            onClick={() => onSelectChunk(i)}
          />
        ))}
      </div>
    </div>
  )
}

function EvidenceCard({
  rank, chunk, isSelected, onClick,
}: {
  rank: number; chunk: any; isSelected: boolean; onClick: () => void
}) {
  const score = chunk.final_score || chunk.vector_score || chunk.bm25_score || 0
  const color = scoreColor(score)

  return (
    <div
      onClick={onClick}
      className="p-5 rounded-xl cursor-pointer transition-all duration-150 active:scale-[0.99] border group"
      style={{
        background: isSelected ? '#f8fafc' : '#ffffff',
        borderColor: isSelected ? '#94a3b8' : '#e5e7eb',
        boxShadow: isSelected ? '0 4px 6px -1px rgba(0,0,0,0.05)' : 'none',
      }}
    >
      {/* Top row */}
      <div className="flex items-start justify-between mb-3">
        <div className="flex items-center gap-3">
          <span className="text-[13px] font-bold text-gray-400">
            {String(rank).padStart(2, '0')}
          </span>
          <div>
            <div className="text-[14px] font-bold text-gray-900 leading-tight group-hover:text-[#0f172a] transition-colors">
              {chunk.source || chunk.parent_doc || 'Document'}
            </div>
            <div className="text-[11px] mt-1 font-medium text-gray-500 uppercase tracking-wide">
              {chunk.section || 'Section'}{chunk.page ? ` • PAGE ${chunk.page}` : ''}
            </div>
          </div>
        </div>
        <span className="text-[15px] font-black tracking-tight" style={{ color }}>
          {scorePct(score)}
        </span>
      </div>

      {/* Excerpt */}
      <p className="text-[13px] leading-relaxed mb-4 line-clamp-3 text-gray-600">
        {chunk.chunk_text || ''}
      </p>

      {/* View Source */}
      <button
        className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider transition-opacity hover:opacity-70"
        style={{ color: '#0f172a' }}
      >
        View Source
        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
          <path d="M5 12h14M12 5l7 7-7 7"/>
        </svg>
      </button>
    </div>
  )
}
