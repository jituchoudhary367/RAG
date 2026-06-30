'use client'

import { useState } from 'react'

interface SynthesizedAnswerProps {
  answer: string
  confidence: number
  decision: string
}

export default function SynthesizedAnswer({ answer, confidence, decision }: SynthesizedAnswerProps) {
  const [feedback, setFeedback] = useState<'yes' | 'review' | 'no' | null>(null)
  const isRefusal = decision === 'refuse'

  return (
    <div className="bg-white border border-gray-200 rounded-xl p-8 animate-fade-in-up shadow-sm">
      {/* Header */}
      <div className="flex items-center justify-between mb-6">
        <h2 className="text-2xl font-serif font-semibold text-gray-900">
          Synthesized Answer
        </h2>
        <div className="flex items-center gap-2">
          <div className="flex items-center gap-1.5 px-3 py-1.5 rounded-full border border-green-200 bg-green-50 text-green-700 text-[11px] font-bold tracking-wide">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round">
              <polyline points="20 6 9 17 4 12"/>
            </svg>
            {isRefusal ? 'REFUSED' : `${Math.round(confidence * 100)}% Confidence`}
          </div>
        </div>
      </div>

      {/* Answer */}
      <div className="mb-6">
        <p
          className="text-[15px] leading-relaxed text-gray-700"
          dangerouslySetInnerHTML={{ __html: formatAnswer(answer) }}
        />
      </div>

      {/* Divider */}
      <div className="w-full h-px bg-gray-100 my-6" />

      {/* Key Points */}
      {!isRefusal && (
        <KeyPoints answer={answer} />
      )}

      {/* Feedback Row */}
      <div className="flex items-center gap-4 mt-8 pt-6 border-t border-gray-100">
        <span className="text-[13px] font-medium text-gray-500">
          Was this answer helpful?
        </span>
        <div className="flex items-center gap-2">
          <FeedbackButton
            label="Yes"
            active={feedback === 'yes'}
            onClick={() => setFeedback('yes')}
          />
          <FeedbackButton
            label="Needs Review"
            active={feedback === 'review'}
            onClick={() => setFeedback('review')}
          />
          <FeedbackButton
            label="I don't know"
            active={feedback === 'no'}
            onClick={() => setFeedback('no')}
          />
        </div>
      </div>
    </div>
  )
}

function KeyPoints({ answer }: { answer: string }) {
  const sentences = answer.split('. ').filter(s => s.length > 20).slice(0, 3)
  if (sentences.length < 2) return null

  return (
    <div className="mb-2 bg-[#f9fafb] border border-gray-100 rounded-lg p-5">
      <h3 className="text-[12px] font-bold uppercase tracking-wider text-gray-500 mb-3">
        KEY POINTS
      </h3>
      <ul className="flex flex-col gap-2">
        {sentences.map((sentence, i) => (
          <li key={i} className="flex items-start gap-3 text-[14px] text-gray-700">
            <span className="w-1.5 h-1.5 rounded-full mt-2 shrink-0 bg-[#0f172a]" />
            <span className="leading-relaxed">{sentence.replace(/^[-•]\s*/, '')}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}

function FeedbackButton({
  label, active, onClick,
}: {
  label: string; active: boolean; onClick: () => void;
}) {
  return (
    <button
      onClick={onClick}
      className="px-4 py-2 rounded-md text-[13px] font-medium transition-all duration-150 border active:scale-95"
      style={{
        background: active ? '#f3f4f6' : '#ffffff',
        borderColor: active ? '#d1d5db' : '#e5e7eb',
        color: active ? '#111827' : '#6b7280',
        boxShadow: active ? 'inset 0 2px 4px rgba(0,0,0,0.05)' : '0 1px 2px rgba(0,0,0,0.05)',
      }}
    >
      {label}
    </button>
  )
}

function formatAnswer(text: string): string {
  // Bold any quoted phrases and underline key terms to simulate the styling in the screenshot
  return text
    .replace(/\b(\d+)\s+(days?|weeks?|months?|hours?)\b/g, '<strong style="color: #111827">$1 $2</strong>')
    .replace(/\b(must|required|mandatory|allowed|permitted)\b/gi, '<u style="text-decoration-color: #cbd5e1; text-underline-offset: 4px; color: #111827; font-weight: 500;">$1</u>')
}
