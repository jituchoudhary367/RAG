'use client'

interface PipelineStepsProps {
  currentStep: 'idle' | 'retrieval' | 'synthesizing' | 'answering' | 'done'
}

const STEPS = [
  { id: 'retrieval', label: '01 RETRIEVAL', sub: 'Searching knowledge base' },
  { id: 'synthesizing', label: '02 SYNTHESIZING', sub: 'Analyzing & connecting' },
  { id: 'answering', label: 'ANSWERING', sub: 'Generating response' },
]

const STEP_ORDER = ['retrieval', 'synthesizing', 'answering', 'done']

function getStepStatus(stepId: string, currentStep: string) {
  const stepIdx = STEP_ORDER.indexOf(stepId)
  const currentIdx = STEP_ORDER.indexOf(currentStep)
  if (currentStep === 'done' || currentIdx > stepIdx) return 'done'
  if (currentIdx === stepIdx) return 'active'
  return 'pending'
}

export default function PipelineSteps({ currentStep }: PipelineStepsProps) {
  return (
    <div className="flex items-center gap-0 px-8 py-5 border-b bg-white border-gray-200 animate-fade-in-up">
      {STEPS.map((step, i) => {
        const status = getStepStatus(step.id, currentStep)
        return (
          <div key={step.id} className="flex items-center gap-0">
            {/* Step */}
            <div className="flex items-center gap-3">
              {/* Status dot / check */}
              <div className="relative flex items-center justify-center w-6 h-6">
                {status === 'done' && (
                  <div className="w-6 h-6 rounded-full flex items-center justify-center bg-[#10b981] text-white">
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round">
                      <polyline points="20 6 9 17 4 12"/>
                    </svg>
                  </div>
                )}
                {status === 'active' && (
                  <div className="w-6 h-6 rounded-full flex items-center justify-center border-2 border-[#10b981]">
                    <div className="w-2.5 h-2.5 rounded-full bg-[#10b981] animate-pulse-dot" />
                  </div>
                )}
                {status === 'pending' && (
                  <div className="w-6 h-6 rounded-full border-2 border-gray-200 bg-white" />
                )}
              </div>

              {/* Label */}
              <div className="flex flex-col justify-center">
                <div
                  className="text-[11px] font-bold tracking-wide leading-tight"
                  style={{
                    color: status === 'done' || status === 'active' ? '#111827' : '#9ca3af',
                  }}
                >
                  {step.label}
                </div>
                <div className="text-[11px] leading-tight mt-0.5" style={{ color: '#6b7280' }}>
                  {step.sub}
                </div>
              </div>
            </div>

            {/* Connector */}
            {i < STEPS.length - 1 && (
              <div className="w-20 mx-4 h-[2px] bg-gray-100 rounded-full" />
            )}
          </div>
        )
      })}
    </div>
  )
}
