import { useState, useCallback } from 'react'
import { mockQuery } from '@/lib/api'

type PipelineStep = 'idle' | 'retrieval' | 'synthesizing' | 'answering' | 'done'

interface QueryResult {
  answer: string
  citations: any[]
  confidence: number
  decision: string
  retrieval_results: any[]
  trace_id: string
  latency_ms: number
}

export function useQuery() {
  const [result, setResult] = useState<QueryResult | null>(null)
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [pipelineStep, setPipelineStep] = useState<PipelineStep>('idle')

  const submitQuery = useCallback(async (query: string, workspace: string) => {
    setIsLoading(true)
    setError(null)
    setResult(null)
    setPipelineStep('retrieval')

    try {
      // Simulate pipeline step progression
      await delay(600)
      setPipelineStep('synthesizing')
      await delay(700)
      setPipelineStep('answering')

      // Use mock when API is not available; swap for real API in production:
      // const data = await submitQueryApi({ query, workspace })
      const data = await mockQuery(query, workspace)

      setPipelineStep('done')
      setResult(data)
    } catch (err: any) {
      setError(err.message || 'Query failed')
      setPipelineStep('idle')
    } finally {
      setIsLoading(false)
    }
  }, [])

  return { result, isLoading, error, pipelineStep, submitQuery }
}

function delay(ms: number): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, ms))
}
