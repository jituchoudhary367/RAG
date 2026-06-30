const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000/api/v1'
const API_KEY = process.env.NEXT_PUBLIC_API_KEY || ''

interface QueryPayload {
  query: string
  workspace?: string
  top_k?: number
  confidence_threshold?: number
  session_id?: string
  user_id?: string
}

interface QueryResult {
  answer: string
  citations: Citation[]
  confidence: number
  decision: string
  retrieval_results: RetrievalResult[]
  trace_id: string
  latency_ms: number
}

interface Citation {
  doc_id: string
  chunk_id: string
  source: string
  page?: number
}

interface RetrievalResult {
  chunk_id: string
  doc_id: string
  chunk_text: string
  section?: string
  source?: string
  page?: number
  final_score: number
  bm25_score?: number
  vector_score?: number
  metadata?: Record<string, string>
}

async function apiFetch<T>(endpoint: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_URL}${endpoint}`, {
    headers: {
      'Content-Type': 'application/json',
      'X-API-Key': API_KEY,
      ...options?.headers,
    },
    ...options,
  })

  if (!res.ok) {
    const err = await res.json().catch(() => ({ message: res.statusText }))
    throw new Error(err.message || `HTTP ${res.status}`)
  }

  return res.json()
}

export async function submitQuery(payload: QueryPayload): Promise<QueryResult> {
  return apiFetch<QueryResult>('/query', {
    method: 'POST',
    body: JSON.stringify({
      query: payload.query,
      workspace: payload.workspace || 'default',
      top_k: payload.top_k || 10,
      confidence_threshold: payload.confidence_threshold || 0.70,
      session_id: payload.session_id,
      user_id: payload.user_id,
    }),
  })
}

export async function checkHealth(): Promise<{ status: string; components: Record<string, string> }> {
  return apiFetch('/health')
}

export async function listWorkspaces(): Promise<{ workspaces: string[] }> {
  return apiFetch('/workspaces')
}

// Mock query for development when backend is not running
export async function mockQuery(query: string, workspace: string): Promise<QueryResult> {
  await new Promise(resolve => setTimeout(resolve, 1800))
  return {
    answer: `Employees are allowed to work remotely up to 3 days per week with manager approval. All remote work must comply with the company's security and productivity guidelines.`,
    citations: [
      { doc_id: '123', chunk_id: 'chunk_001', source: 'Remote Work Policy', page: 17 },
      { doc_id: '124', chunk_id: 'chunk_002', source: 'Employee Handbook', page: 45 },
    ],
    confidence: 0.91,
    decision: 'answer',
    retrieval_results: [
      {
        chunk_id: 'chunk_001',
        doc_id: '123',
        chunk_text: 'Employees may work remotely up to three (3) days per week, with prior approval from their direct manager. This arrangement is subject to change based on business needs and employee performance.',
        section: '4.2 Remote Work Arrangements',
        source: 'Remote Work Policy',
        page: 17,
        final_score: 0.95,
        bm25_score: 0.82,
        vector_score: 0.91,
        metadata: { author: 'HR', version: 'v2.1', workspace },
      },
      {
        chunk_id: 'chunk_002',
        doc_id: '124',
        chunk_text: 'Remote work arrangements must be approved by managers and are subject to department needs and employee performance standards.',
        section: 'Section 4.5',
        source: 'Employee Handbook',
        page: 45,
        final_score: 0.89,
        bm25_score: 0.79,
        vector_score: 0.88,
        metadata: { author: 'HR', version: 'v4.0', workspace },
      },
      {
        chunk_id: 'chunk_003',
        doc_id: '125',
        chunk_text: 'All remote work must comply with company security protocols including VPN usage, device encryption, and regular updates.',
        section: 'Security Requirements',
        source: 'IT Security Guidelines',
        page: 8,
        final_score: 0.82,
        bm25_score: 0.71,
        vector_score: 0.80,
        metadata: { author: 'IT', version: 'v1.3', workspace },
      },
      {
        chunk_id: 'chunk_004',
        doc_id: '126',
        chunk_text: 'Remote employees are expected to maintain productivity standards and participate in regular team check-ins.',
        section: 'Productivity Standards',
        source: 'Productivity Standards',
        page: 12,
        final_score: 0.78,
        bm25_score: 0.68,
        vector_score: 0.76,
        metadata: { author: 'HR', version: 'v2.1', workspace },
      },
    ],
    trace_id: `trace_${Date.now()}`,
    latency_ms: 842,
  }
}
