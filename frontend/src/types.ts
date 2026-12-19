export type ToastType = 'success' | 'error' | 'warning' | 'info'

export interface AuthUser {
  id: string
  email: string
  name: string
  createdAt: string
}

export interface ModelConfig {
  baseUrl: string
  model: string
  hasApiKey: boolean
  apiKeyHint: string
  useDemoMode: boolean
  mode: 'user' | 'server' | 'local-demo'
  effectiveModel: string
  embedBaseUrl: string
  embedModel: string
  hasEmbedApiKey: boolean
  embedApiKeyHint: string
  embeddingMode: 'remote' | 'local'
  effectiveEmbeddingModel: string
  useLocalEmbedding: boolean
  rerankBaseUrl: string
  rerankModel: string
  hasRerankApiKey: boolean
  rerankApiKeyHint: string
  rerankerMode: 'remote' | 'local'
  effectiveRerankerModel: string
  useLocalReranker: boolean
}

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  streaming?: boolean
  fromCache?: boolean
  time: string
  agent?: 'qx'
  agentSteps?: QxAgentStep[]
  agentResult?: QxAgentResult
}

export interface QxAgentStep {
  name: string
  status: 'success' | 'error'
  summary: string
  riskLevel?: string
}

export interface QxAgentResult {
  answer: string
  traceId?: string
  citations: Array<{
    source: string
    title: string
    snippet: string
    score: number
    metadata?: Record<string, unknown>
  }>
  toolCalls: Array<{
    name: string
    arguments: Record<string, unknown>
    summary: string
    status: string
    riskLevel?: string
  }>
  clarification?: {
    message: string
    candidates?: Array<{ value: string; label: string; hint: string }>
  } | null
  reasoningSummary: string[]
  intent?: string
  riskLevel?: string
  nextAction?: string
  needsHumanApproval: boolean
  workflow?: {
    workflowId?: string
    workflowType?: string
    status?: string
    pendingAction?: string
    orderId?: string
    resumeToken?: string
    currentNode?: string
    nodeHistory?: string[]
  } | null
  routePlan?: Record<string, unknown>
  frameworks?: Record<string, unknown>
  trace?: Record<string, unknown>
}

export interface ExtractField {
  name: string
  requirement?: string
}

export interface PromptLibraryItem {
  id: number
  name: string
  related_fields: ExtractField[]
  remark: string
  source_type: 'auto_generated' | 'manual' | 'copied'
  created_at: string
  updated_at: string
}

export interface PromptLibraryDetail extends PromptLibraryItem {
  prompt_content: string
}

export interface FileExtractResult {
  trace_id: string
  prompt_id: number
  used_prompt_content: string
  prompt_source: 'auto_generated' | 'user_selected' | 'manual'
  extract_result: Record<string, unknown>
}

export interface FileTraceStep {
  id: number
  trace_id: string
  step_name: string
  step_desc: string
  input: unknown
  output: unknown
  status: 'success' | 'failed'
  error_msg: string
  created_at: string
}

export interface ChatSession {
  id: string
  title: string
  messages: ChatMessage[]
  createdAt: string
}

export interface Role {
  id: string
  label: string
  icon: string
  desc: string
}

export interface UserProfile {
  name?: string
  dept?: string
  techLevel?: string
  primaryStack?: string[]
  currentGoal?: string
  prefersShort?: boolean
  prefersCode?: boolean
  autoExtract?: boolean
  manualFields?: string[]
  updatedAt?: string
}

export interface Persona {
  id: string
  label: string
  icon: string
  desc: string
  prompt: string
  isDefault: boolean
  custom: boolean
}

export interface MonitorStats {
  overview: {
    totalCallsToday: number
    tokenInputToday: number
    tokenOutputToday: number
    costCNYToday: number
    dailyBudget: number
    budgetUsedPct: number
  }
  latency: { p50: number; p90: number; p99: number; avg: number }
  byFeature: Array<{
    feature: string
    label: string
    calls: number
    costCNY: number
    tokens: number
  }>
  last7Days: Array<{
    date: string
    label: string
    totalCalls: number
    inputT: number
    outputT: number
    costCNY: number
  }>
  recentCalls: Array<{
    time: string
    feature: string
    inputT: number
    outputT: number
    costCNY: number
    latencyMs: number
    fromCache: boolean
  }>
}

export interface KnowledgeDocument {
  id: string
  title: string
  sourceType: string
  sourceUri: string
  category: string
  version: string
  status: string
  aclGroups: string[]
  chunkCount: number
  updatedAt: string
}

export interface KnowledgeCitation {
  index: number
  chunkId: string
  documentId: string
  title: string
  section: string
  version: string
  quote: string
  score: number
}

export interface WorkflowStage {
  node: string
  status?: string
  latencyMs?: number
  query?: string
  count?: number
  intent?: string
  followup?: string | null
  [key: string]: unknown
}

export interface KnowledgeAnswer {
  traceId: string
  answer: string
  citations: KnowledgeCitation[]
  confidence: number
  insufficientEvidence: boolean
  rewrittenQuery: string
  stages: WorkflowStage[]
}

