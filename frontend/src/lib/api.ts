export interface SSEHandlers {
  onEvent?: (event: string, data: any) => void
  onToken?: (token: string) => void
  onDone?: (data: any) => void
  onError?: (error: Error) => void
}

const AUTH_TOKEN_KEY = 'workmind-auth-token'
export const AUTH_EXPIRED_EVENT = 'workmind:auth-expired'

export function getAuthToken(): string {
  return localStorage.getItem(AUTH_TOKEN_KEY) || ''
}

export function storeAuthToken(token: string): void {
  localStorage.setItem(AUTH_TOKEN_KEY, token)
}

export function clearAuthToken(): void {
  localStorage.removeItem(AUTH_TOKEN_KEY)
}

function withAuth(headers: Headers): Headers {
  const token = getAuthToken()
  if (token && !headers.has('Authorization')) {
    headers.set('Authorization', `Bearer ${token}`)
  }
  return headers
}

function notifyIfUnauthorized(response: Response, url: string): boolean {
  if (response.status !== 401 || url === '/api/auth/login') return false
  const hadToken = Boolean(getAuthToken())
  clearAuthToken()
  if (hadToken) window.dispatchEvent(new Event(AUTH_EXPIRED_EVENT))
  return true
}

function errorMessage(payload: any): string {
  if (typeof payload?.error === 'string') return payload.error
  if (payload?.error?.message) return payload.error.message
  if (typeof payload?.detail === 'string') return payload.detail
  if (payload?.detail?.[0]?.msg) return payload.detail[0].msg
  return ''
}

export async function apiFetch<T>(
  url: string,
  options: RequestInit = {},
): Promise<T> {
  const headers = new Headers(options.headers)
  withAuth(headers)
  if (
    options.body &&
    !(options.body instanceof FormData) &&
    !headers.has('Content-Type')
  ) {
    headers.set('Content-Type', 'application/json')
  }
  let response: Response
  try {
    response = await fetch(url, { ...options, headers })
  } catch (error) {
    if ((error as Error).name === 'AbortError') throw error
    throw new Error('无法连接后端服务，请确认 FastAPI 已启动在 8000 端口')
  }
  notifyIfUnauthorized(response, url)
  const payload = await response.json().catch(() => ({}))
  if (!response.ok) {
    throw new Error(errorMessage(payload) || `请求失败（HTTP ${response.status}）`)
  }
  return payload as T
}

export const api = {
  get: <T>(url: string, signal?: AbortSignal) =>
    apiFetch<T>(url, { method: 'GET', signal }),
  post: <T>(url: string, body?: unknown, signal?: AbortSignal) =>
    apiFetch<T>(url, {
      method: 'POST',
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    }),
  postForm: <T>(url: string, body: FormData, signal?: AbortSignal) =>
    apiFetch<T>(url, { method: 'POST', body, signal }),
  put: <T>(url: string, body?: unknown) =>
    apiFetch<T>(url, { method: 'PUT', body: JSON.stringify(body) }),
  delete: <T>(url: string) => apiFetch<T>(url, { method: 'DELETE' }),
}

export async function streamSSE(
  url: string,
  body: unknown,
  handlers: SSEHandlers,
  signal?: AbortSignal,
): Promise<void> {
  let response: Response
  try {
    const headers = new Headers({ 'Content-Type': 'application/json' })
    withAuth(headers)
    response = await fetch(url, {
      method: 'POST',
      headers,
      body: JSON.stringify(body),
      signal,
    })
  } catch (error) {
    if ((error as Error).name === 'AbortError') return
    const err = new Error('无法连接后端服务，请确认 FastAPI 已启动')
    handlers.onError?.(err)
    return
  }

  notifyIfUnauthorized(response, url)
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}))
    handlers.onError?.(
      new Error(errorMessage(payload) || `请求失败（HTTP ${response.status}）`),
    )
    return
  }
  if (!response.body) {
    handlers.onError?.(new Error('浏览器不支持流式响应'))
    return
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n')
      const blocks = buffer.split('\n\n')
      buffer = blocks.pop() ?? ''
      for (const block of blocks) {
        if (!block.trim()) continue
        let event = 'message'
        const dataLines: string[] = []
        for (const line of block.split('\n')) {
          if (line.startsWith('event:')) event = line.slice(6).trim()
          if (line.startsWith('data:')) dataLines.push(line.slice(5).trimStart())
        }
        if (!dataLines.length) continue
        let data: any
        try {
          data = JSON.parse(dataLines.join('\n'))
        } catch {
          continue
        }
        if (event === 'token') {
          handlers.onToken?.(data.token ?? '')
        } else if (event === 'done') {
          handlers.onDone?.(data)
        } else if (event === 'error') {
          handlers.onError?.(new Error(data.message || '流式请求失败'))
          return
        }
        handlers.onEvent?.(event, data)
      }
    }
  } catch (error) {
    if ((error as Error).name === 'AbortError') return
    handlers.onError?.(error as Error)
  }
}

export function uid(prefix = 'id'): string {
  return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`
}

export function formatTime(value?: string): string {
  if (!value) return ''
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return value
  return date.toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  })
}
