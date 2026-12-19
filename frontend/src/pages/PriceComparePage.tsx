import {
  FormEvent,
  KeyboardEvent,
  MouseEvent,
  useEffect,
  useRef,
  useState,
} from 'react'
import { Link } from 'react-router-dom'
import {
  ArrowLeftRight,
  CheckCircle2,
  FileText,
  History,
  MessageSquarePlus,
  RefreshCw,
  Send,
  ShieldAlert,
  Trash2,
} from 'lucide-react'
import Markdown from '@/components/Markdown'
import { useApp } from '@/context/AppContext'
import { api, formatTime, uid } from '@/lib/api'

interface PriceRow {
  id: number
  platform: string
  platformLabel: string
  name: string
  price: number
  shopName: string
  sales: number
  score: number
  compositeScore?: number
  url?: string
  fetchedAt?: string
  isDemo?: boolean
  rowType?: string
  oldPrice?: number
  change?: number
  changePercent?: number
}

interface PriceData {
  kind: 'compare' | 'query'
  title: string
  rows: PriceRow[]
  groups: Record<string, PriceRow[]>
  facts: Record<string, any>
  errors: Array<{ platform: string; platformLabel?: string; reason: string }>
  freshness: string
  elapsed: number
  traceId: string
  source: string
  isDemo: boolean
  dataText?: string
  rowType?: string
  queryMode?: 'list' | 'count'
  answerText?: string
  count?: number
  expectedCount?: number
  sql?: string
}

interface AuditTask {
  id: number
  action: string
  platform: string
  rawText: string
  operation: Record<string, any>
  previewSql: string
  params: Array<string | number>
  status: 'pending' | 'approved' | 'rejected'
  rejectReason: string
  resultRows: number
  createdAt: string
  decidedAt?: string
}

interface PriceResponse {
  status: string
  data_text: string
  report_text: string
  which_agent: string
  trace_id: string
  data: PriceData | AuditTask | null
  message: string
}

interface PriceMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  error?: string
  response?: PriceResponse
}

interface PriceSessionSummary {
  id: string
  title: string
  preview: string
  messageCount: number
  createdAt: string
  updatedAt: string
}

interface StoredPriceMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  response: PriceResponse | Record<string, never>
  createdAt: string
}

interface TraceSummary {
  traceId: string
  title: string
  eventCount: number
  createdAt: string
}

interface TraceEvent {
  id: number
  stage: string
  level: string
  message: string
  detail: Record<string, unknown>
  durationMs?: number
  createdAt: string
}

const examples = [
  {
    label: '三平台比价',
    text: '我要买袜子',
  },
  {
    label: '比价 + 分析',
    text: '我要买袜子，给我份报告',
  },
  {
    label: '只看淘宝',
    text: '拉淘宝 10 条袜子',
  },
  {
    label: '条件筛库',
    text: '淘宝里低于 100、评分大于 4.5 的袜子 20 条',
  },
  {
    label: '查降价',
    text: '袜子降了多少',
  },
  {
    label: '查库 + 报告',
    text: '查淘宝低于 100 的袜子，给份报告',
  },
]

const agentLabels: Record<string, string> = {
  compare: '比价 Agent',
  query: '查库 Agent',
  report: '报告 Agent',
  'compare+report': '比价 → 报告',
  'query+report': '查库 → 报告',
  audit: '维护工单',
  chat: '聊天 Agent',
  human_approval: '人工确认（HITL）',
}

function isPriceData(data: PriceData | AuditTask | null): data is PriceData {
  return Boolean(data && 'rows' in data && 'facts' in data)
}

function renderTable(rows: PriceRow[], showPlatform = true) {
  if (!rows.length) {
    return <p className="price-empty-line">没有符合条件的数据。</p>
  }
  if (rows.some((row) => row.rowType === 'price_change')) {
    return (
      <div className="price-table-wrap">
        <table className="price-table">
          <thead>
            <tr>
              <th>平台</th>
              <th>商品名</th>
              <th>原价</th>
              <th>现价</th>
              <th>变动</th>
              <th>比例</th>
              <th>抓取时间</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row, index) => (
              <tr key={`${row.id}-${index}`}>
                <td>{row.platformLabel}</td>
                <td>{row.name}</td>
                <td>¥{row.oldPrice}</td>
                <td>¥{row.price}</td>
                <td className={Number(row.change) <= 0 ? 'down' : 'up'}>
                  {Number(row.change) > 0 ? '+' : ''}
                  {row.change}
                </td>
                <td>{row.changePercent}%</td>
                <td>{formatTime(row.fetchedAt)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    )
  }
  return (
    <div className="price-table-wrap">
      <table className="price-table">
        <colgroup>
          {showPlatform && <col style={{ width: '9%' }} />}
          <col style={{ width: showPlatform ? '27%' : '32%' }} />
          <col style={{ width: '12%' }} />
          <col style={{ width: showPlatform ? '17%' : '19%' }} />
          <col style={{ width: '11%' }} />
          <col style={{ width: '9%' }} />
          <col style={{ width: showPlatform ? '15%' : '17%' }} />
        </colgroup>
        <thead>
          <tr>
            {showPlatform && <th>平台</th>}
            <th>商品名</th>
            <th>价格</th>
            <th>店铺</th>
            <th>销量</th>
            <th>评分</th>
            <th>综合分</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={`${row.platform}-${row.id}-${index}`}>
              {showPlatform && <td>{row.platformLabel}</td>}
              <td className="price-product-cell">
                <strong>{row.name}</strong>
                <small>{formatTime(row.fetchedAt)}</small>
              </td>
              <td className="numeric">¥{Number(row.price).toFixed(2)}</td>
              <td className="price-shop-cell" title={row.shopName}>
                {row.shopName}
              </td>
              <td className="numeric">{Number(row.sales).toLocaleString()}</td>
              <td className="numeric">{Number(row.score).toFixed(2)}</td>
              <td className="numeric">
                {row.compositeScore != null
                  ? Number(row.compositeScore).toFixed(3)
                  : '—'}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default function PriceComparePage() {
  const { toast } = useApp()
  const [sessionId, setSessionId] = useState(() => uid('price'))
  const [messages, setMessages] = useState<PriceMessage[]>([])
  const [input, setInput] = useState('')
  const [sending, setSending] = useState(false)
  const [sessions, setSessions] = useState<PriceSessionSummary[]>([])
  const [loadingHistory, setLoadingHistory] = useState(false)
  const [tasks, setTasks] = useState<AuditTask[]>([])
  const [recentTraces, setRecentTraces] = useState<TraceSummary[]>([])
  const [currentTraceId, setCurrentTraceId] = useState('')
  const [traceEvents, setTraceEvents] = useState<TraceEvent[]>([])
  const [reviewingId, setReviewingId] = useState<number | null>(null)
  const bottomRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    void initializeHistory()
    void refreshSidePanels()
  }, [])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages.length, sending])

  async function refreshSidePanels() {
    try {
      const [traceData, taskData] = await Promise.all([
        api.get<{ traces: TraceSummary[] }>('/api/price-compare/traces'),
        api.get<{ tasks: AuditTask[] }>('/api/price-compare/audit-tasks'),
      ])
      setRecentTraces(traceData.traces)
      setTasks(taskData.tasks)
    } catch (error) {
      toast.error((error as Error).message)
    }
  }

  async function refreshSessions() {
    const data = await api.get<{ sessions: PriceSessionSummary[] }>(
      '/api/price-compare/sessions',
    )
    setSessions(data.sessions)
    return data.sessions
  }

  async function openSession(targetSessionId: string) {
    if (sending) return
    setLoadingHistory(true)
    try {
      const data = await api.get<{
        session: { id: string; title: string }
        messages: StoredPriceMessage[]
      }>(
        `/api/price-compare/sessions/${encodeURIComponent(targetSessionId)}`,
      )
      const restored: PriceMessage[] = data.messages.map((message) => {
        const hasResponse =
          message.role === 'assistant' &&
          message.response &&
          Object.keys(message.response).length > 0
        const response = hasResponse
          ? (message.response as PriceResponse)
          : undefined
        return {
          id: message.id,
          role: message.role,
          content:
            message.role === 'assistant' && response
              ? response.message || response.data_text || message.content
              : message.content,
          response,
        }
      })
      setSessionId(data.session.id)
      setMessages(restored)
      setInput('')
      const lastTraceId = [...restored]
        .reverse()
        .find((message) => message.response?.trace_id)?.response?.trace_id
      if (lastTraceId) {
        void loadTrace(lastTraceId)
      } else {
        setCurrentTraceId('')
        setTraceEvents([])
      }
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setLoadingHistory(false)
    }
  }

  async function initializeHistory() {
    try {
      const items = await refreshSessions()
      if (items[0]) await openSession(items[0].id)
    } catch (error) {
      toast.error((error as Error).message)
    }
  }

  function newConversation() {
    if (sending) return
    setSessionId(uid('price'))
    setMessages([])
    setInput('')
    setCurrentTraceId('')
    setTraceEvents([])
  }

  async function removeSession(
    event: MouseEvent<HTMLButtonElement>,
    targetSessionId: string,
  ) {
    event.stopPropagation()
    if (sending || !window.confirm('确定删除这条比价历史对话吗？')) return
    try {
      await api.delete(
        `/api/price-compare/sessions/${encodeURIComponent(targetSessionId)}`,
      )
      const remaining = sessions.filter((item) => item.id !== targetSessionId)
      setSessions(remaining)
      if (targetSessionId === sessionId) {
        if (remaining[0]) await openSession(remaining[0].id)
        else newConversation()
      }
      toast.success('比价历史对话已删除')
    } catch (error) {
      toast.error((error as Error).message)
    }
  }

  async function loadTrace(traceId: string) {
    const value = traceId.trim()
    if (!value) return
    try {
      const data = await api.get<{ traceId: string; events: TraceEvent[] }>(
        `/api/price-compare/trace/${encodeURIComponent(value)}`,
      )
      setCurrentTraceId(data.traceId)
      setTraceEvents(data.events)
    } catch (error) {
      setTraceEvents([])
      toast.error((error as Error).message)
    }
  }

  async function sendMessage(text = input) {
    const value = text.trim()
    if (!value || sending) return
    const userMessageId = uid('price-user')
    const assistantMessageId = uid('price-ai')
    const history = messages.slice(-12).map((message) => ({
      role: message.role,
      content:
        message.role === 'assistant' && message.response
          ? message.response.report_text ||
            message.response.data_text ||
            message.response.message
          : message.content,
    }))
    setMessages((items) => [
      ...items,
      { id: userMessageId, role: 'user', content: value },
      { id: assistantMessageId, role: 'assistant', content: '' },
    ])
    setInput('')
    setSending(true)
    try {
      const data = await api.post<PriceResponse>('/api/price-compare/chat', {
        message: value,
        session_id: sessionId,
        history,
        userMessageId,
        assistantMessageId,
      })
      setMessages((items) => {
        const last = items.at(-1)
        if (!last || last.role !== 'assistant') return items
        return [
          ...items.slice(0, -1),
          { ...last, response: data, content: data.message || data.data_text },
        ]
      })
      setSending(false)
      void refreshSidePanels()
      void refreshSessions()
      if (data.trace_id) void loadTrace(data.trace_id)
    } catch (error) {
      const message = (error as Error).message
      setMessages((items) => {
        const last = items.at(-1)
        if (!last || last.role !== 'assistant') return items
        return [
          ...items.slice(0, -1),
          { ...last, content: `请求失败：${message}`, error: message },
        ]
      })
      toast.error(message)
    } finally {
      setSending(false)
    }
  }

  async function reviewTask(taskId: number, decision: 'approved' | 'rejected') {
    if (
      decision === 'approved' &&
      !window.confirm('确认执行人工审核后的数据变更吗？该操作会修改当前账号数据。')
    ) {
      return
    }
    setReviewingId(taskId)
    try {
      await api.post(`/api/price-compare/audit-tasks/${taskId}/review`, {
        decision,
        reason: decision === 'rejected' ? '账号审核拒绝' : '',
      })
      toast.success(decision === 'approved' ? '工单已通过并执行' : '工单已拒绝')
      const taskData = await api.get<{ tasks: AuditTask[] }>(
        '/api/price-compare/audit-tasks',
      )
      setTasks(taskData.tasks)
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setReviewingId(null)
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault()
    void sendMessage()
  }

  function keyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      void sendMessage()
    }
  }

  return (
    <div className="price-page">
      <aside className="price-history">
        <div className="price-history-heading">
          <div>
            <span><History size={13} /> HISTORY</span>
            <strong>历史对话</strong>
          </div>
          <div className="price-history-actions">
            <small>{sessions.length}</small>
            <button
              type="button"
              className="icon-btn"
              disabled={sending}
              onClick={newConversation}
              aria-label="新对话"
              title="新对话"
            >
              <MessageSquarePlus size={14} />
            </button>
          </div>
        </div>
        <div className="price-history-list">
          {loadingHistory && (
            <div className="price-history-empty">
              <span className="spinner" />
              正在加载历史对话
            </div>
          )}
          {!loadingHistory &&
            sessions.map((item) => (
              <article
                key={item.id}
                className={item.id === sessionId ? 'active' : ''}
              >
                <button
                  type="button"
                  className="price-history-open"
                  disabled={sending}
                  onClick={() => void openSession(item.id)}
                >
                  <strong>{item.title}</strong>
                  <small>
                    {item.messageCount} 条 · {formatTime(item.updatedAt)}
                  </small>
                  <span>{item.preview}</span>
                </button>
                <button
                  type="button"
                  className="icon-btn price-history-delete"
                  disabled={sending}
                  onClick={(event) => void removeSession(event, item.id)}
                  aria-label={`删除历史对话 ${item.title}`}
                >
                  <Trash2 size={13} />
                </button>
              </article>
            ))}
          {!loadingHistory && !sessions.length && (
            <div className="price-history-empty">
              <History size={20} />
              <p>还没有历史对话，发送消息后会自动保存。</p>
            </div>
          )}
        </div>
      </aside>

      <section className="price-main">
        <div className="price-messages">
          {!messages.length && (
            <div className="price-welcome">
              <span className="price-demo-badge price-welcome-badge">演示数据源</span>
              <div className="price-welcome-icon"><ArrowLeftRight size={27} /></div>
              <h2>让三个 Agent 帮你查价、分析</h2>
              <p>
                规则优先判断该调用哪个 Agent；“查库 + 报告”会在同一轮读取黑板，不重复取数。
                当前平台连接器使用明确标注的演示数据。
              </p>
              <div className="price-examples">
                {examples.map((item) => (
                  <button
                    key={item.label}
                    type="button"
                    onClick={() => void sendMessage(item.text)}
                  >
                    <span>{item.label}</span>
                    <strong>{item.text}</strong>
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((message) => (
            <article
              key={message.id}
              className={`price-message ${message.role} ${message.error ? 'error' : ''}`}
            >
              <div className="price-message-role">
                {message.role === 'user' ? '我' : 'AI'}
              </div>
              {message.role === 'user' ? (
                <div className="price-user-bubble">{message.content}</div>
              ) : !message.response ? (
                <div className="price-assistant-card">
                  <span className="thinking-row">
                    <span className="spinner" /> 编排层正在处理...
                  </span>
                </div>
              ) : (
                <div className="price-assistant-card">
                  <div className="price-response-head">
                    <span className="price-agent-badge">
                      {agentLabels[message.response.which_agent] ||
                        message.response.which_agent}
                    </span>
                    <span className={`price-status ${message.response.status}`}>
                      {message.response.status}
                    </span>
                    <Link
                      className="price-trace-code-link"
                      to={`/traces?traceId=${encodeURIComponent(message.response.trace_id)}`}
                      title="打开完整 Trace"
                    >
                      {message.response.trace_id}
                    </Link>
                  </div>

                  {message.response.message && (
                    <p className="price-response-message">
                      {message.response.message}
                    </p>
                  )}

                  {isPriceData(message.response.data) && (
                    <div className="price-data-card">
                      <div className="price-data-head">
                        <div>
                          <strong>{message.response.data.title}</strong>
                          <small>{message.response.data.freshness}</small>
                        </div>
                        <div className="price-data-tags">
                          {message.response.data.isDemo && <span>演示数据</span>}
                          <span>{message.response.data.elapsed}ms</span>
                        </div>
                      </div>
                      {message.response.data.rowType === 'count' ? (
                        <div className="price-count-result">
                          <strong>
                            {message.response.data.answerText ||
                              `当前共有 ${message.response.data.count ?? 0} 条商品数据`}
                          </strong>
                        </div>
                      ) : Object.keys(message.response.data.groups || {}).length ? (
                        <div className="price-platform-groups">
                          {Object.entries(message.response.data.groups).map(
                            ([platform, rows]) => (
                              <section key={platform}>
                                <h4>
                                  {rows[0]?.platformLabel || platform} ·{' '}
                                  {rows.length} 条
                                </h4>
                                {renderTable(rows, false)}
                              </section>
                            ),
                          )}
                        </div>
                      ) : (
                        renderTable(message.response.data.rows)
                      )}
                      {message.response.data.errors.length > 0 && (
                        <div className="price-errors">
                          {message.response.data.errors.map((item) => (
                            <span key={item.platform}>
                              {item.platformLabel || item.platform}：{item.reason}
                            </span>
                          ))}
                        </div>
                      )}
                    </div>
                  )}

                  {message.response.data &&
                    !isPriceData(message.response.data) && (
                      <div className="price-audit-card">
                        <div>
                          <ShieldAlert size={15} />
                          <strong>
                            待人工确认工单 #{(message.response.data as AuditTask).id}
                          </strong>
                        </div>
                        <p>{(message.response.data as AuditTask).rawText}</p>
                        <small>
                          {(message.response.data as AuditTask).previewSql}
                        </small>
                      </div>
                    )}

                  {message.response.report_text && (
                    <div className="price-report">
                      <div className="price-report-title">
                        <FileText size={14} /> 报告 Agent
                      </div>
                      <Markdown content={message.response.report_text} />
                    </div>
                  )}

                  {message.response.trace_id && (
                    <Link
                      className="price-trace-link"
                      to={`/traces?traceId=${encodeURIComponent(message.response.trace_id)}`}
                    >
                      在 Trace 查询页查看完整执行链路
                    </Link>
                  )}
                </div>
              )}
            </article>
          ))}
          <div ref={bottomRef} />
        </div>

        <form className="price-composer" onSubmit={submit}>
          <textarea
            className="input"
            rows={2}
            value={input}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={keyDown}
            placeholder="例如：查淘宝低于 100 的袜子，给份报告"
            disabled={sending}
          />
          <button className="btn primary" disabled={!input.trim() || sending}>
            {sending ? <span className="spinner light" /> : <Send size={15} />}
            发送
          </button>
        </form>
      </section>

      <aside className="price-side">
        <section className="price-side-card">
          <div className="price-side-heading">
            <div>
              <span><ShieldAlert size={14} /> HUMAN IN THE LOOP</span>
              <strong>人工确认</strong>
            </div>
            <small>{tasks.filter((task) => task.status === 'pending').length}</small>
          </div>
          <div className="price-task-list">
            {tasks.slice(0, 8).map((task) => (
              <article key={task.id} className={task.status}>
                <div className="price-task-title">
                  <strong>#{task.id} {task.action}</strong>
                  <span>{task.status}</span>
                </div>
                <p>{task.rawText}</p>
                {task.status === 'pending' && (
                  <div className="price-task-actions">
                    <button
                      type="button"
                      className="btn primary small"
                      disabled={reviewingId === task.id}
                      onClick={() => void reviewTask(task.id, 'approved')}
                    >
                      <CheckCircle2 size={12} /> 确认执行
                    </button>
                    <button
                      type="button"
                      className="btn danger-ghost small"
                      disabled={reviewingId === task.id}
                      onClick={() => void reviewTask(task.id, 'rejected')}
                    >
                      拒绝
                    </button>
                  </div>
                )}
              </article>
            ))}
            {!tasks.length && (
              <p className="price-side-empty">暂无审核工单。</p>
            )}
          </div>
        </section>

        <section className="price-side-card price-trace-card">
          <div className="price-side-heading">
            <div>
              <span><History size={14} /> TRACE</span>
              <strong>执行与证据</strong>
            </div>
            <button
              type="button"
              className="icon-btn"
              onClick={() => void refreshSidePanels()}
              aria-label="刷新 Trace"
            >
              <RefreshCw size={14} />
            </button>
          </div>
          {currentTraceId && traceEvents.length > 0 ? (
            <div className="price-trace-events">
              <div className="price-trace-id-row">
                <code>{currentTraceId}</code>
                <span>{traceEvents.length} 步</span>
              </div>
              <Link
                className="price-full-trace-link"
                to={`/traces?traceId=${encodeURIComponent(currentTraceId)}`}
              >
                打开完整 Trace 查询
              </Link>
              {traceEvents.map((event, index) => (
                <article
                  key={event.id}
                  className={`price-trace-event ${event.level}`}
                >
                  <div>
                    <i>{index + 1}</i>
                    <span>
                      <strong>{event.stage}</strong>
                      <p>{event.message}</p>
                    </span>
                  </div>
                  <small>
                    {event.durationMs != null ? `${event.durationMs}ms` : ''}
                  </small>
                </article>
              ))}
            </div>
          ) : (
            <div className="price-trace-list">
              {recentTraces.slice(0, 8).map((item) => (
                <button
                  key={item.traceId}
                  type="button"
                  onClick={() => void loadTrace(item.traceId)}
                >
                  <div>
                    <code>{item.traceId}</code>
                    <span>{item.title}</span>
                  </div>
                  <small>{item.eventCount} 步 · {formatTime(item.createdAt)}</small>
                </button>
              ))}
              {!recentTraces.length && (
                <p className="price-side-empty">
                  发起一次请求后，这里会保留可回放的执行链路。
                </p>
              )}
            </div>
          )}
        </section>
      </aside>
    </div>
  )
}
