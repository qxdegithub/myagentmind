import { FormEvent, KeyboardEvent, useEffect, useRef, useState } from 'react'
import {
  ArrowLeftRight,
  CheckCircle2,
  FileText,
  History,
  RefreshCw,
  Send,
  ShieldAlert,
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
}

function isPriceData(data: PriceData | AuditTask | null): data is PriceData {
  return Boolean(data && 'rows' in data && 'facts' in data)
}

function renderTable(rows: PriceRow[]) {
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
        <thead>
          <tr>
            <th>平台</th>
            <th>商品名</th>
            <th>价格</th>
            <th>店铺</th>
            <th>销量</th>
            <th>评分</th>
            <th>综合分</th>
            <th>抓取时间</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={`${row.platform}-${row.id}-${index}`}>
              <td>{row.platformLabel}</td>
              <td>{row.name}</td>
              <td>¥{row.price}</td>
              <td>{row.shopName}</td>
              <td>{row.sales}</td>
              <td>{row.score}</td>
              <td>{row.compositeScore ?? '—'}</td>
              <td>{formatTime(row.fetchedAt)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default function PriceComparePage() {
  const { toast } = useApp()
  const [sessionId] = useState(() => uid('price'))
  const [messages, setMessages] = useState<PriceMessage[]>([])
  const [input, setInput] = useState('')
  const [sending, setSending] = useState(false)
  const [tasks, setTasks] = useState<AuditTask[]>([])
  const [recentTraces, setRecentTraces] = useState<TraceSummary[]>([])
  const [traceInput, setTraceInput] = useState('')
  const [currentTraceId, setCurrentTraceId] = useState('')
  const [traceEvents, setTraceEvents] = useState<TraceEvent[]>([])
  const [loadingTrace, setLoadingTrace] = useState(false)
  const [reviewingId, setReviewingId] = useState<number | null>(null)
  const bottomRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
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

  async function loadTrace(traceId: string) {
    const value = traceId.trim()
    if (!value) return
    setLoadingTrace(true)
    try {
      const data = await api.get<{ traceId: string; events: TraceEvent[] }>(
        `/api/price-compare/trace/${encodeURIComponent(value)}`,
      )
      setCurrentTraceId(data.traceId)
      setTraceEvents(data.events)
      setTraceInput(data.traceId)
    } catch (error) {
      setTraceEvents([])
      toast.error((error as Error).message)
    } finally {
      setLoadingTrace(false)
    }
  }

  async function sendMessage(text = input) {
    const value = text.trim()
    if (!value || sending) return
    setMessages((items) => [
      ...items,
      { id: uid('price-user'), role: 'user', content: value },
      { id: uid('price-ai'), role: 'assistant', content: '' },
    ])
    setInput('')
    setSending(true)
    try {
      const data = await api.post<PriceResponse>('/api/price-compare/chat', {
        message: value,
        session_id: sessionId,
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
      <section className="price-main">
        <div className="price-heading">
          <div>
            <span><ArrowLeftRight size={15} /> MULTI-AGENT COMPARE</span>
            <h2>比价多 Agent</h2>
            <p>规则路由 · 比价 / 查库 / 报告协作 · 数据黑板 · 人工审核</p>
          </div>
          <span className="price-demo-badge">演示数据源</span>
        </div>

        <div className="price-messages">
          {!messages.length && (
            <div className="price-welcome">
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
                    <code>{message.response.trace_id}</code>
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
                      {Object.keys(message.response.data.groups || {}).length ? (
                        <div className="price-platform-groups">
                          {Object.entries(message.response.data.groups).map(
                            ([platform, rows]) => (
                              <section key={platform}>
                                <h4>
                                  {rows[0]?.platformLabel || platform} ·{' '}
                                  {rows.length} 条
                                </h4>
                                {renderTable(rows)}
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
                            待审工单 #{(message.response.data as AuditTask).id}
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
                    <button
                      type="button"
                      className="price-trace-link"
                      onClick={() => void loadTrace(message.response!.trace_id)}
                    >
                      查看本次执行链路
                    </button>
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
              <span><ShieldAlert size={14} /> AUDIT</span>
              <strong>待审工单</strong>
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
                      <CheckCircle2 size={12} /> 通过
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
              <strong>执行链路</strong>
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
          <form
            className="price-trace-search"
            onSubmit={(event) => {
              event.preventDefault()
              void loadTrace(traceInput)
            }}
          >
            <input
              value={traceInput}
              onChange={(event) => setTraceInput(event.target.value)}
              placeholder="输入 price-* Trace ID"
            />
            <button className="btn ghost small" disabled={loadingTrace}>
              查询
            </button>
          </form>

          {currentTraceId && traceEvents.length > 0 ? (
            <div className="price-trace-events">
              <div className="price-trace-id-row">
                <code>{currentTraceId}</code>
                <span>{traceEvents.length} 步</span>
              </div>
              {traceEvents.map((event, index) => (
                <details key={event.id} open={index === traceEvents.length - 1}>
                  <summary>
                    <i>{index + 1}</i>
                    <span>{event.stage}</span>
                    <small>
                      {event.durationMs != null ? `${event.durationMs}ms` : ''}
                    </small>
                  </summary>
                  <p>{event.message}</p>
                  <pre>{JSON.stringify(event.detail, null, 2)}</pre>
                </details>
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
