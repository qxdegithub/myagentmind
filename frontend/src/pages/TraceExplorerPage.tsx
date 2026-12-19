import { FormEvent, useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import {
  Activity,
  ChevronRight,
  Clock3,
  Database,
  RefreshCw,
  Search,
} from 'lucide-react'
import { useApp } from '@/context/AppContext'
import { api, formatTime } from '@/lib/api'

interface TraceRun {
  traceId: string
  sessionId: string
  query: string
  traceType: string
  eventCount: number
  createdAt: string
  updatedAt: string
}

interface TraceEventItem {
  event_type: string
  timestamp: string
  step: number
  schema_version: string
  category: string
  stage: string
  name: string
  status: string
  ids: Record<string, unknown>
  summary: Record<string, unknown>
  signals: string[]
  safety: Record<string, unknown>
  payload: Record<string, unknown>
}

function traceTypeLabel(traceType: string): string {
  if (traceType === 'qx') return 'QX客服'
  if (traceType === 'price') return '比价助手'
  if (traceType === 'knowledge') return '个人知识库'
  return '文件提取'
}

export default function TraceExplorerPage() {
  const { toast } = useApp()
  const [searchParams, setSearchParams] = useSearchParams()
  const [query, setQuery] = useState(searchParams.get('traceId') || '')
  const [runs, setRuns] = useState<TraceRun[]>([])
  const [selectedId, setSelectedId] = useState(searchParams.get('traceId') || '')
  const [trace, setTrace] = useState<TraceRun | null>(null)
  const [events, setEvents] = useState<TraceEventItem[]>([])
  const [loading, setLoading] = useState(false)

  async function loadRuns(search = query) {
    try {
      const data = await api.get<{ traces: TraceRun[] }>(
        `/api/traces${search.trim() ? `?query=${encodeURIComponent(search.trim())}` : ''}`,
      )
      setRuns(data.traces)
      if (!selectedId && data.traces[0]) {
        setSelectedId(data.traces[0].traceId)
      }
    } catch (error) {
      toast.error((error as Error).message)
    }
  }

  async function loadTrace(traceId: string) {
    if (!traceId) return
    setLoading(true)
    try {
      const data = await api.get<{ trace: TraceRun; events: TraceEventItem[] }>(
        `/api/traces/${encodeURIComponent(traceId)}`,
      )
      setTrace(data.trace)
      setEvents(data.events)
      setSelectedId(data.trace.traceId)
    } catch (error) {
      setTrace(null)
      setEvents([])
      toast.error((error as Error).message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    void loadRuns('')
  }, [])

  useEffect(() => {
    if (selectedId) void loadTrace(selectedId)
  }, [selectedId])

  function submit(event: FormEvent) {
    event.preventDefault()
    const value = query.trim()
    if (value.startsWith('qtrace-')) {
      setSelectedId(value)
      void loadRuns('')
    } else {
      void loadRuns(value)
    }
    setSearchParams(value ? { traceId: value } : {})
  }

  function selectRun(traceId: string) {
    setSelectedId(traceId)
    setSearchParams({ traceId })
  }

  return (
    <div className="trace-page">
      <aside className="trace-list-panel">
        <form className="trace-search" onSubmit={submit}>
          <Search size={15} />
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="输入 Trace ID 或会话 ID"
          />
          <button className="btn primary small">查询</button>
          <button
            type="button"
            className="icon-btn"
            onClick={() => void loadRuns()}
            aria-label="刷新 Trace 列表"
          >
            <RefreshCw size={15} />
          </button>
        </form>

        <div className="trace-run-list">
          {runs.map((run) => (
            <button
              key={run.traceId}
              className={selectedId === run.traceId ? 'active' : ''}
              onClick={() => selectRun(run.traceId)}
            >
              <div>
                <code>{run.traceId}</code>
                <span>{run.query || '未记录问题'}</span>
              </div>
              <small>
                {traceTypeLabel(run.traceType)} · {run.eventCount} 个事件 · {formatTime(run.createdAt)}
              </small>
              <ChevronRight size={15} />
            </button>
          ))}
          {!runs.length && (
            <div className="trace-list-empty">
              <Database size={25} />
              <p>当前账号暂无 Trace，或没有匹配该 Trace ID 的记录。</p>
            </div>
          )}
        </div>
      </aside>

      <section className="trace-detail-panel">
        {!trace ? (
          <div className="trace-detail-empty">
            <Activity size={34} />
            <h2>选择一轮对话查看执行过程</h2>
            <p>统一查询 QX 客服、个人知识库、比价助手与文件提取 Trace；事件包含路由、Agent 协作、工具、RAG、Workflow、字段提取和错误摘要。</p>
          </div>
        ) : (
          <>
            <header className="trace-detail-heading">
              <div>
                <span>Trace ID</span>
                <h2><code>{trace.traceId}</code></h2>
              </div>
              <div className="trace-detail-meta">
                <span><Clock3 size={12} /> {formatTime(trace.createdAt)}</span>
                <span>{trace.eventCount} 个公开事件</span>
                <span>{traceTypeLabel(trace.traceType)}</span>
              </div>
            </header>
            <div className="trace-query-card">
              <span>用户问题</span>
              <strong>{trace.query || '未记录'}</strong>
              <small>会话 {trace.sessionId}</small>
            </div>

            <div className={`trace-timeline ${loading ? 'loading' : ''}`}>
              {events.map((item) => (
                <article key={`${item.step}-${item.event_type}`}>
                  <div className="trace-step-line">
                    <i>{item.step}</i>
                    <div>
                      <strong>{item.event_type}</strong>
                      <small>
                        {item.category} · {item.stage} · {formatTime(item.timestamp)}
                      </small>
                    </div>
                    <em className={`trace-status ${item.status}`}>{item.status}</em>
                  </div>

                  {Object.keys(item.summary || {}).length > 1 && (
                    <div className="trace-summary-grid">
                      {Object.entries(item.summary || {})
                        .filter(([key]) => key !== 'event_type')
                        .map(([key, value]) => (
                          <div key={key}>
                            <span>{key}</span>
                            <strong>{String(value)}</strong>
                          </div>
                        ))}
                    </div>
                  )}

                  <details>
                    <summary>查看公开事件内容</summary>
                    <dl className="trace-ids">
                      {Object.entries(item.ids || {})
                        .filter(([, value]) => value !== null && value !== undefined)
                        .map(([key, value]) => (
                          <div key={key}>
                            <dt>{key}</dt>
                            <dd>{String(value)}</dd>
                          </div>
                        ))}
                    </dl>
                    {item.event_type === 'final_answer_generated' && (
                      <div className="trace-final-output">
                        <span>最终回答</span>
                        {typeof item.payload.answer === 'string' &&
                        item.payload.answer.trim() ? (
                          <pre>{item.payload.answer}</pre>
                        ) : (
                          <p>
                            这条历史 Trace 生成时没有保存最终回答；后续新产生的 Trace 会显示回答内容。
                          </p>
                        )}
                      </div>
                    )}
                    <pre>{JSON.stringify(item.payload, null, 2)}</pre>
                  </details>
                </article>
              ))}
            </div>
          </>
        )}
      </section>
    </div>
  )
}

