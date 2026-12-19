import {
  FormEvent,
  KeyboardEvent,
  MouseEvent,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react'
import { Link } from 'react-router-dom'
import {
  Bot,
  CheckCircle2,
  CircleAlert,
  Database,
  History,
  MessageSquarePlus,
  Send,
  ShieldAlert,
  Square,
  Trash2,
  Wrench,
} from 'lucide-react'
import Markdown from '@/components/Markdown'
import { useApp } from '@/context/AppContext'
import { api, formatTime, streamSSE, uid } from '@/lib/api'
import type {
  ChatMessage,
  QxAgentResult,
  QxAgentStep,
} from '@/types'

const intentLabels: Record<string, string> = {
  general_chat: '普通咨询',
  order_query: '订单查询',
  refund_status_query: '退款进度',
  refund_request: '退款申请',
  return_request: '退货申请',
  faq_query: '规则问答',
  promotion_query: '活动咨询',
  product_query: '商品查询',
  low_confidence_query: '低置信兜底',
  degradation_request: '降级处理',
  security_request: '安全请求',
  unknown: '待识别',
}

const examplePrompts = [
  {
    label: '退货并补充订单号',
    text: '我要退订单号为 SO20260601090000008-a1000008 的货',
  },
  {
    label: '查询订单物流',
    text: '查一下订单 SO20260602103000009-a1000009 的物流',
  },
  {
    label: '查询优惠规则',
    text: '618 满减和会员券可以叠加使用吗？',
  },
]

interface QxSessionSummary {
  id: string
  title: string
  preview: string
  messageCount: number
  createdAt: string
  updatedAt: string
}

interface QxStoredMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  traceId?: string | null
  agentResult?: QxAgentResult
  agentSteps?: QxAgentStep[]
  createdAt: string
}

export default function QxChatPage() {
  const { toast } = useApp()
  const [sessionId, setSessionId] = useState(() => uid('qx'))
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [sessions, setSessions] = useState<QxSessionSummary[]>([])
  const [loadingHistory, setLoadingHistory] = useState(false)
  const [selectedMessageId, setSelectedMessageId] = useState('')
  const abortRef = useRef<AbortController | null>(null)
  const bottomRef = useRef<HTMLDivElement | null>(null)

  const activeMessage = useMemo(
    () =>
      messages.find(
        (item) =>
          item.role === 'assistant' && item.id === selectedMessageId,
      ) ??
      [...messages].reverse().find((item) => item.role === 'assistant'),
    [messages, selectedMessageId],
  )
  const activeResult = activeMessage?.agentResult

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: loading ? 'auto' : 'smooth' })
  }, [messages.length, messages.at(-1)?.content, loading])

  useEffect(() => {
    void initializeHistory()
  }, [])

  async function refreshSessions() {
    const data = await api.get<{ sessions: QxSessionSummary[] }>(
      '/api/chat/qx/sessions',
    )
    setSessions(data.sessions)
    return data.sessions
  }

  async function openSession(targetSessionId: string) {
    if (loading) return
    setLoadingHistory(true)
    try {
      const data = await api.get<{
        session: { id: string; title: string }
        messages: QxStoredMessage[]
      }>(
        `/api/chat/qx/sessions/${encodeURIComponent(targetSessionId)}`,
      )
      setSessionId(data.session.id)
      setMessages(
        data.messages.map((message) => ({
          id: message.id,
          role: message.role,
          content: message.content,
          time: message.createdAt,
          agent: message.role === 'assistant' ? 'qx' : undefined,
          agentResult: message.agentResult,
          agentSteps: message.agentSteps ?? [],
        })),
      )
      setSelectedMessageId(
        [...data.messages]
          .reverse()
          .find((message) => message.role === 'assistant')?.id ?? '',
      )
      setInput('')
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

  async function removeSession(
    event: MouseEvent<HTMLButtonElement>,
    targetSessionId: string,
  ) {
    event.stopPropagation()
    if (!window.confirm('确定删除这条 QX 客服历史会话吗？')) return
    try {
      await api.delete(`/api/chat/qx/sessions/${encodeURIComponent(targetSessionId)}`)
      const remaining = sessions.filter((item) => item.id !== targetSessionId)
      setSessions(remaining)
      if (targetSessionId === sessionId) {
        if (remaining[0]) {
          await openSession(remaining[0].id)
        } else {
          newConversation()
        }
      }
      toast.success('历史会话已删除')
    } catch (error) {
      toast.error((error as Error).message)
    }
  }

  function patchMessage(id: string, updater: (message: ChatMessage) => ChatMessage) {
    setMessages((items) => items.map((item) => (item.id === id ? updater(item) : item)))
  }

  async function sendMessage(text = input) {
    const value = text.trim()
    if (!value || loading) return
    const history = messages.slice(-12).map((message) => ({
      role: message.role,
      content: message.content,
    }))
    const userId = uid('xz-user')
    const aiId = uid('xz-ai')
    setMessages((items) => [
      ...items,
      {
        id: userId,
        role: 'user',
        content: value,
        time: new Date().toISOString(),
      },
      {
        id: aiId,
        role: 'assistant',
        content: '',
        time: new Date().toISOString(),
        streaming: true,
        agent: 'qx',
        agentSteps: [],
      },
    ])
    setSelectedMessageId(aiId)
    setInput('')
    setLoading(true)
    const controller = new AbortController()
    abortRef.current = controller

    await streamSSE(
      '/api/chat/qx/stream',
      {
        message: value,
        sessionId,
        history,
        userMessageId: userId,
        assistantMessageId: aiId,
      },
      {
        onEvent: (event, data) => {
          if (event === 'agent_step') {
            patchMessage(aiId, (message) => {
              const steps = [...(message.agentSteps ?? [])]
              const index = steps.findIndex((item) => item.name === data.name)
              const next: QxAgentStep = {
                name: data.name,
                status: data.status,
                summary: data.summary,
                riskLevel: data.riskLevel,
              }
              if (index >= 0) steps[index] = next
              else steps.push(next)
              return { ...message, agentSteps: steps }
            })
          }
          if (event === 'result') {
            patchMessage(aiId, (message) => ({
              ...message,
              agentResult: data as QxAgentResult,
            }))
          }
          if (event === 'token') {
            patchMessage(aiId, (message) => ({
              ...message,
              content: message.content + data.token,
            }))
          }
        },
        onDone: () => {
          patchMessage(aiId, (message) => ({
            ...message,
            streaming: false,
            content: message.content || message.agentResult?.answer || '处理完成。',
          }))
        },
        onError: (error) => {
          patchMessage(aiId, (message) => ({
            ...message,
            streaming: false,
            content: message.content || `QX客服请求失败：${error.message}`,
          }))
          toast.error(error.message)
        },
      },
      controller.signal,
    )

    try {
      await refreshSessions()
    } catch {
      // A history refresh failure must not hide the completed chat answer.
    }
    patchMessage(aiId, (message) => ({
      ...message,
      streaming: false,
      content: message.content || message.agentResult?.answer || '请求已停止。',
    }))
    if (abortRef.current === controller) {
      abortRef.current = null
      setLoading(false)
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

  function stop() {
    abortRef.current?.abort()
    abortRef.current = null
    setLoading(false)
  }

  function newConversation() {
    stop()
    setMessages([])
    setSelectedMessageId('')
    setInput('')
    setSessionId(uid('qx'))
  }

  async function review(
    messageId: string,
    decision: 'approved' | 'rejected',
  ) {
    const message = messages.find((item) => item.id === messageId)
    const workflow = message?.agentResult?.workflow
    if (!workflow?.workflowId || !workflow.resumeToken || loading) return
    setLoading(true)
    try {
      const result = await api.post<{ answer: string; status: string }>(
        '/api/chat/qx/resume',
        {
          sessionId,
          workflowId: workflow.workflowId,
          resumeToken: workflow.resumeToken,
          decision,
          note: decision === 'approved' ? '当前账号用户确认通过' : '当前账号用户拒绝',
          messageId,
        },
      )
      patchMessage(messageId, (item) => {
        if (!item.agentResult) return item
        return {
          ...item,
          content: result.answer || item.agentResult.answer,
          agentResult: {
            ...item.agentResult,
            answer: result.answer || item.agentResult.answer,
            needsHumanApproval: false,
            nextAction: decision === 'approved' ? 'completed' : 'rejected',
            workflow: {
              ...item.agentResult.workflow,
              status: result.status,
              pendingAction: undefined,
              resumeToken: undefined,
            },
          },
          agentSteps: [
            ...(item.agentSteps ?? []),
            {
              name: '人工审批',
              status: 'success',
              summary: decision === 'approved' ? '当前账号用户已批准' : '当前账号用户已拒绝',
            },
          ],
        }
      })
      try {
        await refreshSessions()
      } catch {
        // Keep the approved state visible even if list metadata cannot refresh.
      }
      toast.success(decision === 'approved' ? '审批已通过' : '申请已拒绝')
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="xz-chat-page">
      <aside className="xz-history">
        <div className="xz-history-heading">
          <div>
            <span><History size={13} /> HISTORY</span>
            <strong>历史会话</strong>
          </div>
          <small>{sessions.length}</small>
        </div>
        <div className="xz-history-list">
          {loadingHistory && (
            <div className="xz-history-empty">
              <span className="spinner" />
              正在加载历史记录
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
                  className="xz-history-open"
                  disabled={loading}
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
                  className="icon-btn xz-history-delete"
                  disabled={loading}
                  onClick={(event) => void removeSession(event, item.id)}
                  aria-label={`删除历史会话 ${item.title}`}
                >
                  <Trash2 size={13} />
                </button>
              </article>
            ))}
          {!loadingHistory && !sessions.length && (
            <div className="xz-history-empty">
              <History size={20} />
              <p>还没有历史会话，发送消息后会自动保存。</p>
            </div>
          )}
        </div>
      </aside>

      <section className="xz-conversation">
        <div className="xz-conversation-heading">
          <div>
            <span>QX CUSTOMER SERVICE</span>
            <h2>QX客服</h2>
            <p>订单查询 · 商品咨询 · 退款退货 · RAG · LangGraph · 人工审批</p>
          </div>
          <button className="btn ghost small" onClick={newConversation}>
            <MessageSquarePlus size={14} /> 新对话
          </button>
        </div>

        <div className="xz-message-list">
          {!messages.length && !loadingHistory && (
            <div className="xz-welcome">
              <div className="welcome-icon">🛒</div>
              <h2>今天需要处理什么售后问题？</h2>
              <p>
                可以直接输入订单号咨询物流、退款进度、商品活动和退换货政策。
                Agent 会调用业务工具，并在需要时进入 LangGraph 人工审批流程。
              </p>
              <div className="xz-examples">
                {examplePrompts.map((example) => (
                  <button
                    key={example.label}
                    onClick={() => void sendMessage(example.text)}
                  >
                    <span>{example.label}</span>
                    <strong>{example.text}</strong>
                  </button>
                ))}
              </div>
            </div>
          )}
          {messages.map((message) => (
            <div
              key={message.id}
              className={`xz-message ${message.role} ${
                message.role === 'assistant' && activeMessage?.id === message.id
                  ? 'selected'
                  : ''
              }`}
            >
              <div className="xz-message-avatar">
                {message.role === 'user' ? '我' : <Bot size={15} />}
              </div>
              <div className="xz-message-content">
                <div
                  className={`xz-bubble ${
                    message.role === 'assistant' ? 'clickable' : ''
                  }`}
                  role={message.role === 'assistant' ? 'button' : undefined}
                  tabIndex={message.role === 'assistant' ? 0 : undefined}
                  aria-pressed={
                    message.role === 'assistant'
                      ? activeMessage?.id === message.id
                      : undefined
                  }
                  onClick={
                    message.role === 'assistant'
                      ? () => setSelectedMessageId(message.id)
                      : undefined
                  }
                  onKeyDown={
                    message.role === 'assistant'
                      ? (event) => {
                          if (event.key === 'Enter' || event.key === ' ') {
                            event.preventDefault()
                            setSelectedMessageId(message.id)
                          }
                        }
                      : undefined
                  }
                >
                  {message.content ? (
                    <Markdown content={message.content} />
                  ) : (
                    <span className="thinking-row"><span className="spinner" /> Agent 正在处理...</span>
                  )}
                  {message.streaming && <span className="cursor-blink" />}
                </div>
                {message.agentSteps && message.agentSteps.length > 0 && (
                  <div className="xz-inline-steps">
                    {message.agentSteps.map((step) => (
                      <span key={step.name} title={step.summary}>
                        {step.status === 'success' ? <CheckCircle2 size={12} /> : <CircleAlert size={12} />}
                        {step.name}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </div>
          ))}
          <div ref={bottomRef} />
        </div>

        <form className="xz-composer" onSubmit={submit}>
          <textarea
            className="input"
            rows={2}
            value={input}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={keyDown}
            placeholder="输入订单号、退款、物流或商品问题，Enter 发送"
            disabled={loading}
          />
          {loading ? (
            <button type="button" className="btn stop-btn" onClick={stop}>
              <Square size={14} /> 停止
            </button>
          ) : (
            <button className="btn primary" disabled={!input.trim()}>
              <Send size={15} /> 发送
            </button>
          )}
        </form>
      </section>

      <aside className="xz-observer">
        <div className="xz-observer-heading">
          <div>
            <span>Agent Observer</span>
            <strong>执行与证据</strong>
          </div>
        </div>
        {!activeMessage ? (
          <div className="xz-observer-empty">
            <Bot size={28} />
            <p>发送消息后，这里会展示意图、工具调用、RAG 证据和 Workflow 状态。</p>
          </div>
        ) : (
          <div className="xz-observer-body">
            <section>
              <h3><ShieldAlert size={14} /> Agent 判断</h3>
              <div className="xz-state-grid">
                <div><span>意图</span><strong>{intentLabels[activeResult?.intent || ''] || activeResult?.intent || '处理中'}</strong></div>
                <div><span>风险</span><strong>{activeResult?.riskLevel || '—'}</strong></div>
                <div><span>下一步</span><strong>{activeResult?.nextAction || '—'}</strong></div>
                <div><span>人工审批</span><strong>{activeResult?.needsHumanApproval ? '需要' : '否'}</strong></div>
              </div>
              {activeResult?.traceId && (
                <Link
                  className="xz-trace-id"
                  to={`/traces?traceId=${encodeURIComponent(activeResult.traceId)}`}
                  title="查看完整 Trace"
                >
                  <span>Trace ID</span>
                  <code>{activeResult.traceId}</code>
                </Link>
              )}
              {activeResult?.clarification && (
                <div className="xz-clarification">
                  <strong>{activeResult.clarification.message}</strong>
                  <div>
                    {activeResult.clarification.candidates?.map((candidate) => (
                      <button
                        key={candidate.value}
                        onClick={() => void sendMessage(candidate.value)}
                      >
                        {candidate.value} · {candidate.label}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </section>

            <section>
              <h3><Wrench size={14} /> 工具调用</h3>
              {(activeMessage.agentSteps ?? []).map((step) => (
                <div className="xz-observer-item" key={step.name}>
                  <strong>{step.name}</strong>
                  <p>{step.summary}</p>
                </div>
              ))}
              {!activeResult?.toolCalls.length && !(activeMessage.agentSteps?.length) && (
                <p className="xz-empty-line">本次暂无业务工具调用</p>
              )}
            </section>

            {!!activeResult?.citations.length && (
              <section>
                <h3><Database size={14} /> RAG 政策依据</h3>
                {activeResult.citations.map((citation) => (
                  <details className="xz-citation" key={citation.source}>
                    <summary>{citation.title}</summary>
                    <p>{citation.snippet}</p>
                    <small>{citation.source} · {citation.score}</small>
                  </details>
                ))}
              </section>
            )}

            {activeResult?.workflow?.workflowId && (
              <section>
                <h3><ShieldAlert size={14} /> LangGraph Workflow</h3>
                <div className="xz-workflow-card">
                  <strong>{activeResult.workflow.workflowType || '售后工作流'}</strong>
                  <p>订单 {activeResult.workflow.orderId || '—'}</p>
                  <small>
                    {activeResult.workflow.status || activeResult.workflow.pendingAction}
                    {activeResult.workflow.currentNode ? ` · ${activeResult.workflow.currentNode}` : ''}
                  </small>
                  {!!activeResult.workflow.nodeHistory?.length && (
                    <div className="xz-node-history">
                      {activeResult.workflow.nodeHistory.map((node) => <span key={node}>{node}</span>)}
                    </div>
                  )}
                  {activeResult.needsHumanApproval && activeResult.workflow.resumeToken && (
                    <div className="xz-approval-actions">
                      <button
                        className="btn primary small"
                        disabled={loading}
                        onClick={() => void review(activeMessage.id, 'approved')}
                      >
                        <CheckCircle2 size={13} /> 人工通过
                      </button>
                      <button
                        className="btn danger-ghost small"
                        disabled={loading}
                        onClick={() => void review(activeMessage.id, 'rejected')}
                      >
                        拒绝
                      </button>
                    </div>
                  )}
                </div>
              </section>
            )}
          </div>
        )}
      </aside>
    </div>
  )
}
