import { FormEvent, useEffect, useRef, useState } from 'react'
import {
  Bot,
  CheckCircle2,
  Headphones,
  Package,
  Send,
  ShieldAlert,
  Ticket,
  Truck,
  UserRound,
  XCircle,
} from 'lucide-react'
import { useApp } from '@/context/AppContext'
import { api, uid } from '@/lib/api'
import type {
  CustomerServiceAnswer,
  CustomerServiceDashboard,
} from '@/types'

interface CustomerMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  data?: CustomerServiceAnswer
}

const intentNames: Record<string, string> = {
  order_query: '订单查询',
  logistics_query: '物流查询',
  refund: '退款申请',
  complaint: '投诉处理',
  ticket: '人工工单',
  faq: '规则咨询',
  chat: '普通对话',
}

export default function CustomerServicePage() {
  const { toast } = useApp()
  const [dashboard, setDashboard] = useState<CustomerServiceDashboard | null>(null)
  const [messages, setMessages] = useState<CustomerMessage[]>([])
  const [input, setInput] = useState('')
  const [sending, setSending] = useState(false)
  const [reviewing, setReviewing] = useState(false)
  const [sessionId] = useState(() => uid('customer-service'))
  const bottomRef = useRef<HTMLDivElement | null>(null)

  async function loadDashboard() {
    try {
      setDashboard(
        await api.get<CustomerServiceDashboard>(
          '/api/customer-service/dashboard',
        ),
      )
    } catch (error) {
      toast.error((error as Error).message)
    }
  }

  useEffect(() => {
    void loadDashboard()
  }, [])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages.length, messages.at(-1)?.content])

  async function send(event: FormEvent) {
    event.preventDefault()
    const value = input.trim()
    if (!value || sending) return
    setMessages((items) => [
      ...items,
      { id: uid('cs-user'), role: 'user', content: value },
    ])
    setInput('')
    setSending(true)
    try {
      const data = await api.post<CustomerServiceAnswer>(
        '/api/customer-service/message',
        { message: value, sessionId },
      )
      setMessages((items) => [
        ...items,
        {
          id: uid('cs-ai'),
          role: 'assistant',
          content: data.answer,
          data,
        },
      ])
      await loadDashboard()
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setSending(false)
    }
  }

  async function review(status: 'approved' | 'rejected') {
    const latest = [...messages].reverse().find((item) => item.data?.threadId)
    const threadId = latest?.data?.threadId
    if (!threadId) return
    setReviewing(true)
    try {
      const result = await api.post<{
        approved: boolean
        refund?: { status: string; externalRefundId?: string }
      }>('/api/customer-service/refund/review', {
        threadId,
        status,
        comment: status === 'approved' ? '人工审核通过' : '人工审核拒绝',
      })
      const content = result.approved
        ? `人工审核已通过，退款状态：${result.refund?.status || '已完成'}${result.refund?.externalRefundId ? `，流水号 ${result.refund.externalRefundId}` : ''}。`
        : '人工审核未通过，本次退款申请已拒绝。'
      setMessages((items) => [
        ...items,
        { id: uid('cs-review'), role: 'assistant', content },
      ])
      setMessages((items) =>
        items.map((item) =>
          item.id === latest?.id && item.data
            ? { ...item, data: { ...item.data, requiresHumanReview: false, threadId: undefined } }
            : item,
        ),
      )
      await loadDashboard()
      toast.success(result.approved ? '退款审核已通过' : '退款申请已拒绝')
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setReviewing(false)
    }
  }

  const latest = [...messages].reverse().find((item) => item.data)?.data
  const pendingReview = latest?.requiresHumanReview && latest.threadId

  return (
    <div className="cs-page">
      <section className="cs-chat">
        <div className="cs-chat-heading">
          <div>
            <span><Headphones size={15} /> LangGraph Workflow</span>
            <h2>智能客服与工单 Agent</h2>
          </div>
          <small>意图路由 · 业务 Tool · 规则引擎 · 人工审核 · SLA</small>
        </div>

        <div className="cs-messages">
          {!messages.length && (
            <div className="knowledge-welcome">
              <div className="welcome-icon">🎧</div>
              <h2>从咨询到业务处理</h2>
              <p>可以查询订单、追踪物流、申请退款、创建工单或升级投诉。</p>
            </div>
          )}
          {messages.map((message) => (
            <div key={message.id} className={`cs-message ${message.role}`}>
              <div className="cs-avatar">
                {message.role === 'user' ? <UserRound size={15} /> : <Bot size={15} />}
              </div>
              <div>
                <p>{message.content}</p>
                {message.data && (
                  <div className="cs-inline-meta">
                    <span>{intentNames[message.data.intent] || message.data.intent}</span>
                    <span>{Math.round(message.data.confidence * 100)}%</span>
                    {message.data.ticket && (
                      <span>工单 {message.data.ticket.ticketId}</span>
                    )}
                  </div>
                )}
              </div>
            </div>
          ))}
          {pendingReview && latest?.reviewRequest && (
            <div className="cs-review-card">
              <ShieldAlert size={20} />
              <div>
                <strong>退款需要人工审核</strong>
                <p>
                  订单 {latest.reviewRequest.orderId} · ¥{latest.reviewRequest.amount} · 风险 {latest.reviewRequest.riskLevel}
                </p>
                <small>{latest.reviewRequest.reason}</small>
              </div>
              <div className="cs-review-actions">
                <button
                  className="btn primary small"
                  disabled={reviewing}
                  onClick={() => void review('approved')}
                >
                  <CheckCircle2 size={13} /> 通过
                </button>
                <button
                  className="btn danger-ghost small"
                  disabled={reviewing}
                  onClick={() => void review('rejected')}
                >
                  <XCircle size={13} /> 拒绝
                </button>
              </div>
            </div>
          )}
          <div ref={bottomRef} />
        </div>

        <form className="knowledge-composer" onSubmit={send}>
          <textarea
            className="input"
            rows={2}
            value={input}
            onChange={(event) => setInput(event.target.value)}
            placeholder="描述订单、物流、退款、投诉或工单问题"
          />
          <button className="btn primary" disabled={sending}>
            {sending ? <span className="spinner light" /> : <Send size={15} />}
            发送
          </button>
        </form>
      </section>

      <aside className="cs-context">
        <div className="cs-context-section">
          <div className="cs-context-title">
            <Bot size={15} /> Agent 执行
          </div>
          {latest ? (
            <div className="cs-agent-state">
              <div><span>意图</span><strong>{intentNames[latest.intent] || latest.intent}</strong></div>
              <div><span>当前订单</span><strong>{latest.workingContext.currentOrderId || '—'}</strong></div>
              <div><span>主题</span><strong>{intentNames[latest.workingContext.currentTopic || ''] || '—'}</strong></div>
              <div><span>Trace</span><code>{latest.traceId}</code></div>
              <div className="cs-tools">
                {latest.tools.map((tool) => <em key={tool}>{tool}</em>)}
              </div>
              <div className="cs-stage-list">
                {latest.stages.map((stage, index) => (
                  <span key={`${stage.node}_${index}`}>
                    <i>{index + 1}</i>
                    {stage.node}
                  </span>
                ))}
              </div>
            </div>
          ) : (
            <p className="trace-empty">发送消息后显示 Tool 调用与 LangGraph 节点。</p>
          )}
        </div>

        <div className="cs-context-section">
          <div className="cs-context-title">
            <Package size={15} /> 我的订单
          </div>
          <div className="cs-order-list">
            {(dashboard?.orders ?? []).map((order) => (
              <div key={order.orderId}>
                <span><Package size={14} /></span>
                <div>
                  <strong>{order.orderId} · {order.product}</strong>
                  <small>¥{order.amount} · {order.orderStatus}</small>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="cs-context-section">
          <div className="cs-context-title">
            <Ticket size={15} /> 工单与退款
          </div>
          <div className="cs-ticket-list">
            {(dashboard?.tickets ?? []).slice(0, 5).map((ticket) => (
              <div key={ticket.ticketId}>
                <strong>{ticket.ticketId} <em className={`priority ${ticket.priority}`}>{ticket.priority}</em></strong>
                <small>{ticket.category} · {ticket.assignedGroup}</small>
              </div>
            ))}
            {(dashboard?.refunds ?? []).slice(0, 3).map((refund) => (
              <div key={refund.refundId}>
                <strong><Truck size={13} /> {refund.orderId} · ¥{refund.amount}</strong>
                <small>退款 {refund.status}</small>
              </div>
            ))}
            {!dashboard?.tickets.length && !dashboard?.refunds.length && (
              <p className="trace-empty">暂无工单或退款记录。</p>
            )}
          </div>
        </div>
      </aside>
    </div>
  )
}
