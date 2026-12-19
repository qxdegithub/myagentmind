import { FormEvent, useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  BookOpenText,
  FileText,
  Send,
  Trash2,
  Upload,
} from 'lucide-react'
import Markdown from '@/components/Markdown'
import { useApp } from '@/context/AppContext'
import { api, apiFetch, uid } from '@/lib/api'
import type {
  KnowledgeAnswer,
  KnowledgeCitation,
  KnowledgeDocument,
} from '@/types'

interface KnowledgeMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  data?: KnowledgeAnswer
}

interface CitationGroup {
  documentId: string
  title: string
  version: string
  citations: KnowledgeCitation[]
}

function groupCitations(citations: KnowledgeCitation[]): CitationGroup[] {
  const groups = new Map<string, CitationGroup>()
  for (const citation of citations) {
    const existing = groups.get(citation.documentId)
    if (existing) {
      existing.citations.push(citation)
    } else {
      groups.set(citation.documentId, {
        documentId: citation.documentId,
        title: citation.title,
        version: citation.version,
        citations: [citation],
      })
    }
  }
  return Array.from(groups.values())
}

function citationIndexLabel(citations: KnowledgeCitation[]): string {
  const indexes = Array.from(new Set(citations.map((item) => item.index))).sort(
    (left, right) => left - right,
  )
  const ranges: string[] = []
  for (let index = 0; index < indexes.length; index += 1) {
    let end = index
    while (
      end + 1 < indexes.length &&
      indexes[end + 1] === indexes[end] + 1
    ) {
      end += 1
    }
    ranges.push(
      end > index ? `${indexes[index]}-${indexes[end]}` : String(indexes[index]),
    )
    index = end
  }
  return `[${ranges.join(', ')}]`
}

export default function KnowledgePage() {
  const { toast } = useApp()
  const [documents, setDocuments] = useState<KnowledgeDocument[]>([])
  const [messages, setMessages] = useState<KnowledgeMessage[]>([])
  const [question, setQuestion] = useState('')
  const [querying, setQuerying] = useState(false)
  const [title, setTitle] = useState('')
  const [category, setCategory] = useState('general')
  const [version, setVersion] = useState('1.0')
  const [content, setContent] = useState('')
  const [file, setFile] = useState<File | null>(null)
  const [uploading, setUploading] = useState(false)
  const [sessionId] = useState(() => uid('knowledge'))
  const bottomRef = useRef<HTMLDivElement | null>(null)

  async function loadDocuments() {
    try {
      const data = await api.get<{ documents: KnowledgeDocument[] }>(
        '/api/knowledge/documents',
      )
      setDocuments(data.documents)
    } catch (error) {
      toast.error((error as Error).message)
    }
  }

  useEffect(() => {
    void loadDocuments()
  }, [])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages.length, messages.at(-1)?.content])

  async function submitDocument(event: FormEvent) {
    event.preventDefault()
    if (!file && (!title.trim() || !content.trim())) {
      toast.warning('请填写文档标题和内容，或选择文件')
      return
    }
    setUploading(true)
    try {
      if (file) {
        const form = new FormData()
        form.append('file', file)
        form.append('title', title.trim())
        form.append('category', category.trim() || 'general')
        form.append('version', version.trim() || '1.0')
        await apiFetch('/api/knowledge/documents/upload', {
          method: 'POST',
          body: form,
        })
      } else {
        await api.post('/api/knowledge/documents', {
          title: title.trim(),
          content,
          category: category.trim() || 'general',
          version: version.trim() || '1.0',
          sourceType: 'manual',
        })
      }
      setTitle('')
      setContent('')
      setFile(null)
      await loadDocuments()
      toast.success('文档已入库并完成索引')
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setUploading(false)
    }
  }

  async function removeDocument(document: KnowledgeDocument) {
    if (!window.confirm(`确定删除《${document.title}》及全部索引吗？`)) return
    try {
      await api.delete(`/api/knowledge/documents/${document.id}`)
      await loadDocuments()
      toast.success('文档已删除')
    } catch (error) {
      toast.error((error as Error).message)
    }
  }

  async function ask(event: FormEvent) {
    event.preventDefault()
    const value = question.trim()
    if (!value || querying) return
    const userMessage: KnowledgeMessage = {
      id: uid('knowledge-user'),
      role: 'user',
      content: value,
    }
    const history = messages.slice(-8).map((item) => ({
      role: item.role,
      content: item.content,
    }))
    setMessages((items) => [...items, userMessage])
    setQuestion('')
    setQuerying(true)
    try {
      const data = await api.post<KnowledgeAnswer>('/api/knowledge/query', {
        question: value,
        sessionId,
        history,
      })
      setMessages((items) => [
        ...items,
        {
          id: uid('knowledge-ai'),
          role: 'assistant',
          content: data.answer,
          data,
        },
      ])
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setQuerying(false)
    }
  }

  const latest = [...messages].reverse().find((item) => item.data)?.data

  return (
    <div className="knowledge-page">
      <aside className="knowledge-side">
        <div className="knowledge-side-heading">
          <span><BookOpenText size={17} /></span>
          <div>
            <strong>文档中心</strong>
            <small>{documents.length} 份个人文档</small>
          </div>
        </div>

        <form className="knowledge-form" onSubmit={submitDocument}>
          <input
            className="input"
            value={title}
            onChange={(event) => setTitle(event.target.value)}
            placeholder="文档标题"
          />
          <div className="knowledge-form-row">
            <input
              className="input"
              value={category}
              onChange={(event) => setCategory(event.target.value)}
              placeholder="分类，例如 travel"
            />
            <input
              className="input"
              value={version}
              onChange={(event) => setVersion(event.target.value)}
              placeholder="版本"
            />
          </div>
          <textarea
            className="input"
            rows={5}
            value={content}
            onChange={(event) => {
              setContent(event.target.value)
              if (event.target.value) setFile(null)
            }}
            placeholder="粘贴制度、规范、FAQ 或文档正文；支持 Markdown 标题分节"
          />
          <label className="knowledge-file">
            <FileText size={14} />
            {file ? file.name : '或选择 TXT / MD / CSV / PDF'}
            <input
              type="file"
              accept=".txt,.md,.markdown,.csv,.pdf"
              onChange={(event) => setFile(event.target.files?.[0] ?? null)}
            />
          </label>
          <button className="btn primary full" disabled={uploading}>
            {uploading ? <span className="spinner light" /> : <Upload size={15} />}
            入库并建立索引
          </button>
        </form>

        <div className="knowledge-docs">
          {documents.map((item) => (
            <article key={item.id}>
              <span><FileText size={15} /></span>
              <div>
                <strong>{item.title}</strong>
                <small>
                  {item.category} · v{item.version} · {item.chunkCount} 个索引块
                </small>
              </div>
              <button
                className="icon-btn"
                onClick={() => void removeDocument(item)}
                aria-label="删除文档"
              >
                <Trash2 size={14} />
              </button>
            </article>
          ))}
          {!documents.length && (
            <p className="knowledge-empty">当前账号还没有文档，先添加一份资料。</p>
          )}
        </div>
      </aside>

      <section className="knowledge-chat">
        <div className="knowledge-messages">
          {!messages.length && (
            <div className="knowledge-welcome">
              <div className="welcome-icon">📚</div>
              <h2>只检索你的个人知识库</h2>
              <p>这里只使用当前账号上传的资料；问题会经过 Query Rewrite、混合检索、重排和证据生成，并返回原文引用。</p>
            </div>
          )}
          {messages.map((message) => (
            <div
              key={message.id}
              className={`knowledge-message ${message.role}`}
            >
              <div className="knowledge-message-role">
                {message.role === 'user' ? '我' : 'AI'}
              </div>
              <div className="knowledge-message-body">
                {message.role === 'assistant' ? (
                  <Markdown content={message.content} />
                ) : (
                  <p>{message.content}</p>
                )}
                {message.data?.citations.length ? (
                  <div className="knowledge-citations">
                    {groupCitations(message.data.citations).map((group) => (
                      <details key={group.documentId}>
                        <summary>
                          {citationIndexLabel(group.citations)} {group.title} ·{' '}
                          {group.citations.length} 个片段
                        </summary>
                        <div className="knowledge-citation-chunks">
                          {group.citations.map((citation) => (
                            <div key={citation.chunkId}>
                              <span>
                                [{citation.index}] {citation.section}
                              </span>
                              <p>{citation.quote}</p>
                              <small>分数 {citation.score}</small>
                            </div>
                          ))}
                        </div>
                        <small>
                          文档 {group.documentId} · 版本 {group.version}
                        </small>
                      </details>
                    ))}
                  </div>
                ) : null}
                {message.role === 'assistant' && message.data?.traceId && (
                  <Link
                    className="knowledge-full-trace-link"
                    to={`/traces?traceId=${encodeURIComponent(message.data.traceId)}`}
                  >
                    查看完整 Trace
                  </Link>
                )}
              </div>
            </div>
          ))}
          <div ref={bottomRef} />
        </div>

        <form className="knowledge-composer" onSubmit={ask}>
          <textarea
            className="input"
            rows={2}
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder="询问当前账号知识库中的制度、规范或文档问题"
          />
          <button className="btn primary" disabled={querying}>
            {querying ? <span className="spinner light" /> : <Send size={15} />}
            检索并回答
          </button>
        </form>
      </section>

      <aside className="knowledge-trace">
        <div className="knowledge-trace-heading">执行与证据</div>
        {latest ? (
          <>
            <div className="trace-summary">
              <span>Trace ID</span>
              <Link
                className="knowledge-trace-id-link"
                to={`/traces?traceId=${encodeURIComponent(latest.traceId)}`}
              >
                {latest.traceId}
              </Link>
              <span>当前问题</span>
              <p>{latest.rewrittenQuery}</p>
              <small>置信度 {Math.round(latest.confidence * 100)}%</small>
            </div>
            <div className="trace-steps">
              {latest.stages.map((stage, index) => (
                <div key={`${stage.node}_${index}`}>
                  <i>{index + 1}</i>
                  <span>
                    <strong>{stage.node}</strong>
                    <small>
                      {stage.count !== undefined ? `${stage.count} 条` : ''}
                      {stage.latencyMs !== undefined ? ` · ${stage.latencyMs}ms` : ''}
                    </small>
                  </span>
                </div>
              ))}
            </div>
          </>
        ) : (
          <p className="trace-empty">提出知识问题后，这里会显示 LangGraph 每一步。</p>
        )}
      </aside>
    </div>
  )
}
