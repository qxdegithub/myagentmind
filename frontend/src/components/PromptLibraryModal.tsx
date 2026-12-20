import { FormEvent, useEffect, useState } from 'react'
import { FilePlus2, Plus, RefreshCw, Save, Trash2, X } from 'lucide-react'
import { useApp } from '@/context/AppContext'
import { api, formatTime } from '@/lib/api'
import type {
  ExtractField,
  PromptLibraryDetail,
  PromptLibraryItem,
} from '@/types'

const sourceLabels: Record<PromptLibraryItem['source_type'], string> = {
  auto_generated: '自动生成',
  manual: '手动新建',
  copied: '另存副本',
}

interface PromptLibraryModalProps {
  onClose: () => void
  onUse: (prompt: PromptLibraryDetail) => void
}

export default function PromptLibraryModal({
  onClose,
  onUse,
}: PromptLibraryModalProps) {
  const { toast } = useApp()
  const [items, setItems] = useState<PromptLibraryItem[]>([])
  const [selected, setSelected] = useState<PromptLibraryDetail | null>(null)
  const [creating, setCreating] = useState(false)
  const [name, setName] = useState('')
  const [remark, setRemark] = useState('')
  const [fields, setFields] = useState<ExtractField[]>([{ name: '', requirement: '' }])
  const [content, setContent] = useState('')
  const [busy, setBusy] = useState(false)
  const [confirmingDelete, setConfirmingDelete] = useState(false)

  async function loadList() {
    try {
      const data = await api.get<{ prompts: PromptLibraryItem[] }>(
        '/api/prompt-library/list',
      )
      setItems(data.prompts)
    } catch (error) {
      toast.error((error as Error).message)
    }
  }

  useEffect(() => {
    void loadList()
  }, [])

  async function choose(item: PromptLibraryItem) {
    setCreating(false)
    setConfirmingDelete(false)
    try {
      const detail = await api.get<PromptLibraryDetail>(
        `/api/prompt-library/${item.id}`,
      )
      setSelected(detail)
      setName(detail.name)
      setRemark(detail.remark)
      setFields(
        detail.related_fields.length
          ? detail.related_fields.map((field) => ({
              name: field.name,
              requirement: field.requirement ?? '',
            }))
          : [{ name: '', requirement: '' }],
      )
      setContent(detail.prompt_content)
    } catch (error) {
      toast.error((error as Error).message)
    }
  }

  function startCreating() {
    setSelected(null)
    setCreating(true)
    setConfirmingDelete(false)
    setName('')
    setRemark('')
    setFields([{ name: '', requirement: '' }])
    setContent('')
  }

  function normalizedFields() {
    return fields
      .map((field) => ({
        name: field.name.trim(),
        ...(field.requirement?.trim()
          ? { requirement: field.requirement.trim() }
          : {}),
      }))
      .filter((field) => field.name)
  }

  async function save(sourceType: 'manual' | 'update') {
    if (!name.trim() || !content.trim()) {
      toast.warning('请填写提示词名称和正文')
      return
    }
    const fieldList = normalizedFields()
    if (fieldList.some((field) => !field.name)) {
      toast.warning('字段名称不能为空')
      return
    }
    setBusy(true)
    try {
      const payload = {
        name: name.trim(),
        related_fields: fieldList,
        remark: remark.trim(),
        prompt_content: content.trim(),
      }
      let detail: PromptLibraryDetail
      if (sourceType === 'update' && selected) {
        detail = await api.put<PromptLibraryDetail>(
          `/api/prompt-library/${selected.id}`,
          payload,
        )
      } else {
        detail = await api.post<PromptLibraryDetail>('/api/prompt-library', {
          ...payload,
          source_type: sourceType,
        })
      }
      await loadList()
      setSelected(detail)
      setCreating(false)
      toast.success(
        sourceType === 'update'
          ? '提示词已保存'
          : '提示词已创建',
      )
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function remove() {
    if (!selected) return
    setBusy(true)
    try {
      const result = await api.delete<{ success: boolean }>(
        `/api/prompt-library/${selected.id}`,
      )
      if (!result.success) {
        throw new Error('提示词不存在或已经被删除')
      }
      setSelected(null)
      setCreating(false)
      setConfirmingDelete(false)
      setName('')
      setRemark('')
      setFields([{ name: '', requirement: '' }])
      setContent('')
      await loadList()
      toast.success('提示词已删除')
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function regenerate() {
    if (!selected) return
    if (!name.trim()) {
      toast.warning('请填写提示词名称')
      return
    }
    const fieldList = normalizedFields()
    if (!fieldList.length) {
      toast.warning('请至少填写一个关联字段')
      return
    }
    setBusy(true)
    setConfirmingDelete(false)
    try {
      const detail = await api.post<PromptLibraryDetail>(
        `/api/prompt-library/${selected.id}/regenerate`,
        {
          name: name.trim(),
          related_fields: fieldList,
          remark: remark.trim(),
        },
      )
      setSelected(detail)
      setName(detail.name)
      setRemark(detail.remark)
      setFields(
        detail.related_fields.length
          ? detail.related_fields.map((field) => ({
              name: field.name,
              requirement: field.requirement ?? '',
            }))
          : [{ name: '', requirement: '' }],
      )
      setContent(detail.prompt_content)
      await loadList()
      toast.success('提示词已重新生成并保存')
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setBusy(false)
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault()
    void save(creating ? 'manual' : 'update')
  }

  return (
    <div className="modal-backdrop" role="presentation" onMouseDown={onClose}>
      <section
        className="modal-card prompt-library-modal"
        onMouseDown={(event) => event.stopPropagation()}
      >
        <div className="modal-heading">
          <div>
            <span>EXTRACTION PROMPTS</span>
            <h2>提示词库</h2>
            <p>提示词与正文均按当前账号保存在数据库中。</p>
          </div>
          <button className="icon-btn" onClick={onClose} aria-label="关闭提示词库">
            <X size={17} />
          </button>
        </div>

        <div className="prompt-library-layout">
          <aside className="prompt-library-list">
            <button className="btn primary full" onClick={startCreating}>
              <FilePlus2 size={14} /> 新建提示词
            </button>
            <div className="prompt-list-scroll">
              {items.map((item) => (
                <button
                  key={item.id}
                  className={selected?.id === item.id && !creating ? 'active' : ''}
                  onClick={() => void choose(item)}
                >
                  <div>
                    <strong>{item.name}</strong>
                    <span>{sourceLabels[item.source_type]}</span>
                  </div>
                  <small>
                    {item.related_fields.map((field) => field.name).join('、') || '未关联字段'}
                  </small>
                  <time>{formatTime(item.updated_at)}</time>
                </button>
              ))}
              {!items.length && (
                <p className="prompt-library-empty">当前账号还没有提示词。</p>
              )}
            </div>
          </aside>

          <form className="prompt-library-editor" onSubmit={submit}>
            {!selected && !creating ? (
              <div className="prompt-editor-empty">
                <FilePlus2 size={30} />
                <h3>选择或新建提示词</h3>
                <p>已有提示词可以查看、编辑、另存或直接用于文件提取。</p>
                <button type="button" className="btn primary" onClick={startCreating}>
                  <Plus size={14} /> 新建手动提示词
                </button>
              </div>
            ) : (
              <>
                <div className="prompt-editor-heading">
                  <strong>{creating ? '新建提示词' : selected?.name}</strong>
                  {selected && (
                    <span>{sourceLabels[selected.source_type]}</span>
                  )}
                </div>
                <label>
                  <span>提示词名称</span>
                  <input
                    className="input"
                    value={name}
                    onChange={(event) => setName(event.target.value)}
                    maxLength={128}
                    placeholder="例如：采购文件关键字段提取"
                    required
                  />
                </label>
                <label>
                  <span>备注</span>
                  <input
                    className="input"
                    value={remark}
                    onChange={(event) => setRemark(event.target.value)}
                    maxLength={2000}
                    placeholder="可选"
                  />
                </label>
                <div className="prompt-fields-editor">
                  <div className="prompt-fields-heading">
                    <span>关联字段</span>
                    <button
                      type="button"
                      className="link-btn"
                      onClick={() =>
                        setFields((current) => [
                          ...current,
                          { name: '', requirement: '' },
                        ])
                      }
                    >
                      <Plus size={13} /> 添加字段
                    </button>
                  </div>
                  {fields.map((field, index) => (
                    <div key={index}>
                      <input
                        className="input"
                        value={field.name}
                        onChange={(event) =>
                          setFields((current) =>
                            current.map((item, itemIndex) =>
                              itemIndex === index
                                ? { ...item, name: event.target.value }
                                : item,
                            ),
                          )
                        }
                        placeholder="字段名称"
                      />
                      <input
                        className="input"
                        value={field.requirement ?? ''}
                        onChange={(event) =>
                          setFields((current) =>
                            current.map((item, itemIndex) =>
                              itemIndex === index
                                ? { ...item, requirement: event.target.value }
                                : item,
                            ),
                          )
                        }
                        placeholder="字段要求（可选）"
                      />
                      <button
                        type="button"
                        className="icon-btn"
                        onClick={() =>
                          setFields((current) =>
                            current.length === 1
                              ? [{ name: '', requirement: '' }]
                              : current.filter((_, itemIndex) => itemIndex !== index),
                          )
                        }
                      >
                        <X size={14} />
                      </button>
                    </div>
                  ))}
                </div>
                <label className="prompt-content-field">
                  <span>提示词正文</span>
                  <textarea
                    className="input code-input"
                    rows={10}
                    value={content}
                    onChange={(event) => setContent(event.target.value)}
                    placeholder="输入用于第二层字段提取的完整提示词"
                    required
                  />
                </label>
                {selected && confirmingDelete && (
                  <div
                    className="prompt-delete-confirm"
                    role="alertdialog"
                    aria-label="确认删除提示词"
                  >
                    <div>
                      <strong>确认删除“{selected.name}”？</strong>
                      <p>删除后该提示词不会再出现在当前账号的提示词库中。</p>
                    </div>
                    <div className="prompt-delete-confirm-actions">
                      <button
                        type="button"
                        className="btn ghost small"
                        disabled={busy}
                        onClick={() => setConfirmingDelete(false)}
                      >
                        取消
                      </button>
                      <button
                        type="button"
                        className="btn danger-ghost small"
                        disabled={busy}
                        onClick={() => void remove()}
                      >
                        {busy ? '删除中...' : '确认删除'}
                      </button>
                    </div>
                  </div>
                )}
                <div className="prompt-editor-actions">
                  {selected && (
                    <button
                      type="button"
                      className="btn danger-ghost"
                      disabled={busy}
                      onClick={() => setConfirmingDelete(true)}
                    >
                      <Trash2 size={14} /> 删除
                    </button>
                  )}
                  {selected && (
                    <button
                      type="button"
                      className="btn ghost"
                      disabled={busy}
                      onClick={() => void regenerate()}
                    >
                      <RefreshCw size={14} /> 重新生成
                    </button>
                  )}
                  <button type="button" className="btn primary" disabled={busy}>
                    <Save size={14} /> {creating ? '保存提示词' : '覆盖保存'}
                  </button>
                  {selected && (
                    <button
                      type="button"
                      className="btn ghost"
                      onClick={() => onUse(selected)}
                    >
                      使用此提示词
                    </button>
                  )}
                </div>
              </>
            )}
          </form>
        </div>
      </section>
    </div>
  )
}
