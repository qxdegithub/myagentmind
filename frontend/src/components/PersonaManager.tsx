import { FormEvent, useEffect, useState } from 'react'
import {
  Bot,
  Plus,
  Save,
  Trash2,
  UsersRound,
  X,
} from 'lucide-react'
import { useApp } from '@/context/AppContext'
import { api } from '@/lib/api'
import type { Persona } from '@/types'

const emptyForm = {
  label: '',
  icon: '✨',
  desc: '',
  prompt: '',
}

interface PersonaManagerProps {
  onClose: () => void
  onChanged: () => void
}

export default function PersonaManager({
  onClose,
  onChanged,
}: PersonaManagerProps) {
  const { toast } = useApp()
  const [personas, setPersonas] = useState<Persona[]>([])
  const [selected, setSelected] = useState<Persona | null>(null)
  const [creating, setCreating] = useState(false)
  const [form, setForm] = useState(emptyForm)
  const [saving, setSaving] = useState(false)

  function choosePersona(persona: Persona) {
    setCreating(false)
    setSelected(persona)
    setForm({
      label: persona.label,
      icon: persona.icon,
      desc: persona.desc,
      prompt: persona.prompt,
    })
  }

  async function loadPersonas(preferredId?: string) {
    try {
      const data = await api.get<{ personas: Persona[] }>('/api/chat/personas')
      setPersonas(data.personas)
      const next =
        data.personas.find((item) => item.id === preferredId) ??
        data.personas[0] ??
        null
      if (next) {
        choosePersona(next)
      } else {
        setSelected(null)
        setCreating(false)
        setForm(emptyForm)
      }
    } catch (error) {
      toast.error((error as Error).message)
    }
  }

  useEffect(() => {
    void loadPersonas()
  }, [])

  function startCreating() {
    setSelected(null)
    setCreating(true)
    setForm(emptyForm)
  }

  async function savePersona(event: FormEvent) {
    event.preventDefault()
    if (!form.label.trim() || !form.prompt.trim()) {
      toast.warning('请填写人设名称和系统提示词')
      return
    }
    setSaving(true)
    try {
      const saved = creating
        ? await api.post<Persona>('/api/chat/personas', form)
        : await api.put<Persona>(
            `/api/chat/personas/${selected?.id}`,
            form,
          )
      await loadPersonas(saved.id)
      onChanged()
      toast.success(creating ? '人设已创建' : '人设已保存')
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setSaving(false)
    }
  }

  async function removePersona() {
    if (!selected) return
    if (!window.confirm(`确定删除人设“${selected.label}”吗？`)) return
    try {
      await api.delete(`/api/chat/personas/${selected.id}`)
      await loadPersonas()
      onChanged()
      toast.success('人设已删除')
    } catch (error) {
      toast.error((error as Error).message)
    }
  }

  return (
    <div className="modal-backdrop" role="presentation" onMouseDown={onClose}>
      <section
        className="modal-card persona-modal"
        onMouseDown={(event) => event.stopPropagation()}
      >
        <div className="modal-heading">
          <div>
            <span><UsersRound size={15} /> 智能对话</span>
            <h2>我的人设</h2>
            <p>所有人设都保存在当前账号下，均可修改或删除。</p>
          </div>
          <button className="icon-btn" onClick={onClose} aria-label="关闭人设管理">
            <X size={17} />
          </button>
        </div>

        <div className="persona-layout">
          <div className="persona-list">
            {personas.map((persona) => (
              <button
                type="button"
                key={persona.id}
                className={`persona-item ${selected?.id === persona.id ? 'active' : ''}`}
                onClick={() => choosePersona(persona)}
              >
                <span>{persona.icon}</span>
                <div>
                  <strong>{persona.label}</strong>
                  <small>{persona.desc || '未填写简介'}</small>
                </div>
                <em className={persona.isDefault ? '' : 'custom'}>
                  {persona.isDefault ? '默认' : '自定义'}
                </em>
              </button>
            ))}
            {!personas.length && (
              <div className="persona-list-empty">当前账号还没有人设</div>
            )}
          </div>

          <form className="persona-editor" onSubmit={savePersona}>
            {!selected && !creating ? (
              <div className="persona-empty">
                <Bot size={30} />
                <h3>当前账号还没有人设</h3>
                <p>创建一个人设后，就可以在智能对话中选择并使用。</p>
                <button type="button" className="btn primary" onClick={startCreating}>
                  <Plus size={14} />
                  新建人设
                </button>
              </div>
            ) : (
              <>
                <button
                  type="button"
                  className="btn ghost small persona-new-inline"
                  onClick={startCreating}
                >
                  <Plus size={14} />
                  新建
                </button>
                <div className="persona-form-heading">
                  <strong>{creating ? '新建人设' : '编辑人设'}</strong>
                </div>
                <div className="persona-basic-fields">
                  <label>
                    <span>图标</span>
                    <input
                      className="input"
                      value={form.icon}
                      onChange={(event) =>
                        setForm((value) => ({ ...value, icon: event.target.value }))
                      }
                      maxLength={8}
                    />
                  </label>
                  <label>
                    <span>名称</span>
                    <input
                      className="input"
                      value={form.label}
                      onChange={(event) =>
                        setForm((value) => ({ ...value, label: event.target.value }))
                      }
                      maxLength={20}
                      placeholder="例如：项目顾问"
                      required
                    />
                  </label>
                </div>
                <label>
                  <span>简介</span>
                  <input
                    className="input"
                    value={form.desc}
                    onChange={(event) =>
                      setForm((value) => ({ ...value, desc: event.target.value }))
                    }
                    maxLength={80}
                    placeholder="这个人设擅长什么"
                  />
                </label>
                <label>
                  <span>系统提示词</span>
                  <textarea
                    className="input"
                    rows={8}
                    value={form.prompt}
                    onChange={(event) =>
                      setForm((value) => ({ ...value, prompt: event.target.value }))
                    }
                    maxLength={4000}
                    placeholder="描述助手的身份、专业能力、回答方式和注意事项"
                    required
                  />
                </label>
                <div className="persona-actions">
                  {!creating && selected && (
                    <button
                      type="button"
                      className="btn danger-ghost"
                      onClick={() => void removePersona()}
                    >
                      <Trash2 size={14} />
                      删除
                    </button>
                  )}
                  <button className="btn primary" disabled={saving}>
                    {saving ? <span className="spinner light" /> : <Save size={14} />}
                    {creating ? '创建人设' : '保存人设'}
                  </button>
                </div>
              </>
            )}
          </form>
        </div>
      </section>
    </div>
  )
}
