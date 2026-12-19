import { FormEvent, useState } from 'react'
import { Save, UserRound, X } from 'lucide-react'
import { useApp } from '@/context/AppContext'
import { api } from '@/lib/api'
import type { UserProfile } from '@/types'

interface ProfileEditorProps {
  profile: UserProfile
  onClose: () => void
  onSaved: (profile: UserProfile) => void
}

export default function ProfileEditor({
  profile,
  onClose,
  onSaved,
}: ProfileEditorProps) {
  const { toast } = useApp()
  const [name, setName] = useState(profile.name ?? '')
  const [dept, setDept] = useState(profile.dept ?? '')
  const [techLevel, setTechLevel] = useState(profile.techLevel ?? '')
  const [currentGoal, setCurrentGoal] = useState(profile.currentGoal ?? '')
  const [stacks, setStacks] = useState(
    (profile.primaryStack ?? []).join('、'),
  )
  const [prefersShort, setPrefersShort] = useState(
    Boolean(profile.prefersShort),
  )
  const [prefersCode, setPrefersCode] = useState(
    Boolean(profile.prefersCode),
  )
  const [autoExtract, setAutoExtract] = useState(
    profile.autoExtract !== false,
  )
  const [saving, setSaving] = useState(false)

  async function handleSubmit(event: FormEvent) {
    event.preventDefault()
    setSaving(true)
    try {
      const saved = await api.put<UserProfile>('/api/chat/profile', {
        name: name.trim(),
        dept: dept.trim(),
        techLevel: techLevel.trim(),
        currentGoal: currentGoal.trim(),
        primaryStack: stacks
          .split(/[、,，\n]/)
          .map((item) => item.trim())
          .filter(Boolean),
        prefersShort,
        prefersCode,
        autoExtract,
      })
      onSaved(saved)
      toast.success('用户画像已保存')
      onClose()
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="modal-backdrop" role="presentation" onMouseDown={onClose}>
      <form
        className="profile-editor modal-card"
        onSubmit={handleSubmit}
        onMouseDown={(event) => event.stopPropagation()}
      >
        <div className="modal-heading">
          <div>
            <span><UserRound size={15} /> 用户画像</span>
            <h2>设置我的画像</h2>
            <p>手动填写的字段不会被对话自动识别覆盖。</p>
          </div>
          <button type="button" className="icon-btn" onClick={onClose}>
            <X size={17} />
          </button>
        </div>

        <div className="profile-editor-grid">
          <label>
            <span>姓名</span>
            <input
              className="input"
              value={name}
              onChange={(event) => setName(event.target.value)}
              placeholder="怎么称呼你"
            />
          </label>
          <label>
            <span>部门 / 团队</span>
            <input
              className="input"
              value={dept}
              onChange={(event) => setDept(event.target.value)}
              placeholder="例如：产品团队"
            />
          </label>
          <label>
            <span>技术水平</span>
            <select
              className="input"
              value={techLevel}
              onChange={(event) => setTechLevel(event.target.value)}
            >
              <option value="">未设置</option>
              <option value="入门">入门</option>
              <option value="进阶">进阶</option>
              <option value="高级">高级</option>
              <option value="专家">专家</option>
            </select>
          </label>
          <label>
            <span>技术栈</span>
            <input
              className="input"
              value={stacks}
              onChange={(event) => setStacks(event.target.value)}
              placeholder="React、Python、FastAPI"
            />
          </label>
          <label className="profile-editor-wide">
            <span>当前目标</span>
            <input
              className="input"
              value={currentGoal}
              onChange={(event) => setCurrentGoal(event.target.value)}
              placeholder="例如：完成个人知识库项目"
            />
          </label>
        </div>

        <div className="profile-choice-group">
          <span>回答偏好</span>
          <label>
            <input
              type="checkbox"
              checked={prefersShort}
              onChange={(event) => setPrefersShort(event.target.checked)}
            />
            回答简短
          </label>
          <label>
            <input
              type="checkbox"
              checked={prefersCode}
              onChange={(event) => setPrefersCode(event.target.checked)}
            />
            包含代码示例
          </label>
        </div>

        <label className="profile-auto-choice">
          <input
            type="checkbox"
            checked={autoExtract}
            onChange={(event) => setAutoExtract(event.target.checked)}
          />
          <span>
            <strong>自动补充画像</strong>
            <small>允许系统从对话中识别并填写尚未手动设置的字段。</small>
          </span>
        </label>

        <div className="modal-actions">
          <button type="button" className="btn ghost" onClick={onClose}>
            取消
          </button>
          <button className="btn primary" disabled={saving}>
            {saving ? <span className="spinner light" /> : <Save size={15} />}
            保存画像
          </button>
        </div>
      </form>
    </div>
  )
}
