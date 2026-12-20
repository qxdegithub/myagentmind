import { FormEvent, useState } from 'react'
import { Link, Navigate, useNavigate } from 'react-router-dom'
import {
  ArrowRight,
  BriefcaseBusiness,
  Check,
  CircleAlert,
  KeyRound,
  LockKeyhole,
  Mail,
  ShieldCheck,
  Sparkles,
  UserRound,
} from 'lucide-react'
import { useApp } from '@/context/AppContext'
import { useAuth } from '@/context/AuthContext'

interface AuthPageProps {
  mode: 'login' | 'register'
}

export default function AuthPage({ mode }: AuthPageProps) {
  const { user, login, register } = useAuth()
  const { toast } = useApp()
  const navigate = useNavigate()
  const [name, setName] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [formError, setFormError] = useState('')
  const [busy, setBusy] = useState(false)
  const isRegister = mode === 'register'

  if (user) return <Navigate to="/chat" replace />

  async function handleSubmit(event: FormEvent) {
    event.preventDefault()
    setFormError('')
    if (isRegister && password !== confirmPassword) {
      const message = '两次输入的密码不一致'
      setFormError(message)
      return
    }
    setBusy(true)
    try {
      if (isRegister) {
        await register(name.trim(), email.trim(), password)
        toast.success('账号创建成功')
      } else {
        await login(email.trim(), password)
      }
      navigate('/chat', { replace: true })
    } catch (error) {
      const message = (error as Error).message || (isRegister ? '注册失败' : '登录失败')
      setFormError(message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="auth-page">
      <section className="auth-showcase">
        <div className="auth-brand">
          <div className="brand-mark">
            <BriefcaseBusiness size={21} />
          </div>
          <div>
            <strong>MyAgentMind</strong>
            <span>个人 AI 工作空间</span>
          </div>
        </div>

        <div className="auth-story">
          <span className="auth-kicker">
            <Sparkles size={14} />
            每个账号都有独立空间
          </span>
          <h1>你的模型、对话与资料，只属于你的账号。</h1>
          <p>
            使用自己的模型服务，账号间的会话、用量与后续知识库资料相互隔离。
          </p>
          <div className="auth-benefits">
            <div>
              <span><Check size={15} /></span>
              单独配置 API Key、Base URL 与模型名称
            </div>
            <div>
              <span><ShieldCheck size={15} /></span>
              会话、知识库、模型配置和用量按账号强制隔离
            </div>
            <div>
              <span><KeyRound size={15} /></span>
              密钥保存后不再返回浏览器
            </div>
          </div>
        </div>

        <div className="auth-showcase-footer">
          <span>个人知识库、会话与文件记录均按账号隔离</span>
          <i />
        </div>
      </section>

      <section className="auth-form-area">
        <div className="auth-form-card">
          <div className="auth-form-heading">
            <span>{isRegister ? '创建账号' : '欢迎回来'}</span>
            <h2>{isRegister ? '开始使用 MyAgentMind' : '登录你的工作空间'}</h2>
            <p>
              {isRegister
                ? '注册后即可配置自己的模型服务。'
                : '使用邮箱和密码继续。'}
            </p>
          </div>

          <form className="auth-form" onSubmit={handleSubmit}>
            {formError && (
              <div className="auth-error" role="alert" aria-live="assertive">
                <CircleAlert size={16} />
                <span>{formError}</span>
              </div>
            )}

            {isRegister && (
              <label>
                <span>昵称</span>
                <div className="auth-input">
                  <UserRound size={16} />
                  <input
                    value={name}
                    onChange={(event) => setName(event.target.value)}
                    minLength={2}
                    maxLength={30}
                    placeholder="怎么称呼你"
                    autoComplete="name"
                    required
                  />
                </div>
              </label>
            )}

            <label>
              <span>邮箱</span>
              <div className="auth-input">
                <Mail size={16} />
                <input
                  type="email"
                  value={email}
                  onChange={(event) => setEmail(event.target.value)}
                  placeholder="name@example.com"
                  autoComplete="email"
                  required
                />
              </div>
            </label>

            <label>
              <span>密码</span>
              <div className="auth-input">
                <LockKeyhole size={16} />
                <input
                  type="password"
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                  minLength={isRegister ? 8 : 1}
                  maxLength={128}
                  placeholder={isRegister ? '至少 8 个字符' : '输入密码'}
                  autoComplete={isRegister ? 'new-password' : 'current-password'}
                  required
                />
              </div>
            </label>

            {isRegister && (
              <label>
                <span>确认密码</span>
                <div className="auth-input">
                  <LockKeyhole size={16} />
                  <input
                    type="password"
                    value={confirmPassword}
                    onChange={(event) => setConfirmPassword(event.target.value)}
                    minLength={8}
                    maxLength={128}
                    placeholder="再次输入密码"
                    autoComplete="new-password"
                    required
                  />
                </div>
              </label>
            )}

            <button className="btn primary large auth-submit" disabled={busy}>
              {busy && <span className="spinner light" />}
              {isRegister ? '创建并进入' : '登录'}
              {!busy && <ArrowRight size={16} />}
            </button>
          </form>

          <p className="auth-switch">
            {isRegister ? '已经有账号？' : '还没有账号？'}
            <Link to={isRegister ? '/login' : '/register'}>
              {isRegister ? '直接登录' : '立即注册'}
            </Link>
          </p>
        </div>
      </section>
    </div>
  )
}
