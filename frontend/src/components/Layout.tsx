import { useEffect, useState } from 'react'
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'
import {
  ArrowLeftRight,
  BarChart3,
  BookOpenText,
  BriefcaseBusiness,
  CheckCircle2,
  CircleAlert,
  FileSearch,
  Info,
  LogOut,
  Menu,
  MessageSquareText,
  Moon,
  Search,
  Settings2,
  Sun,
  X,
  type LucideIcon,
} from 'lucide-react'
import { useApp } from '@/context/AppContext'
import { useAuth } from '@/context/AuthContext'
import { api } from '@/lib/api'
import type { ModelConfig } from '@/types'

const pageMeta: Record<string, { title: string; desc: string; icon: LucideIcon }> = {
  '/chat': {
    title: 'QX客服',
    desc: '订单、物流、退款、退货、RAG 与 LangGraph 人工审批',
    icon: MessageSquareText,
  },
  '/price-compare': {
    title: '比价多 Agent',
    desc: '三平台比价、查库、报告、黑板与人工审核工单',
    icon: ArrowLeftRight,
  },
  '/knowledge': {
    title: '企业知识助手',
    desc: '账号隔离知识库、混合检索、引用与 Trace',
    icon: BookOpenText,
  },
  '/file-extract': {
    title: '文件提取',
    desc: '文件解析、提示词库、字段提取与全链路日志',
    icon: FileSearch,
  },
  '/monitor': {
    title: '用量与成本看板',
    desc: 'Token、费用、缓存与响应延迟',
    icon: BarChart3,
  },
  '/traces': {
    title: 'Trace 查询',
    desc: '',
    icon: Search,
  },
  '/settings': {
    title: '账户与模型配置',
    desc: '管理当前账号使用的模型服务',
    icon: Settings2,
  },
}

const navItems = [
  { to: '/chat', label: '智能对话', icon: MessageSquareText },
  { to: '/price-compare', label: '比价助手', icon: ArrowLeftRight },
  { to: '/knowledge', label: '知识助手', icon: BookOpenText },
  { to: '/file-extract', label: '文件提取', icon: FileSearch },
  { to: '/monitor', label: '用量看板', icon: BarChart3 },
  { to: '/traces', label: 'Trace 查询', icon: Search },
  { to: '/settings', label: '账户设置', icon: Settings2 },
]

export default function Layout() {
  const { theme, toggleTheme, toasts } = useApp()
  const { user, logout } = useAuth()
  const location = useLocation()
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [health, setHealth] = useState<{ model?: string; online: boolean }>({
    online: false,
  })
  const [modelConfig, setModelConfig] = useState<ModelConfig | null>(null)
  const meta = pageMeta[location.pathname] ?? pageMeta['/chat']
  const PageIcon = meta.icon
  const runtimeLabel = !health.online
    ? '后端未连接'
    : modelConfig
      ? modelConfig.useDemoMode
        ? '本地演示模式'
        : `个人模型 · ${modelConfig.model}`
      : health.model === 'local-demo'
        ? '本地演示模式'
        : health.model

  useEffect(() => {
    document.title = `${meta.title} — MyAgentMind`
    setSidebarOpen(false)
  }, [location.pathname, meta.title])

  useEffect(() => {
    let active = true
    api
      .get<{ model: string }>('/health')
      .then((data) => active && setHealth({ online: true, model: data.model }))
      .catch(() => active && setHealth({ online: false }))
    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    const loadModelConfig = () => {
      api
        .get<ModelConfig>('/api/auth/model-config')
        .then(setModelConfig)
        .catch(() => setModelConfig(null))
    }
    loadModelConfig()
    window.addEventListener('workmind:model-updated', loadModelConfig)
    return () => window.removeEventListener('workmind:model-updated', loadModelConfig)
  }, [])

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? 'open' : ''}`}>
        <div className="sidebar-logo">
          <div className="brand-mark">
            <BriefcaseBusiness size={19} />
          </div>
          <div>
            <strong>MyAgentMind</strong>
            <span>AI Workspace</span>
          </div>
          <button
            className="icon-btn sidebar-close"
            onClick={() => setSidebarOpen(false)}
            aria-label="关闭导航"
          >
            <X size={18} />
          </button>
        </div>

        <nav className="sidebar-nav">
          {navItems.map((item) => {
            const Icon = item.icon
            return (
              <NavLink
                key={item.to}
                to={item.to}
                className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}
              >
                <Icon size={17} />
                <span>{item.label}</span>
              </NavLink>
            )
          })}
        </nav>

        <div className="sidebar-footer">
          <button className="theme-toggle" onClick={toggleTheme}>
            {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
            <span>{theme === 'dark' ? '切换浅色模式' : '切换深色模式'}</span>
          </button>
          <div className="version">MyAgentMind v0.1</div>
        </div>
      </aside>

      {sidebarOpen && (
        <button
          className="sidebar-backdrop"
          onClick={() => setSidebarOpen(false)}
          aria-label="关闭导航遮罩"
        />
      )}

      <div className="main-area">
        <header className="app-header">
          <div className="header-left">
            <button
              className="icon-btn mobile-menu"
              onClick={() => setSidebarOpen(true)}
              aria-label="打开导航"
            >
              <Menu size={19} />
            </button>
            <div className="page-heading">
              <h1>
                <PageIcon size={19} />
                {meta.title}
              </h1>
              {meta.desc && <p>{meta.desc}</p>}
            </div>
          </div>
          <div className="header-right">
            <span className={`runtime-badge ${health.online ? 'online' : 'offline'}`}>
              <i />
              {runtimeLabel}
            </span>
            <Link className="user-chip" to="/settings">
              <span>{user?.name.slice(0, 1).toUpperCase()}</span>
              <div>
                <strong>{user?.name}</strong>
                <small>{user?.email}</small>
              </div>
            </Link>
            <button
              className="icon-btn header-logout"
              onClick={() => void logout()}
              aria-label="退出登录"
              title="退出登录"
            >
              <LogOut size={16} />
            </button>
          </div>
        </header>

        <main className="page-content">
          <Outlet />
        </main>
      </div>

      <div className="toast-stack">
        {toasts.map((item) => (
          <div key={item.id} className={`toast toast-${item.type}`}>
            {item.type === 'success' && <CheckCircle2 size={17} />}
            {item.type === 'error' && <CircleAlert size={17} />}
            {item.type === 'warning' && <CircleAlert size={17} />}
            {item.type === 'info' && <Info size={17} />}
            <span>{item.message}</span>
          </div>
        ))}
      </div>
    </div>
  )
}
