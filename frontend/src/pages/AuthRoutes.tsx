import { Navigate, Outlet } from 'react-router-dom'
import { BriefcaseBusiness } from 'lucide-react'
import { useAuth } from '@/context/AuthContext'

export function ProtectedLayout() {
  const { user, loading } = useAuth()

  if (loading) {
    return (
      <div className="auth-loading">
        <div className="brand-mark">
          <BriefcaseBusiness size={22} />
        </div>
        <span className="spinner" />
        <p>正在进入工作空间...</p>
      </div>
    )
  }
  if (!user) return <Navigate to="/login" replace />
  return <Outlet />
}

export function PublicOnlyRoute({ children }: { children: React.ReactNode }) {
  const { user, loading } = useAuth()
  if (loading) return null
  if (user) return <Navigate to="/chat" replace />
  return children
}
