import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react'
import type { ToastType } from '@/types'

interface ToastItem {
  id: number
  type: ToastType
  message: string
}

interface AppContextValue {
  theme: 'light' | 'dark'
  toggleTheme: () => void
  toasts: ToastItem[]
  toast: {
    success: (message: string) => void
    error: (message: string) => void
    warning: (message: string) => void
    info: (message: string) => void
  }
}

const AppContext = createContext<AppContextValue | null>(null)
let toastSeq = 0

export function AppProvider({ children }: { children: ReactNode }) {
  const [theme, setTheme] = useState<'light' | 'dark'>(() => {
    const saved = localStorage.getItem('workmind-theme')
    return saved === 'dark' ? 'dark' : 'light'
  })
  const [toasts, setToasts] = useState<ToastItem[]>([])

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    localStorage.setItem('workmind-theme', theme)
  }, [theme])

  const showToast = useCallback((message: string, type: ToastType) => {
    const id = ++toastSeq
    setToasts((items) => [...items, { id, message, type }])
    window.setTimeout(() => {
      setToasts((items) => items.filter((item) => item.id !== id))
    }, 3200)
  }, [])

  const toast = useMemo(
    () => ({
      success: (message: string) => showToast(message, 'success'),
      error: (message: string) => showToast(message, 'error'),
      warning: (message: string) => showToast(message, 'warning'),
      info: (message: string) => showToast(message, 'info'),
    }),
    [showToast],
  )

  const value = useMemo(
    () => ({
      theme,
      toggleTheme: () => setTheme((item) => (item === 'light' ? 'dark' : 'light')),
      toasts,
      toast,
    }),
    [theme, toasts, toast],
  )

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>
}

export function useApp() {
  const context = useContext(AppContext)
  if (!context) throw new Error('useApp must be used inside AppProvider')
  return context
}
