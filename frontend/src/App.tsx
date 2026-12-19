import { Navigate, Route, Routes } from 'react-router-dom'
import Layout from '@/components/Layout'
import AuthPage from '@/pages/AuthPage'
import { ProtectedLayout, PublicOnlyRoute } from '@/pages/AuthRoutes'
import FileExtractPage from '@/pages/FileExtractPage'
import KnowledgePage from '@/pages/KnowledgePage'
import MonitorPage from '@/pages/MonitorPage'
import PriceComparePage from '@/pages/PriceComparePage'
import QxChatPage from '@/pages/QxChatPage'
import SettingsPage from '@/pages/SettingsPage'
import TraceExplorerPage from '@/pages/TraceExplorerPage'

export default function App() {
  return (
    <Routes>
      <Route
        path="/login"
        element={
          <PublicOnlyRoute>
            <AuthPage mode="login" />
          </PublicOnlyRoute>
        }
      />
      <Route
        path="/register"
        element={
          <PublicOnlyRoute>
            <AuthPage mode="register" />
          </PublicOnlyRoute>
        }
      />
      <Route element={<ProtectedLayout />}>
        <Route element={<Layout />}>
          <Route index element={<Navigate to="/chat" replace />} />
          <Route path="/chat" element={<QxChatPage />} />
          <Route path="/price-compare" element={<PriceComparePage />} />
          <Route path="/knowledge" element={<KnowledgePage />} />
          <Route path="/file-extract" element={<FileExtractPage />} />
          <Route path="/monitor" element={<MonitorPage />} />
          <Route path="/traces" element={<TraceExplorerPage />} />
          <Route path="/settings" element={<SettingsPage />} />
          <Route path="*" element={<Navigate to="/chat" replace />} />
        </Route>
      </Route>
    </Routes>
  )
}
