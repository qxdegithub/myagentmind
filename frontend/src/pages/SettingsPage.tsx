import { FormEvent, useEffect, useState } from 'react'
import {
  ArrowUpDown,
  Bot,
  CheckCircle2,
  ChevronDown,
  CircleAlert,
  Database,
  Eye,
  EyeOff,
  KeyRound,
  Link2,
  LogOut,
  RefreshCw,
  Save,
  ShieldCheck,
} from 'lucide-react'
import { useApp } from '@/context/AppContext'
import { useAuth } from '@/context/AuthContext'
import { api } from '@/lib/api'
import type { ModelConfig } from '@/types'

export default function SettingsPage() {
  const { user, logout } = useAuth()
  const { toast } = useApp()
  const [config, setConfig] = useState<ModelConfig | null>(null)
  const [baseUrl, setBaseUrl] = useState('')
  const [model, setModel] = useState('')
  const [apiKey, setApiKey] = useState('')
  const [showKey, setShowKey] = useState(false)
  const [savingMode, setSavingMode] = useState<
    'chat' | 'embedding' | 'reranker' | null
  >(null)
  const [switching, setSwitching] = useState(false)
  const [switchingEmbedding, setSwitchingEmbedding] = useState(false)
  const [switchingReranker, setSwitchingReranker] = useState(false)
  const [models, setModels] = useState<string[]>([])
  const [loadingModels, setLoadingModels] = useState(false)
  const [modelLoadError, setModelLoadError] = useState('')
  const [embedBaseUrl, setEmbedBaseUrl] = useState('')
  const [embedModel, setEmbedModel] = useState('BAAI/bge-m3')
  const [embedApiKey, setEmbedApiKey] = useState('')
  const [showEmbedKey, setShowEmbedKey] = useState(false)
  const [embedModels, setEmbedModels] = useState<string[]>([])
  const [loadingEmbedModels, setLoadingEmbedModels] = useState(false)
  const [embedModelLoadError, setEmbedModelLoadError] = useState('')
  const [rerankBaseUrl, setRerankBaseUrl] = useState('')
  const [rerankModel, setRerankModel] = useState('BAAI/bge-reranker-v2-m3')
  const [rerankApiKey, setRerankApiKey] = useState('')
  const [showRerankKey, setShowRerankKey] = useState(false)
  const [rerankModels, setRerankModels] = useState<string[]>([])
  const [loadingRerankModels, setLoadingRerankModels] = useState(false)
  const [rerankModelLoadError, setRerankModelLoadError] = useState('')
  const [openSection, setOpenSection] = useState<
    'chat' | 'embedding' | 'reranker' | null
  >(null)

  useEffect(() => {
    api
      .get<ModelConfig>('/api/auth/model-config')
      .then((data) => {
        setConfig(data)
        setBaseUrl(data.baseUrl)
        setModel(data.model)
        setEmbedBaseUrl(data.embedBaseUrl || '')
        setEmbedModel(data.embedModel || 'BAAI/bge-m3')
        setRerankBaseUrl(data.rerankBaseUrl || '')
        setRerankModel(data.rerankModel || 'BAAI/bge-reranker-v2-m3')
      })
      .catch((error) => toast.error((error as Error).message))
  }, [toast])

  async function saveConfig(event: FormEvent, clearApiKey = false) {
    event.preventDefault()
    setSavingMode('chat')
    try {
      const data = await api.put<ModelConfig>('/api/auth/model-config', {
        baseUrl: baseUrl.trim(),
        model: model.trim(),
        ...(apiKey.trim() ? { apiKey: apiKey.trim() } : {}),
        clearApiKey,
        useDemoMode: config?.useDemoMode ?? false,
      })
      setConfig(data)
      setApiKey('')
      setShowKey(false)
      window.dispatchEvent(new Event('workmind:model-updated'))
      toast.success(clearApiKey ? '已移除聊天模型 API Key' : '聊天模型配置已保存')
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setSavingMode(null)
    }
  }

  async function saveEmbeddingConfig(
    event: FormEvent,
    clearApiKey = false,
  ) {
    event.preventDefault()
    if (!config) return
    setSavingMode('embedding')
    try {
      const data = await api.put<ModelConfig>('/api/auth/model-config', {
        baseUrl: config.baseUrl,
        model: config.model,
        useDemoMode: config.useDemoMode,
        embedBaseUrl: embedBaseUrl.trim(),
        embedModel: embedModel.trim(),
        ...(embedApiKey.trim() ? { embedApiKey: embedApiKey.trim() } : {}),
        clearEmbedApiKey: clearApiKey,
        useLocalEmbedding: config.useLocalEmbedding,
      })
      setConfig(data)
      setEmbedBaseUrl(data.embedBaseUrl || '')
      setEmbedModel(data.embedModel || 'BAAI/bge-m3')
      setEmbedApiKey('')
      setShowEmbedKey(false)
      toast.success(
        clearApiKey
          ? '已移除 Embedding API Key，默认使用本地向量'
          : data.embeddingMode === 'remote'
            ? 'Embedding 配置已保存，已启用个人 Embedding 服务'
            : 'Embedding 配置已保存，当前使用本地向量',
      )
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setSavingMode(null)
    }
  }

  async function switchEmbeddingMode(useLocal: boolean) {
    if (!config || switchingEmbedding) return
    setSwitchingEmbedding(true)
    try {
      const data = await api.put<ModelConfig>('/api/auth/model-config', {
        baseUrl: config.baseUrl,
        model: config.model,
        useDemoMode: config.useDemoMode,
        useLocalEmbedding: useLocal,
      })
      setConfig(data)
      toast.success(
        useLocal
          ? '已固定使用本地哈希向量'
          : data.embeddingMode === 'remote'
            ? '已切换为个人 Embedding'
            : '已切换为个人 Embedding，请补全并保存配置',
      )
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setSwitchingEmbedding(false)
    }
  }

  async function saveRerankerConfig(
    event: FormEvent,
    clearApiKey = false,
  ) {
    event.preventDefault()
    if (!config) return
    setSavingMode('reranker')
    try {
      const data = await api.put<ModelConfig>('/api/auth/model-config', {
        baseUrl: config.baseUrl,
        model: config.model,
        useDemoMode: config.useDemoMode,
        rerankBaseUrl: rerankBaseUrl.trim(),
        rerankModel: rerankModel.trim(),
        ...(rerankApiKey.trim() ? { rerankApiKey: rerankApiKey.trim() } : {}),
        clearRerankApiKey: clearApiKey,
        useLocalReranker: config.useLocalReranker,
      })
      setConfig(data)
      setRerankBaseUrl(data.rerankBaseUrl || '')
      setRerankModel(data.rerankModel || 'BAAI/bge-reranker-v2-m3')
      setRerankApiKey('')
      setShowRerankKey(false)
      toast.success(
        clearApiKey
          ? '已移除 Reranker API Key，当前使用本地规则'
          : data.rerankerMode === 'remote'
            ? 'Reranker 配置已保存，已启用个人重排模型'
            : 'Reranker 配置已保存，当前使用本地规则',
      )
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setSavingMode(null)
    }
  }

  async function switchRerankerMode(useLocal: boolean) {
    if (!config || switchingReranker) return
    setSwitchingReranker(true)
    try {
      const data = await api.put<ModelConfig>('/api/auth/model-config', {
        baseUrl: config.baseUrl,
        model: config.model,
        useDemoMode: config.useDemoMode,
        useLocalReranker: useLocal,
      })
      setConfig(data)
      toast.success(
        useLocal
          ? '已固定使用本地重排规则'
          : data.rerankerMode === 'remote'
            ? '已切换为个人 Reranker'
            : '已切换为个人 Reranker，请补全并保存配置',
      )
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setSwitchingReranker(false)
    }
  }

  async function switchDemoMode(enabled: boolean) {
    if (!config || switching) return
    setSwitching(true)
    try {
      const data = await api.put<ModelConfig>('/api/auth/model-config', {
        baseUrl: config.baseUrl,
        model: config.model,
        useDemoMode: enabled,
      })
      setConfig(data)
      window.dispatchEvent(new Event('workmind:model-updated'))
      toast.success(enabled ? '已切换为本地演示模式' : '已切换为个人模型')
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setSwitching(false)
    }
  }

  async function loadAvailableModels() {
    if (!baseUrl.trim()) {
      toast.warning('请先填写 Base URL')
      return
    }
    setLoadingModels(true)
    setModelLoadError('')
    try {
      const data = await api.post<{ models: string[] }>(
        '/api/auth/model-config/models',
        {
          baseUrl: baseUrl.trim(),
          ...(apiKey.trim() ? { apiKey: apiKey.trim() } : {}),
        },
      )
      setModels(data.models)
      if (!model.trim() && data.models.length) setModel(data.models[0])
      toast.success(`已获取 ${data.models.length} 个可用模型`)
    } catch (error) {
      const message = (error as Error).message
      setModels([])
      setModelLoadError(message)
      toast.error(message)
    } finally {
      setLoadingModels(false)
    }
  }

  async function loadEmbeddingModels() {
    if (!embedBaseUrl.trim()) {
      toast.warning('请先填写 Embedding Base URL')
      return
    }
    setLoadingEmbedModels(true)
    setEmbedModelLoadError('')
    try {
      const data = await api.post<{ models: string[] }>(
        '/api/auth/model-config/models',
        {
          baseUrl: embedBaseUrl.trim(),
          purpose: 'embedding',
          ...(embedApiKey.trim() ? { apiKey: embedApiKey.trim() } : {}),
        },
      )
      setEmbedModels(data.models)
      if (!embedModel.trim() && data.models.length) {
        setEmbedModel(data.models[0])
      }
      toast.success(`已获取 ${data.models.length} 个可用模型`)
    } catch (error) {
      const message = (error as Error).message
      setEmbedModels([])
      setEmbedModelLoadError(message)
      toast.error(message)
    } finally {
      setLoadingEmbedModels(false)
    }
  }

  async function loadRerankerModels() {
    if (!rerankBaseUrl.trim()) {
      toast.warning('请先填写 Reranker Base URL')
      return
    }
    setLoadingRerankModels(true)
    setRerankModelLoadError('')
    try {
      const data = await api.post<{ models: string[] }>(
        '/api/auth/model-config/models',
        {
          baseUrl: rerankBaseUrl.trim(),
          purpose: 'reranker',
          ...(rerankApiKey.trim() ? { apiKey: rerankApiKey.trim() } : {}),
        },
      )
      setRerankModels(data.models)
      if (!rerankModel.trim() && data.models.length) {
        setRerankModel(data.models[0])
      }
      toast.success(`已获取 ${data.models.length} 个可用模型`)
    } catch (error) {
      const message = (error as Error).message
      setRerankModels([])
      setRerankModelLoadError(message)
      toast.error(message)
    } finally {
      setLoadingRerankModels(false)
    }
  }

  return (
    <div className="settings-page">
      <div className="settings-grid">
        <div className="settings-main">
          <section
            className={`settings-card settings-model-card ${
              openSection === 'chat' ? '' : 'settings-card-collapsed'
            }`}
          >
          <div className="settings-card-heading">
            <div className="settings-icon">
              <Bot size={20} />
            </div>
            <div>
              <span>聊天模型服务</span>
              <h2>对话 API 配置</h2>
              <p>用于对话回答、知识归纳和文件提取；聊天 API Key 不会用于 Embedding。</p>
              {config && (
                <span className={`model-mode-badge mode-${config.useDemoMode ? 'local-demo' : 'user'}`}>
                  {config.useDemoMode ? <CircleAlert size={13} /> : <CheckCircle2 size={13} />}
                  {config.useDemoMode ? '本地演示模式' : `个人模型 · ${config.model}`}
                </span>
              )}
            </div>
            <button
              type="button"
              className={`settings-collapse-btn ${openSection === 'chat' ? 'open' : ''}`}
              aria-expanded={openSection === 'chat'}
              aria-controls="chat-model-settings"
              onClick={() =>
                setOpenSection((current) => (current === 'chat' ? null : 'chat'))
              }
            >
              {openSection === 'chat' ? '收起' : '展开'}
              <ChevronDown size={15} />
            </button>
          </div>

          {openSection === 'chat' && (
          <form
            id="chat-model-settings"
            className="settings-form"
            onSubmit={(event) => saveConfig(event)}
          >
            <div className={`demo-mode-control ${config && !config.useDemoMode ? 'active' : ''}`}>
              <div className="demo-mode-copy">
                <span><Bot size={16} /></span>
                <div>
                  <strong>个人模型</strong>
                  <small>
                    开启后使用当前账号配置的模型服务；关闭后固定使用本地演示模式。
                  </small>
                </div>
              </div>
              <button
                type="button"
                role="switch"
                aria-checked={config ? !config.useDemoMode : false}
                aria-label="切换个人模型"
                className={`mode-switch ${config && !config.useDemoMode ? 'on' : ''}`}
                disabled={!config || switching}
                onClick={() => void switchDemoMode(!(config?.useDemoMode ?? false))}
              >
                <i />
              </button>
            </div>

            <label>
              <span><Link2 size={14} /> 聊天 Base URL</span>
              <input
                className="input code-input"
                value={baseUrl}
                onChange={(event) => {
                  setBaseUrl(event.target.value)
                  setModels([])
                  setModelLoadError('')
                }}
                placeholder="https://api.deepseek.com/v1"
                required
              />
              <small>兼容 OpenAI 接口协议的模型服务地址。</small>
            </label>

            <div className="settings-field">
              <span><Bot size={14} /> 聊天模型名称</span>
              <div className="model-picker">
                <input
                  className="input code-input"
                  value={model}
                  onChange={(event) => setModel(event.target.value)}
                  placeholder="deepseek-chat"
                  required
                />
                <button
                  type="button"
                  className="btn ghost"
                  disabled={loadingModels}
                  onClick={() => void loadAvailableModels()}
                >
                  <RefreshCw size={14} className={loadingModels ? 'spin' : ''} />
                  {loadingModels ? '获取中' : '获取模型'}
                </button>
              </div>
              {models.length > 0 && (
                <div className="model-options" aria-label="可用模型列表">
                  {models.map((item) => (
                    <button
                      type="button"
                      key={item}
                      className={item === model ? 'selected' : ''}
                      onClick={() => setModel(item)}
                    >
                      {item}
                    </button>
                  ))}
                </div>
              )}
              {models.length > 0 && (
                <small>发现 {models.length} 个模型，点击列表选择，也可以手动输入。</small>
              )}
              {modelLoadError && (
                <small className="field-error">{modelLoadError}</small>
              )}
              {!models.length && !modelLoadError && (
                <small>根据 Base URL 获取模型列表，或手动填写模型标识。</small>
              )}
            </div>

            <label>
              <span><KeyRound size={14} /> 聊天模型 API Key</span>
              <div className="secret-input">
                <input
                  className="input code-input"
                  type={showKey ? 'text' : 'password'}
                  value={apiKey}
                  onChange={(event) => setApiKey(event.target.value)}
                  placeholder={
                    config?.hasApiKey
                      ? `已配置 ${config.apiKeyHint}，留空保持不变`
                      : '输入独立的聊天模型 API Key'
                  }
                  autoComplete="off"
                />
                <button
                  type="button"
                  className="icon-btn"
                  onClick={() => setShowKey((value) => !value)}
                  aria-label={showKey ? '隐藏 API Key' : '显示 API Key'}
                >
                  {showKey ? <EyeOff size={16} /> : <Eye size={16} />}
                </button>
              </div>
              <small>仅用于聊天与内容生成，不会用于向量化。保存后不会再次返回浏览器。</small>
            </label>

            <div className="settings-actions">
              <button className="btn primary" disabled={savingMode !== null}>
                {savingMode === 'chat' ? (
                  <span className="spinner light" />
                ) : (
                  <Save size={15} />
                )}
                保存聊天配置
              </button>
              {config?.hasApiKey && (
                <button
                  type="button"
                  className="btn danger-ghost"
                  disabled={savingMode !== null}
                  onClick={(event) => {
                    if (window.confirm('确定移除当前账号保存的聊天模型 API Key 吗？')) {
                      void saveConfig(event, true)
                    }
                  }}
                >
                  移除聊天 API Key
                </button>
              )}
            </div>
          </form>
          )}
          </section>

          <section
            className={`settings-card ${
              openSection === 'embedding' ? '' : 'settings-card-collapsed'
            }`}
          >
            <div className="settings-card-heading">
              <div className="settings-icon">
                <Database size={20} />
              </div>
              <div>
                <span>Embedding 服务</span>
                <h2>向量化配置</h2>
                <p>个人知识库与 QX 客服共用；可随时切换个人 Embedding 或本地向量，API Key 与聊天模型分开。</p>
                {config && (
                  <span
                    className={`model-mode-badge mode-${
                      config.embeddingMode === 'remote' ? 'user' : 'local-demo'
                    }`}
                  >
                    {config.embeddingMode === 'remote' ? (
                      <CheckCircle2 size={13} />
                    ) : (
                      <CircleAlert size={13} />
                    )}
                    {config.embeddingMode === 'remote'
                      ? `个人 Embedding · ${config.embedModel}`
                      : config.useLocalEmbedding
                        ? '本地哈希向量 · 已固定'
                        : '本地哈希向量'}
                  </span>
                )}
              </div>
              <button
                type="button"
                className={`settings-collapse-btn ${
                  openSection === 'embedding' ? 'open' : ''
                }`}
                aria-expanded={openSection === 'embedding'}
                aria-controls="embedding-settings"
                onClick={() =>
                  setOpenSection((current) =>
                    current === 'embedding' ? null : 'embedding',
                  )
                }
              >
                {openSection === 'embedding' ? '收起' : '展开'}
                <ChevronDown size={15} />
              </button>
            </div>

            {openSection === 'embedding' && (
            <form
              id="embedding-settings"
              className="settings-form"
              onSubmit={(event) => void saveEmbeddingConfig(event)}
            >
              <div
                className={`demo-mode-control ${
                  config && !config.useLocalEmbedding ? 'active' : ''
                }`}
              >
                <div className="demo-mode-copy">
                  <span><Database size={16} /></span>
                  <div>
                    <strong>个人 Embedding</strong>
                    <small>
                      开启后使用当前账号配置的 Embedding 服务；关闭后固定使用本地哈希向量，即使已经填写了云端配置。
                    </small>
                  </div>
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-checked={config ? !config.useLocalEmbedding : false}
                  aria-label="切换个人 Embedding"
                  className={`mode-switch ${
                    config && !config.useLocalEmbedding ? 'on' : ''
                  }`}
                  disabled={!config || savingMode !== null || switchingEmbedding}
                  onClick={() =>
                    void switchEmbeddingMode(!(config?.useLocalEmbedding ?? false))
                  }
                >
                  <i />
                </button>
              </div>

              <label>
                <span><Link2 size={14} /> Embedding Base URL</span>
                <input
                  className="input code-input"
                  value={embedBaseUrl}
                  onChange={(event) => {
                    setEmbedBaseUrl(event.target.value)
                    setEmbedModels([])
                    setEmbedModelLoadError('')
                  }}
                  placeholder="https://api.siliconflow.cn/v1"
                />
                <small>兼容 OpenAI /embeddings 协议的地址；留空则使用本地向量。</small>
              </label>

              <div className="settings-field">
                <span><Database size={14} /> Embedding 模型名称</span>
                <div className="model-picker">
                  <input
                    className="input code-input"
                    value={embedModel}
                    onChange={(event) => setEmbedModel(event.target.value)}
                    placeholder="BAAI/bge-m3"
                  />
                  <button
                    type="button"
                    className="btn ghost"
                    disabled={loadingEmbedModels}
                    onClick={() => void loadEmbeddingModels()}
                  >
                    <RefreshCw
                      size={14}
                      className={loadingEmbedModels ? 'spin' : ''}
                    />
                    {loadingEmbedModels ? '获取中' : '获取模型'}
                  </button>
                </div>
                {embedModels.length > 0 && (
                  <div className="model-options" aria-label="可用 Embedding 模型列表">
                    {embedModels.map((item) => (
                      <button
                        type="button"
                        key={item}
                        className={item === embedModel ? 'selected' : ''}
                        onClick={() => setEmbedModel(item)}
                      >
                        {item}
                      </button>
                    ))}
                  </div>
                )}
                {embedModels.length > 0 && (
                  <small>
                    发现 {embedModels.length} 个模型，点击选择，也可以手动填写。
                  </small>
                )}
                {embedModelLoadError && (
                  <small className="field-error">{embedModelLoadError}</small>
                )}
                {!embedModels.length && !embedModelLoadError && (
                  <small>
                    例如 BAAI/bge-m3。填写完整并开启“个人 Embedding”后使用云端向量。
                  </small>
                )}
              </div>

              <label>
                <span><KeyRound size={14} /> Embedding API Key</span>
                <div className="secret-input">
                  <input
                    className="input code-input"
                    type={showEmbedKey ? 'text' : 'password'}
                    value={embedApiKey}
                    onChange={(event) => setEmbedApiKey(event.target.value)}
                    placeholder={
                      config?.hasEmbedApiKey
                        ? `已配置 ${config.embedApiKeyHint}，留空保持不变`
                        : '输入独立的 Embedding API Key'
                    }
                    autoComplete="off"
                  />
                  <button
                    type="button"
                    className="icon-btn"
                    onClick={() => setShowEmbedKey((value) => !value)}
                    aria-label={
                      showEmbedKey ? '隐藏 Embedding API Key' : '显示 Embedding API Key'
                    }
                  >
                    {showEmbedKey ? <EyeOff size={16} /> : <Eye size={16} />}
                  </button>
                </div>
                <small>
                  只用于个人知识库和 QX 客服的向量化，不会复用到聊天模型。保存后不会再次返回浏览器。
                </small>
              </label>

              <div className="settings-actions">
                <button className="btn primary" disabled={!config || savingMode !== null}>
                  {savingMode === 'embedding' ? (
                    <span className="spinner light" />
                  ) : (
                    <Save size={15} />
                  )}
                  保存 Embedding 配置
                </button>
                {config?.hasEmbedApiKey && (
                  <button
                    type="button"
                    className="btn danger-ghost"
                    disabled={savingMode !== null}
                    onClick={(event) => {
                      if (
                        window.confirm(
                          '确定移除当前账号保存的 Embedding API Key 吗？',
                        )
                      ) {
                        void saveEmbeddingConfig(event, true)
                      }
                    }}
                  >
                    移除 Embedding API Key
                  </button>
                )}
              </div>
            </form>
            )}
          </section>

          <section
            className={`settings-card ${
              openSection === 'reranker' ? '' : 'settings-card-collapsed'
            }`}
          >
            <div className="settings-card-heading">
              <div className="settings-icon">
                <ArrowUpDown size={20} />
              </div>
              <div>
                <span>Reranker 服务</span>
                <h2>重排配置</h2>
                <p>对个人知识库与 QX 客服的召回结果重新排序；可随时切回本地规则，API Key 与其他配置分开。</p>
                {config && (
                  <span
                    className={`model-mode-badge mode-${
                      config.rerankerMode === 'remote' ? 'user' : 'local-demo'
                    }`}
                  >
                    {config.rerankerMode === 'remote' ? (
                      <CheckCircle2 size={13} />
                    ) : (
                      <CircleAlert size={13} />
                    )}
                    {config.rerankerMode === 'remote'
                      ? `个人 Reranker · ${config.rerankModel}`
                      : config.useLocalReranker
                        ? '本地规则重排 · 已固定'
                        : '本地规则重排'}
                  </span>
                )}
              </div>
              <button
                type="button"
                className={`settings-collapse-btn ${
                  openSection === 'reranker' ? 'open' : ''
                }`}
                aria-expanded={openSection === 'reranker'}
                aria-controls="reranker-settings"
                onClick={() =>
                  setOpenSection((current) =>
                    current === 'reranker' ? null : 'reranker',
                  )
                }
              >
                {openSection === 'reranker' ? '收起' : '展开'}
                <ChevronDown size={15} />
              </button>
            </div>

            {openSection === 'reranker' && (
              <form
                id="reranker-settings"
                className="settings-form"
                onSubmit={(event) => void saveRerankerConfig(event)}
              >
                <div
                  className={`demo-mode-control ${
                    config && !config.useLocalReranker ? 'active' : ''
                  }`}
                >
                  <div className="demo-mode-copy">
                    <span><ArrowUpDown size={16} /></span>
                    <div>
                      <strong>个人 Reranker</strong>
                      <small>
                        开启后调用当前账号配置的重排模型；关闭后固定使用本地重排规则，即使已保存云端配置。
                      </small>
                    </div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={config ? !config.useLocalReranker : false}
                    aria-label="切换个人 Reranker"
                    className={`mode-switch ${
                      config && !config.useLocalReranker ? 'on' : ''
                    }`}
                    disabled={
                      !config || savingMode !== null || switchingReranker
                    }
                    onClick={() =>
                      void switchRerankerMode(
                        !(config?.useLocalReranker ?? false),
                      )
                    }
                  >
                    <i />
                  </button>
                </div>

                <label>
                  <span><Link2 size={14} /> Reranker Base URL</span>
                  <input
                    className="input code-input"
                    value={rerankBaseUrl}
                    onChange={(event) => {
                      setRerankBaseUrl(event.target.value)
                      setRerankModels([])
                      setRerankModelLoadError('')
                    }}
                    placeholder="https://api.siliconflow.cn/v1"
                  />
                  <small>兼容 /rerank 协议的地址；留空则使用本地重排规则。</small>
                </label>

                <div className="settings-field">
                  <span><ArrowUpDown size={14} /> Reranker 模型名称</span>
                  <div className="model-picker">
                    <input
                      className="input code-input"
                      value={rerankModel}
                      onChange={(event) => setRerankModel(event.target.value)}
                      placeholder="BAAI/bge-reranker-v2-m3"
                    />
                    <button
                      type="button"
                      className="btn ghost"
                      disabled={loadingRerankModels}
                      onClick={() => void loadRerankerModels()}
                    >
                      <RefreshCw
                        size={14}
                        className={loadingRerankModels ? 'spin' : ''}
                      />
                      {loadingRerankModels ? '获取中' : '获取模型'}
                    </button>
                  </div>
                  {rerankModels.length > 0 && (
                    <div className="model-options" aria-label="可用 Reranker 模型列表">
                      {rerankModels.map((item) => (
                        <button
                          type="button"
                          key={item}
                          className={item === rerankModel ? 'selected' : ''}
                          onClick={() => setRerankModel(item)}
                        >
                          {item}
                        </button>
                      ))}
                    </div>
                  )}
                  {rerankModels.length > 0 && (
                    <small>
                      发现 {rerankModels.length} 个模型，点击选择，也可以手动填写。
                    </small>
                  )}
                  {rerankModelLoadError && (
                    <small className="field-error">{rerankModelLoadError}</small>
                  )}
                  {!rerankModels.length && !rerankModelLoadError && (
                    <small>
                      例如 BAAI/bge-reranker-v2-m3。填写完整并开启“个人 Reranker”后使用云端重排。
                    </small>
                  )}
                </div>

                <label>
                  <span><KeyRound size={14} /> Reranker API Key</span>
                  <div className="secret-input">
                    <input
                      className="input code-input"
                      type={showRerankKey ? 'text' : 'password'}
                      value={rerankApiKey}
                      onChange={(event) => setRerankApiKey(event.target.value)}
                      placeholder={
                        config?.hasRerankApiKey
                          ? `已配置 ${config.rerankApiKeyHint}，留空保持不变`
                          : '输入独立的 Reranker API Key'
                      }
                      autoComplete="off"
                    />
                    <button
                      type="button"
                      className="icon-btn"
                      onClick={() => setShowRerankKey((value) => !value)}
                      aria-label={
                        showRerankKey
                          ? '隐藏 Reranker API Key'
                          : '显示 Reranker API Key'
                      }
                    >
                      {showRerankKey ? <EyeOff size={16} /> : <Eye size={16} />}
                    </button>
                  </div>
                  <small>
                    只用于个人知识库与 QX 客服的召回重排，不会复用到聊天或 Embedding。保存后不会再次返回浏览器。
                  </small>
                </label>

                <div className="settings-actions">
                  <button
                    className="btn primary"
                    disabled={!config || savingMode !== null}
                  >
                    {savingMode === 'reranker' ? (
                      <span className="spinner light" />
                    ) : (
                      <Save size={15} />
                    )}
                    保存 Reranker 配置
                  </button>
                  {config?.hasRerankApiKey && (
                    <button
                      type="button"
                      className="btn danger-ghost"
                      disabled={savingMode !== null}
                      onClick={(event) => {
                        if (
                          window.confirm(
                            '确定移除当前账号保存的 Reranker API Key 吗？',
                          )
                        ) {
                          void saveRerankerConfig(event, true)
                        }
                      }}
                    >
                      移除 Reranker API Key
                    </button>
                  )}
                </div>
              </form>
            )}
          </section>
        </div>

        <aside className="settings-side">
          <section className="settings-card">
            <div className="settings-mini-heading">
              <ShieldCheck size={17} />
              当前账号
            </div>
            <div className="account-identity">
              <span>{user?.name.slice(0, 1).toUpperCase()}</span>
              <div>
                <strong>{user?.name}</strong>
                <small>{user?.email}</small>
              </div>
            </div>
            <div className="account-id">
              <span>账号隔离 ID</span>
              <code>{user?.id}</code>
            </div>
            <button className="btn ghost full" onClick={() => void logout()}>
              <LogOut size={15} />
              退出登录
            </button>
          </section>

        </aside>
      </div>
    </div>
  )
}
