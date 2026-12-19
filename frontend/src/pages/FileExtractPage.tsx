import { FormEvent, useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  Braces,
  FileText,
  History,
  Library,
  Plus,
  UploadCloud,
  WandSparkles,
  X,
} from 'lucide-react'
import PromptLibraryModal from '@/components/PromptLibraryModal'
import { useApp } from '@/context/AppContext'
import { api } from '@/lib/api'
import type {
  FileExtractResult,
  ExtractField,
  PromptLibraryDetail,
} from '@/types'

export default function FileExtractPage() {
  const { toast } = useApp()
  const navigate = useNavigate()
  const [file, setFile] = useState<File | null>(null)
  const [docType, setDocType] = useState('')
  const [fields, setFields] = useState<ExtractField[]>([
    { name: '甲方名称', requirement: '' },
    { name: '乙方名称', requirement: '' },
  ])
  const [selectedPrompt, setSelectedPrompt] = useState<PromptLibraryDetail | null>(null)
  const [showLibrary, setShowLibrary] = useState(false)
  const [extracting, setExtracting] = useState(false)
  const [result, setResult] = useState<FileExtractResult | null>(null)

  useEffect(() => {
    const fromUrl = new URLSearchParams(window.location.search).get('traceId')
    if (fromUrl) {
      void loadTrace(fromUrl)
    }
  }, [])

  function updateField(index: number, key: keyof ExtractField, value: string) {
    setFields((current) =>
      current.map((field, fieldIndex) =>
        fieldIndex === index ? { ...field, [key]: value } : field,
      ),
    )
  }

  function addField() {
    setFields((current) => [...current, { name: '', requirement: '' }])
  }

  function removeField(index: number) {
    setFields((current) =>
      current.length === 1
        ? [{ name: '', requirement: '' }]
        : current.filter((_, fieldIndex) => fieldIndex !== index),
    )
  }

  function normalizedFields() {
    return fields.map((field) => ({
      name: field.name.trim(),
      ...(field.requirement?.trim()
        ? { requirement: field.requirement.trim() }
        : {}),
    }))
  }

  function validateAutoFields() {
    if (!docType.trim()) {
      toast.warning('文件类型不能为空')
      return false
    }
    const normalized = normalizedFields()
    if (!normalized.length) {
      toast.warning('至少需要一个字段')
      return false
    }
    if (normalized.some((field) => !field.name)) {
      toast.warning('每一行的字段名称都不能为空')
      return false
    }
    if (new Set(normalized.map((field) => field.name)).size !== normalized.length) {
      toast.warning('字段名称不能重复')
      return false
    }
    return true
  }

  async function extract(forceRegenerate = false) {
    if (!file) {
      toast.warning('请先上传文件')
      return
    }
    if (!selectedPrompt || forceRegenerate) {
      if (!validateAutoFields()) return
    }
    setExtracting(true)
    try {
      const form = new FormData()
      form.append('file', file)
      form.append('doc_type', docType.trim())
      form.append('fields', JSON.stringify(normalizedFields()))
      form.append('force_regenerate', String(forceRegenerate))
      if (selectedPrompt && !forceRegenerate) {
        form.append('prompt_id', String(selectedPrompt.id))
      }
      const data = await api.postForm<FileExtractResult>(
        '/api/file-extract',
        form,
      )
      setResult(data)
      toast.success('字段提取完成')
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setExtracting(false)
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault()
    void extract(false)
  }

  function loadTrace(id = '') {
    const clean = id.trim()
    if (!clean) {
      toast.warning('请输入 Trace ID')
      return
    }
    navigate(`/traces?traceId=${encodeURIComponent(clean)}`)
  }

  return (
    <div className="contract-page">
      <div className="contract-workspace">
          <section className="contract-input-column">
            <div className="contract-section-heading">
              <span>01 · 上传文件</span>
              <h2>选择需要结构化的文件</h2>
              <p>支持 PDF、DOCX 和图片；未配置 MinerU 时，PDF/DOCX 使用本地解析回退。</p>
            </div>
            <label className={`contract-upload ${file ? 'has-file' : ''}`}>
              <input
                type="file"
                accept=".pdf,.docx,.png,.jpg,.jpeg,.webp,.bmp"
                onChange={(event) => {
                  setFile(event.target.files?.[0] ?? null)
                  setResult(null)
                }}
              />
              {file ? (
                <>
                  <FileText size={29} />
                  <strong>{file.name}</strong>
                  <span>{(file.size / 1024 / 1024).toFixed(2)} MB</span>
                </>
              ) : (
                <>
                  <UploadCloud size={29} />
                  <strong>点击选择或拖入文件</strong>
                  <span>PDF / DOCX / 图片，最大 20MB</span>
                </>
              )}
            </label>

            <div className="contract-section-heading compact">
              <span>02 · 提取提示词</span>
              <h2>{selectedPrompt ? '使用已有提示词' : '自动生成提示词'}</h2>
            </div>

            {selectedPrompt ? (
              <div className="selected-prompt-card">
                <div>
                  <Library size={18} />
                  <span>
                    <strong>{selectedPrompt.name}</strong>
                    <small>
                      {selectedPrompt.related_fields.map((field) => field.name).join('、')}
                    </small>
                  </span>
                </div>
                <p>{selectedPrompt.prompt_content.slice(0, 180)}{selectedPrompt.prompt_content.length > 180 ? '…' : ''}</p>
                <div>
                  <button className="btn ghost small" onClick={() => setShowLibrary(true)}>
                    更换提示词
                  </button>
                  <button className="btn ghost small" onClick={() => setSelectedPrompt(null)}>
                    取消选择
                  </button>
                </div>
              </div>
            ) : (
              <div className="contract-auto-config">
                <label>
                  <span>文件类型</span>
                  <input
                    className="input"
                    value={docType}
                    onChange={(event) => setDocType(event.target.value)}
                    placeholder="例如：采购协议、报价单、发票、报告"
                  />
                </label>
                <div className="contract-fields-heading">
                  <span>字段清单</span>
                  <button className="link-btn" onClick={addField}>
                    <Plus size={13} /> 添加字段
                  </button>
                </div>
                <div className="contract-field-rows">
                  {fields.map((field, index) => (
                    <div key={index}>
                      <span>{index + 1}</span>
                      <input
                        className="input"
                        value={field.name}
                        onChange={(event) => updateField(index, 'name', event.target.value)}
                        placeholder="字段名称，必填"
                      />
                      <input
                        className="input"
                        value={field.requirement ?? ''}
                        onChange={(event) =>
                          updateField(index, 'requirement', event.target.value)
                        }
                        placeholder="字段要求，可选"
                      />
                      <button className="icon-btn" onClick={() => removeField(index)}>
                        <X size={14} />
                      </button>
                    </div>
                  ))}
                </div>
                <button className="btn ghost small" onClick={() => setShowLibrary(true)}>
                  <Library size={14} /> 从提示词库选择
                </button>
              </div>
            )}

            <div className="contract-submit-row">
              <button
                className="btn primary large"
                disabled={extracting || !file}
                onClick={() => void extract(false)}
              >
                {extracting ? (
                  <span className="spinner light" />
                ) : selectedPrompt ? (
                  <Braces size={16} />
                ) : (
                  <WandSparkles size={16} />
                )}
                {selectedPrompt ? '使用该提示词提取' : '自动生成并提取'}
              </button>
            </div>
          </section>

          <aside className="contract-result-column">
            <div className="contract-result-heading">
              <div>
                <span>03 · STRUCTURED RESULT</span>
                <h2>文件字段提取结果</h2>
              </div>
              {result && (
                <span className="tag purple">
                  {result.prompt_source === 'auto_generated'
                    ? '自动生成提示词'
                    : '使用已有提示词'}
                </span>
              )}
            </div>
            {!result ? (
              <div className="contract-result-empty">
                <Braces size={36} />
                <p>提取完成后，这里会显示结构化 JSON、实际提示词和 Trace ID。</p>
              </div>
            ) : (
              <div className="contract-result-content">
                <div className="contract-trace-bar">
                  <div>
                    <span>Trace ID</span>
                    <code>{result.trace_id}</code>
                  </div>
                  <button className="btn ghost small" onClick={() => void loadTrace(result.trace_id)}>
                    <History size={13} /> 查看完整日志
                  </button>
                </div>
                <section>
                  <h3>结构化 JSON</h3>
                  <pre>{JSON.stringify(result.extract_result, null, 2)}</pre>
                </section>
                <details>
                  <summary>本次实际使用的提示词（Prompt #{result.prompt_id}）</summary>
                  <pre>{result.used_prompt_content}</pre>
                </details>
              </div>
            )}
          </aside>
      </div>

      {showLibrary && (
        <PromptLibraryModal
          onClose={() => setShowLibrary(false)}
          onUse={(prompt) => {
            setSelectedPrompt(prompt)
            setShowLibrary(false)
          }}
        />
      )}
    </div>
  )
}
