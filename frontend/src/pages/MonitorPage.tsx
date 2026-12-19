import { useEffect, useMemo, useState } from 'react'
import {
  Activity,
  CircleDollarSign,
  RefreshCw,
  Timer,
  Zap,
} from 'lucide-react'
import { useApp } from '@/context/AppContext'
import { api, formatTime } from '@/lib/api'
import type { MonitorStats } from '@/types'

const featureNames: Record<string, string> = {
  chat: '对话助手',
  qx: 'QX客服',
}

export default function MonitorPage() {
  const { toast } = useApp()
  const [stats, setStats] = useState<MonitorStats | null>(null)
  const [filter, setFilter] = useState('')
  const [editingBudget, setEditingBudget] = useState(false)
  const [newBudget, setNewBudget] = useState(50)

  async function loadStats(showError = false) {
    try {
      const data = await api.get<MonitorStats>('/api/monitor/stats')
      setStats(data)
      if (!editingBudget) setNewBudget(data.overview.dailyBudget)
    } catch (error) {
      if (showError) toast.error((error as Error).message)
    }
  }

  useEffect(() => {
    void loadStats(true)
    const timer = window.setInterval(() => void loadStats(false), 10000)
    return () => window.clearInterval(timer)
  }, [editingBudget])

  const maxToken = useMemo(
    () =>
      Math.max(
        ...(stats?.last7Days ?? []).map((day) => day.inputT + day.outputT),
        1,
      ),
    [stats],
  )
  const maxFeatureCalls = useMemo(
    () =>
      Math.max(
        ...(stats?.byFeature ?? []).map((item) => item.calls),
        1,
      ),
    [stats],
  )
  const filteredCalls = useMemo(() => {
    const calls = stats?.recentCalls ?? []
    return filter ? calls.filter((call) => call.feature === filter) : calls
  }, [stats, filter])
  const featureOptions = useMemo(
    () =>
      Array.from(
        new Set((stats?.recentCalls ?? []).map((call) => call.feature)),
      ),
    [stats],
  )

  async function saveBudget() {
    if (!Number.isFinite(newBudget) || newBudget <= 0) {
      toast.warning('预算必须是正数')
      return
    }
    try {
      await api.put('/api/monitor/budget', { dailyBudget: newBudget })
      toast.success('日预算已更新')
      setEditingBudget(false)
      await loadStats()
    } catch (error) {
      toast.error((error as Error).message)
    }
  }

  const overview = stats?.overview
  const usedPct = overview?.budgetUsedPct ?? 0

  return (
    <div className="monitor-page">
      <div className="metric-grid">
        <MetricCard
          icon={Zap}
          label="今日调用"
          value={overview?.totalCallsToday ?? 0}
          sub="当前账号今日的对话请求"
          tone="blue"
        />
        <MetricCard
          icon={CircleDollarSign}
          label="今日费用"
          value={`¥${overview?.costCNYToday ?? 0}`}
          sub={`预算 ¥${overview?.dailyBudget ?? 50}`}
          tone="amber"
        />
        <MetricCard
          icon={Timer}
          label="平均响应"
          value={`${stats?.latency.avg ?? 0}ms`}
          sub={`P99 ${stats?.latency.p99 ?? 0}ms`}
          tone="green"
        />
      </div>

      <section className="budget-card">
        <div className="inline-between">
          <div>
            <h2>今日预算使用</h2>
            <p>按 DeepSeek 公开价格与汇率 7.2 估算。</p>
          </div>
          <div className="budget-number">
            <strong className={usedPct >= 80 ? 'warn' : ''}>{usedPct}%</strong>
            <button
              className="link-btn"
              onClick={() => setEditingBudget((value) => !value)}
            >
              修改预算
            </button>
          </div>
        </div>
        <div className="budget-track">
          <span
            className={usedPct >= 100 ? 'danger' : usedPct >= 80 ? 'warn' : ''}
            style={{ width: `${Math.min(100, usedPct)}%` }}
          />
        </div>
        {editingBudget && (
          <div className="budget-editor">
            <input
              className="input small"
              type="number"
              min={1}
              value={newBudget}
              onChange={(event) => setNewBudget(Number(event.target.value))}
            />
            <button className="btn primary small" onClick={saveBudget}>
              保存
            </button>
            <button
              className="btn ghost small"
              onClick={() => setEditingBudget(false)}
            >
              取消
            </button>
          </div>
        )}
      </section>

      <div className="monitor-chart-grid">
        <section className="chart-card wide">
          <div className="chart-heading">
            <div>
              <h2>近 7 日 Token 消耗</h2>
              <p>输入与输出 Token 对比</p>
            </div>
            <div className="chart-legend">
              <span className="input">输入</span>
              <span className="output">输出</span>
            </div>
          </div>
          <div className="token-chart">
            {(stats?.last7Days ?? []).map((day) => (
              <div className="token-column" key={day.date}>
                <div className="token-bars">
                  <i
                    className="input"
                    style={{
                      height: day.inputT
                        ? `${Math.max(
                            3,
                            Math.round((day.inputT / maxToken) * 88),
                          )}px`
                        : '0px',
                      display: day.inputT > 0 ? 'block' : 'none',
                    }}
                    title={`输入 ${day.inputT} Token`}
                  />
                  <i
                    className="output"
                    style={{
                      height: day.outputT
                        ? `${Math.max(
                            3,
                            Math.round((day.outputT / maxToken) * 88),
                          )}px`
                        : '0px',
                      display: day.outputT > 0 ? 'block' : 'none',
                    }}
                    title={`输出 ${day.outputT} Token`}
                  />
                </div>
                <span>{day.label}</span>
                <small>¥{day.costCNY}</small>
              </div>
            ))}
          </div>
        </section>

        <section className="chart-card">
          <div className="chart-heading">
            <div>
              <h2>今日调用分布</h2>
              <p>按业务模块统计</p>
            </div>
          </div>
          {stats?.byFeature.length ? (
            <div className="feature-bars">
              {stats.byFeature.map((item) => (
                <div key={item.feature}>
                  <label>{item.label}</label>
                  <div>
                    <span
                      style={{
                        width: `${Math.max(
                          4,
                          Math.round((item.calls / maxFeatureCalls) * 100),
                        )}%`,
                      }}
                    />
                  </div>
                  <b>{item.calls}</b>
                  <small>¥{item.costCNY}</small>
                </div>
              ))}
            </div>
          ) : (
            <div className="chart-empty">暂无今日数据，先体验任意一个模块。</div>
          )}
        </section>

        <section className="chart-card">
          <div className="chart-heading">
            <div>
              <h2>响应延迟</h2>
              <p>非缓存 API 调用</p>
            </div>
            <Activity size={18} />
          </div>
          <div className="latency-grid">
            {[
              ['P50', stats?.latency.p50 ?? 0],
              ['P90', stats?.latency.p90 ?? 0],
              ['P99', stats?.latency.p99 ?? 0],
              ['AVG', stats?.latency.avg ?? 0],
            ].map(([label, value]) => (
              <div key={label}>
                <span>{label}</span>
                <strong>{value}ms</strong>
              </div>
            ))}
          </div>
        </section>
      </div>

      <section className="call-table-card">
        <div className="table-toolbar">
          <div>
            <h2>最近调用记录</h2>
            <p>最多保留最近 500 条调用，页面展示最近 50 条。</p>
          </div>
          <div className="button-row">
            <select
              className="input small"
              value={filter}
              onChange={(event) => setFilter(event.target.value)}
            >
              <option value="">全部功能</option>
              {featureOptions.map((item) => (
                <option key={item} value={item}>
                  {featureNames[item] || item}
                </option>
              ))}
            </select>
            <button className="btn ghost small" onClick={() => loadStats(true)}>
              <RefreshCw size={13} /> 刷新
            </button>
          </div>
        </div>
        <div className="data-table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>时间</th>
                <th>功能</th>
                <th>输入 Token</th>
                <th>输出 Token</th>
                <th>费用</th>
                <th>延迟</th>
                <th>来源</th>
              </tr>
            </thead>
            <tbody>
              {filteredCalls.length ? (
                filteredCalls.map((call, index) => (
                  <tr key={`${call.time}_${index}`}>
                    <td className="mono">{formatTime(call.time)}</td>
                    <td>
                      <span className="tag purple">
                        {featureNames[call.feature] || call.feature}
                      </span>
                    </td>
                    <td>{call.inputT}</td>
                    <td>{call.outputT}</td>
                    <td>{call.fromCache ? '—' : `¥${call.costCNY}`}</td>
                    <td>{call.fromCache ? '—' : `${call.latencyMs}ms`}</td>
                    <td>
                      <span className={`tag ${call.fromCache ? 'amber' : 'gray'}`}>
                        {call.fromCache ? '缓存' : 'API'}
                      </span>
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={7} className="table-empty">
                    暂无调用记录
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}

function MetricCard({
  icon: Icon,
  label,
  value,
  sub,
  tone,
}: {
  icon: typeof Zap
  label: string
  value: string | number
  sub: string
  tone: string
}) {
  return (
    <article className={`metric-card ${tone}`}>
      <div className="metric-icon">
        <Icon size={19} />
      </div>
      <div>
        <span>{label}</span>
        <strong>{value}</strong>
        <small>{sub}</small>
      </div>
    </article>
  )
}
