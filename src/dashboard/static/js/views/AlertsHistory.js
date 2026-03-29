/**
 * 告警历史：GPU 低利用率等记录，来自 /api/alerts。
 * 使用 Options API，与 TaskList 一致；空态展示规则摘要与引导。
 */
const AlertsHistory = {
  template: `
    <div class="alerts-page" v-loading="loading">
      <div class="alerts-toolbar">
        <h2 class="alerts-title">告警历史</h2>
        <div class="alerts-actions">
          <el-button size="small" @click="refreshAll" :loading="loading">刷新</el-button>
          <el-button size="small" type="danger" plain @click="confirmClear" :loading="clearing">清空记录</el-button>
        </div>
      </div>

      <el-alert type="info" show-icon :closable="false" class="alerts-tip">
        <template #title>
          含 GPU 持续过低（<code>1001 · TRN_GPU_IDLE</code>）、启动训练前残留进程（<code>1002 · TRN_RESIDUAL_TRAIN</code>）等，详见 README。本页每 30 秒自动刷新。
        </template>
      </el-alert>

      <el-card v-if="!loading && items.length" shadow="never" class="alerts-card">
        <el-table :data="items" stripe style="width:100%">
          <el-table-column label="时间" width="200">
            <template #default="{ row }">{{ formatTime(row.ts) }}</template>
          </el-table-column>
          <el-table-column label="告警码" min-width="200">
            <template #default="{ row }">
              <span :title="row.display_name || ''">{{ row.code_display || row.code }}</span>
            </template>
          </el-table-column>
          <el-table-column label="项目" width="120" show-overflow-tooltip>
            <template #default="{ row }">{{ row.project_display || row.project_name || row.project_id || '-' }}</template>
          </el-table-column>
          <el-table-column prop="task_name" label="任务名" min-width="120" show-overflow-tooltip />
          <el-table-column label="任务 ID" width="200">
            <template #default="{ row }">
              <el-link type="primary" @click="$router.push('/task/' + row.task_id)">{{ row.task_id }}</el-link>
            </template>
          </el-table-column>
          <el-table-column label="摘要" min-width="280">
            <template #default="{ row }">{{ summarize(row) }}</template>
          </el-table-column>
        </el-table>
      </el-card>

      <el-card v-else-if="!loading && loadError" shadow="never" class="alerts-card">
        <el-result icon="warning" title="告警列表加载失败" :sub-title="loadError">
          <template #extra>
            <el-button type="primary" @click="refreshAll">重试</el-button>
          </template>
        </el-result>
      </el-card>

      <el-card v-else-if="!loading" shadow="never" class="alerts-card alerts-card--empty">
        <div class="alerts-empty-inner">
          <div class="alerts-empty-icon" aria-hidden="true">✓</div>
          <h3 class="alerts-empty-heading">当前没有告警记录</h3>
          <p class="alerts-empty-desc">
            说明近期没有写入告警：例如未出现 <code>1001 · TRN_GPU_IDLE</code>（整卡 GPU 持续过低），也未在启动训练时命中 <code>1002 · TRN_RESIDUAL_TRAIN</code>（残留 <code>train.py</code> 已被清理或未发生）。
          </p>
          <div v-if="ruleLines.length" class="alerts-rule-box">
            <div class="alerts-rule-title">当前生效规则</div>
            <ul class="alerts-rule-list">
              <li v-for="(line, i) in ruleLines" :key="i">{{ line }}</li>
            </ul>
            <p class="alerts-rule-hint">默认见仓库 <code>configs/dashboard/alert_config.yaml</code>；本机可在 <code>output/dashboard/alert_config.yaml</code> 覆盖。</p>
          </div>
          <div class="alerts-empty-actions">
            <el-button type="primary" @click="$router.push('/')">前往任务列表</el-button>
            <el-button @click="refreshAll">刷新本页</el-button>
          </div>
        </div>
      </el-card>
    </div>
  `,
  data() {
    return {
      items: [],
      loading: true,
      clearing: false,
      loadError: null,
      config: null,
      timer: null,
    }
  },
  computed: {
    ruleLines() {
      const c = this.config && this.config.config
      if (!c || typeof c !== 'object') return []
      const en = c.enabled !== false
      const rg = c.residual_train_guard_enabled !== false
      const rk = c.residual_train_guard_kill !== false
      return [
        `监控开关：${en ? '已启用' : '已关闭'}`,
        `轮询间隔 ${c.poll_interval_sec ?? '-'} s`,
        `GPU 利用率 ≤ ${c.gpu_util_threshold_pct ?? '-'} % 视为偏低`,
        `持续偏低 ≥ ${c.gpu_low_duration_sec ?? '-'} s 触发告警`,
        `同任务同告警码冷却 ${c.cooldown_sec ?? '-'} s`,
        `残留 train 检测（启动新训练前）：${rg ? '开' : '关'}；发现后${rk ? '杀进程' : '不杀进程（仅写告警）'}`,
      ]
    },
  },
  mounted() {
    this.refreshAll()
    this.timer = setInterval(() => this.loadAlertsOnly(), 30000)
  },
  beforeUnmount() {
    if (this.timer) clearInterval(this.timer)
  },
  methods: {
    async refreshAll() {
      this.loading = true
      this.loadError = null
      try {
        await Promise.all([this.fetchConfig(), this.fetchAlerts()])
      } finally {
        this.loading = false
      }
    },
    async loadAlertsOnly() {
      if (this.loading) return
      try {
        await this.fetchAlerts()
      } catch (e) {
        console.error(e)
      }
    },
    async fetchConfig() {
      try {
        const r = await fetch('/api/alerts/config')
        if (!r.ok) return
        this.config = await r.json()
      } catch (e) {
        console.warn('告警配置加载失败', e)
      }
    },
    async fetchAlerts() {
      try {
        const r = await fetch('/api/alerts/?limit=500')
        const text = await r.text()
        let d
        try {
          d = JSON.parse(text)
        } catch {
          this.loadError = '服务器返回非 JSON，请确认看板已启动且路由 /api/alerts/ 可用。'
          this.items = []
          return
        }
        if (!r.ok) {
          const det = d && d.detail
          let msg = d && d.message
          if (Array.isArray(det)) {
            msg = det.map((x) => x.msg || JSON.stringify(x)).join('；')
          } else if (typeof det === 'string') {
            msg = det
          } else if (det != null) {
            msg = String(det)
          }
          this.loadError = msg || `HTTP ${r.status}`
          this.items = []
          return
        }
        this.loadError = null
        this.items = d.items || []
      } catch (e) {
        console.error(e)
        this.loadError = (e && e.message) || '网络错误，无法拉取告警列表'
        this.items = []
      }
    },
    summarize(row) {
      const slug = this._alertSlug(row)
      if (slug === 'TRN_RESIDUAL_TRAIN') {
        const det = row.detail || {}
        const pids = (det.pids && det.pids.join(', ')) || row.pid || '-'
        const killed = det.kill_attempted ? (det.killed_pids && det.killed_pids.length ? `已杀 PID: ${det.killed_pids.join(', ')}` : '已尝试杀进程') : '未执行杀进程'
        return `残留 train.py，PID [${pids}]；${killed}`
      }
      const det = row.detail || {}
      const u = det.gpu_util != null ? det.gpu_util : '?'
      const th = det.threshold_pct != null ? det.threshold_pct : '?'
      const dur = det.duration_sec != null ? det.duration_sec : '?'
      return `GPU 采样 ${u}%，阈值 ≤${th}%，持续约 ${dur}s（PID ${row.pid || '-'}）`
    },
    _alertSlug(row) {
      if (row.code_slug) return row.code_slug
      const c = row.code
      if (c === 1001 || c === '1001') return 'TRN_GPU_IDLE'
      if (c === 1002 || c === '1002') return 'TRN_RESIDUAL_TRAIN'
      if (typeof c === 'string' && c.indexOf('TRN_') === 0) return c
      return ''
    },
    async confirmClear() {
      try {
        await ElementPlus.ElMessageBox.confirm(
          '将清空看板中的告警历史（SQLite），确定？',
          '清空告警',
          { type: 'warning' },
        )
      } catch {
        return
      }
      this.clearing = true
      try {
        const resp = await fetch('/api/alerts/clear', { method: 'POST' })
        if (!resp.ok) throw new Error(await resp.text())
        msg.success('已清空')
        await this.refreshAll()
      } catch (e) {
        console.error(e)
        msg.error('清空失败')
      } finally {
        this.clearing = false
      }
    },
    formatTime: formatTime,
  },
}
