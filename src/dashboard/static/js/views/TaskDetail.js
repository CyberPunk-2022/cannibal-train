/**
 * 任务详情页：进度条 + 曲线图 + 日志 + 预测可视化。
 */
const TaskDetail = {
  components: { MetricsChart, LogViewer },
  template: `
    <div v-loading="loading">
      <div class="detail-header">
        <el-button text @click="$router.push('/')">
          <el-icon><ArrowLeft /></el-icon>
        </el-button>
        <h2 style="font-size:20px;font-weight:600;">{{ task.name || '加载中...' }}</h2>
        <el-tag :type="statusType(task.status)" v-if="task.status">{{ statusText(task.status) }}</el-tag>
        <div style="flex:1"></div>
        <el-button v-if="task.status==='pending' || task.status==='queued'" type="primary" @click="openEdit">编辑参数</el-button>
        <el-button v-if="task.status==='pending'" type="success" @click="startTask">启动训练</el-button>
        <el-button v-if="task.status==='queued'" type="info" @click="cancelQueue">取消排队</el-button>
        <el-button v-if="task.status==='running'" type="warning" @click="stopTask">停止训练</el-button>
        <el-button
          v-if="(task.status==='completed' || task.status==='stopped')"
          type="primary"
          plain
          @click="resumeTask"
        >
          继续训练
        </el-button>
      </div>

      <!-- 进度 -->
      <el-card shadow="never" style="margin-bottom:20px;">
        <el-progress
          :percentage="progressPct"
          :status="task.status === 'completed' ? 'success' : (task.status === 'failed' ? 'exception' : '')"
          :stroke-width="12"
          style="margin-bottom:8px;"
        />
        <el-row :gutter="24">
          <el-col :span="4"><el-statistic title="当前 Epoch" :value="task.current_epoch || 0" /></el-col>
          <el-col :span="4"><el-statistic title="总 Epochs" :value="task.total_epochs || 0" /></el-col>
          <el-col :span="4">
            <el-statistic title="最新 Train Loss" :value="latestTrainLoss" :precision="4" />
          </el-col>
          <el-col :span="4">
            <el-statistic title="最新 Val Loss" :value="latestValLoss" :precision="4" />
          </el-col>
          <el-col :span="4">
            <el-statistic title="Best Val Loss" :value="latestBestValLoss" :precision="4" />
          </el-col>
          <el-col :span="4">
            <el-statistic title="未改善轮数" :value="noImproveCount" :suffix="earlyStopSuffix" />
          </el-col>
        </el-row>
      </el-card>

      <!-- 曲线 -->
      <div class="charts-row">
        <div class="chart-box">
          <metrics-chart
            title="Loss 曲线"
            :x-data="epochs"
            :series="lossSeries"
            y-axis-name="Loss"
          />
        </div>
        <div class="chart-box">
          <metrics-chart
            title="学习率"
            :x-data="epochs"
            :series="lrSeries"
            y-axis-name="LR"
          />
        </div>
      </div>

      <!-- 参数编辑弹窗 -->
      <el-dialog v-model="editVisible" title="编辑训练参数" width="480px">
        <el-form label-width="120px" size="small">
          <el-form-item label="Epochs">
            <el-input-number v-model="editForm.epochs" :min="1" :max="1000" style="width:100%" />
          </el-form-item>
          <el-form-item label="Batch Size">
            <el-input-number v-model="editForm.batch_size" :min="1" :max="128" style="width:100%" />
          </el-form-item>
          <el-form-item label="学习率 (lr)">
            <el-input v-model="editForm.lr" />
          </el-form-item>
          <el-form-item label="权重衰减">
            <el-input v-model="editForm.weight_decay" />
          </el-form-item>
          <el-form-item label="启用 AMP">
            <el-switch v-model="editForm.amp" />
          </el-form-item>
          <el-form-item label="启用数据增强">
            <el-switch v-model="editForm.augment" />
          </el-form-item>
          <el-form-item label="启用早停">
            <el-switch v-model="editForm.early_stop_enabled" />
          </el-form-item>
          <el-form-item label="早停耐心轮数">
            <el-input-number
              v-model="editForm.early_stop_patience"
              :min="1"
              :max="100"
              :disabled="!editForm.early_stop_enabled"
              style="width:100%"
            />
          </el-form-item>
        </el-form>
        <template #footer>
          <span class="dialog-footer">
            <el-button @click="editVisible = false">取 消</el-button>
            <el-button type="primary" @click="saveEdit">保 存</el-button>
          </span>
        </template>
      </el-dialog>

      <!-- 标签页 -->
      <el-card shadow="never">
        <el-tabs v-model="activeTab">
          <el-tab-pane label="训练日志" name="log">
            <log-viewer :lines="logLines" />
          </el-tab-pane>
          <el-tab-pane label="训练参数" name="params">
            <el-descriptions :column="2" border>
              <el-descriptions-item label="模型配置">{{ task.model_config_path }}</el-descriptions-item>
              <el-descriptions-item label="Epochs">{{ cfg.train?.epochs }}</el-descriptions-item>
              <el-descriptions-item label="Batch Size">{{ cfg.train?.batch_size }}</el-descriptions-item>
              <el-descriptions-item label="学习率">{{ cfg.optimizer?.lr }}</el-descriptions-item>
              <el-descriptions-item label="输入尺寸">{{ JSON.stringify(cfg.model?.image_size) }}</el-descriptions-item>
              <el-descriptions-item label="AMP">{{ cfg.train?.amp ? '是' : '否' }}</el-descriptions-item>
              <el-descriptions-item label="优化器">{{ cfg.optimizer?.name }}</el-descriptions-item>
              <el-descriptions-item label="权重衰减">{{ cfg.optimizer?.weight_decay }}</el-descriptions-item>
              <el-descriptions-item label="早停">{{ cfg.train?.early_stop_patience ? '开启 (patience=' + cfg.train.early_stop_patience + ')' : '关闭' }}</el-descriptions-item>
              <el-descriptions-item label="数据增强">{{ cfg.train?.augment !== false ? '开启' : '关闭' }}</el-descriptions-item>
              <el-descriptions-item label="Num Workers">{{ cfg.train?.num_workers ?? '-' }}</el-descriptions-item>
              <el-descriptions-item label="Pin Memory">{{ cfg.train?.pin_memory ? '是' : '否' }}</el-descriptions-item>
            </el-descriptions>
          </el-tab-pane>
          <el-tab-pane label="测试集评估" name="eval">
            <div v-if="!(task.status==='completed' || task.status==='stopped')" style="text-align:center;padding:40px;color:#909399;">
              仅对已完成或已停止的任务提供评估
            </div>
            <div v-else>
              <div style="margin-bottom:16px;display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
                <el-select v-model="evalSplit" size="small" style="width:100px;">
                  <el-option label="test" value="test" />
                  <el-option label="val" value="val" />
                </el-select>
                <el-button type="primary" size="small" @click="runEval(false)" :loading="evalLoading">
                  在 {{ evalSplit }} 集上评估
                </el-button>
                <el-button size="small" @click="runEval(true)" :loading="evalLoading">
                  重新评估
                </el-button>
                <span v-if="evalMetrics" style="color:#909399;font-size:12px;">
                  {{ evalCached ? '（缓存）' : '' }}
                  {{ evalEvaluatedAt ? '评估于 ' + formatEvalTime(evalEvaluatedAt) : '' }}
                </span>
              </div>
              <div v-if="evalLoading" class="eval-progress">
                <div class="log-viewer" ref="evalLogEl" style="max-height:280px;overflow:auto;background:#1e1e1e;padding:12px;border-radius:6px;font-family:monospace;font-size:12px;">
                  <div v-for="(line, i) in evalLogLines" :key="i" style="white-space:pre-wrap;">{{ line }}</div>
                  <div v-if="!evalLogLines.length" style="color:#888;">评估进行中，请稍候...</div>
                </div>
              </div>
              <div v-else-if="evalMetrics" class="eval-results">
                <div class="eval-summary" style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px;">
                  <el-tag type="success">mAP: {{ (evalMetrics.mAP * 100).toFixed(2) }}%</el-tag>
                  <el-tag type="success">AP50: {{ (evalMetrics.AP50 * 100).toFixed(2) }}%</el-tag>
                  <el-tag type="success">AP75: {{ (evalMetrics.AP75 * 100).toFixed(2) }}%</el-tag>
                  <el-tag>Precision: {{ (evalMetrics.precision * 100).toFixed(2) }}%</el-tag>
                  <el-tag>Recall: {{ (evalMetrics.recall * 100).toFixed(2) }}%</el-tag>
                </div>
                <el-table v-if="evalMetrics.per_class?.length" :data="evalMetrics.per_class" size="small" border>
                  <el-table-column prop="class" label="类别" width="120" />
                  <el-table-column v-for="col in perClassCols" :key="col" :label="col" width="100">
                    <template #default="{ row }">
                      {{ (row[col] * 100).toFixed(2) }}%
                    </template>
                  </el-table-column>
                </el-table>
              </div>
              <div v-else style="text-align:center;padding:40px;color:#909399;">
                点击「在 test 集上评估」开始
              </div>
            </div>
          </el-tab-pane>
          <el-tab-pane label="预测可视化" name="pred">
            <div v-if="!predImages.length" style="text-align:center;padding:40px;">
              <el-button type="primary" @click="loadPredictions" :loading="predLoading"
                         :disabled="!task.status || task.status==='pending'">
                加载预测结果
              </el-button>
              <p style="color:#909399;margin-top:8px;font-size:13px;">需要已保存的 checkpoint</p>
            </div>
            <div v-else>
              <div style="margin-bottom:12px;" v-if="predMetrics">
                <el-tag type="success" style="margin-right:8px;">mAP: {{ predMetrics.mAP?.toFixed(4) }}</el-tag>
                <el-tag type="success" style="margin-right:8px;">AP50: {{ predMetrics.AP50?.toFixed(4) }}</el-tag>
                <el-tag>Precision: {{ predMetrics.precision?.toFixed(4) }}</el-tag>
              </div>
              <div class="pred-grid">
                <el-image v-for="(img, i) in predImages" :key="i"
                          :src="'data:image/jpeg;base64,' + img.image"
                          fit="contain"
                          :preview-src-list="predImages.map(x => 'data:image/jpeg;base64,' + x.image)"
                          :initial-index="i"
                />
              </div>
            </div>
          </el-tab-pane>
        </el-tabs>
      </el-card>
    </div>
  `,
  data() {
    return {
      task: {},
      metrics: [],
      logLines: [],
      activeTab: 'log',
      loading: true,
      ws: null,
      timer: null,
      predImages: [],
      predMetrics: null,
      predLoading: false,
      editVisible: false,
      editForm: {
        epochs: null,
        batch_size: null,
        lr: '',
        weight_decay: '',
        amp: true,
        augment: true,
        early_stop_enabled: false,
        early_stop_patience: 0,
      },
      evalSplit: 'test',
      evalLoading: false,
      evalMetrics: null,
      evalCached: false,
      evalEvaluatedAt: null,
      evalLogLines: [],
      evalPollTimer: null,
    }
  },
  computed: {
    cfg() { return this.task.config || {} },
    progressPct() {
      if (!this.task.total_epochs) return 0
      return Math.round((this.task.current_epoch || 0) / this.task.total_epochs * 100)
    },
    epochs() { return this.metrics.map(m => m.epoch) },
    lossSeries() {
      return [
        { name: 'Train Loss', data: this.metrics.map(m => m.train_loss) },
        { name: 'Val Loss', data: this.metrics.map(m => m.val_loss) },
      ]
    },
    lrSeries() {
      return [{ name: '学习率', data: this.metrics.map(m => m.lr) }]
    },
    latestTrainLoss() {
      return this.metrics.length ? this.metrics[this.metrics.length - 1].train_loss : '-'
    },
    latestValLoss() {
      return this.metrics.length ? this.metrics[this.metrics.length - 1].val_loss : '-'
    },
    latestBestValLoss() {
      return this.metrics.length ? this.metrics[this.metrics.length - 1].best_val_loss : '-'
    },
    noImproveCount() {
      return this.metrics.length ? (this.metrics[this.metrics.length - 1].no_improve_count || 0) : 0
    },
    earlyStopSuffix() {
      const patience = this.cfg.train?.early_stop_patience
      return patience ? ' / ' + patience : ''
    },
    perClassCols() {
      const pc = this.evalMetrics?.per_class
      if (!pc?.length) return []
      return Object.keys(pc[0]).filter(k => k !== 'class')
    },
  },
  async created() {
    const id = this.$route.params.id
    await this.loadTask(id)
    await this.loadMetrics(id)
    await this.loadLog(id)
    this.loading = false
    this.connectWs(id)
    this.timer = setInterval(() => {
      this.loadTask(id)
      this.loadMetrics(id)
      this.loadLog(id)
    }, 3000)
  },
  watch: {
    evalSplit: 'syncEvalFromTask',
    'task.eval_metrics': 'syncEvalFromTask',
  },
  beforeUnmount() {
    if (this.ws) this.ws.close()
    if (this.timer) clearInterval(this.timer)
    if (typeof this.stopEvalPoll === 'function') this.stopEvalPoll()
  },
  methods: {
    async loadTask(id) {
      try {
        const resp = await fetch('/api/tasks/' + id)
        if (resp.ok) this.task = await resp.json()
      } catch (e) {}
    },
    async loadMetrics(id) {
      try {
        const resp = await fetch('/api/metrics/' + id)
        if (resp.ok) this.metrics = await resp.json()
      } catch (e) {}
    },
    async loadLog(id) {
      try {
        const resp = await fetch('/api/metrics/' + id + '/log?tail=300')
        if (resp.ok) {
          const data = await resp.json()
          this.logLines = data.lines
        }
      } catch (e) {}
    },
    connectWs(id) {
      const proto = location.protocol === 'https:' ? 'wss' : 'ws'
      this.ws = new WebSocket(proto + '://' + location.host + '/ws/' + id)
      this.ws.onmessage = (e) => {
        try {
          const msg = JSON.parse(e.data)
          if (msg.type === 'metrics') {
            const existing = this.metrics.find(m => m.epoch === msg.data.epoch)
            if (!existing) this.metrics.push(msg.data)
            this.task.current_epoch = msg.data.epoch
          }
        } catch (err) {}
      }
    },
    openEdit() {
      const t = this.cfg
      this.editForm.epochs = t.train?.epochs ?? this.task.total_epochs ?? 50
      this.editForm.batch_size = t.train?.batch_size ?? 16
      this.editForm.lr = String(t.optimizer?.lr ?? '1e-4')
      this.editForm.weight_decay = String(t.optimizer?.weight_decay ?? '1e-4')
      this.editForm.amp = t.train?.amp !== false
      this.editForm.augment = t.train?.augment !== false
      const patience = t.train?.early_stop_patience ?? 0
      this.editForm.early_stop_enabled = !!patience
      this.editForm.early_stop_patience = patience || 10
      this.editVisible = true
    },
    async saveEdit() {
      try {
        const body = {
          train: {
            epochs: this.editForm.epochs,
            batch_size: this.editForm.batch_size,
            amp: this.editForm.amp,
            augment: this.editForm.augment,
            early_stop_patience: this.editForm.early_stop_enabled
              ? (this.editForm.early_stop_patience || 10)
              : 0,
          },
          optimizer: {
            lr: parseFloat(this.editForm.lr) || 1e-4,
            weight_decay: parseFloat(this.editForm.weight_decay) || 1e-4,
          },
        }
        const resp = await fetch('/api/tasks/' + this.task.id, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        })
        if (!resp.ok) {
          const err = await resp.json()
          ElementPlus.ElMessage.error(err.detail || '保存失败')
          return
        }
        this.task = await resp.json()
        this.editVisible = false
        ElementPlus.ElMessage.success('参数已更新')
      } catch (e) {
        ElementPlus.ElMessage.error('保存失败: ' + e.message)
      }
    },
    async startTask() {
      try {
        const resp = await fetch('/api/tasks/' + this.task.id + '/start', { method: 'POST' })
        if (!resp.ok) {
          const err = await resp.json()
          ElementPlus.ElMessage.error(err.detail || '启动失败')
          return
        }
        const result = await resp.json()
        await this.loadTask(this.task.id)
        if (result.status === 'queued') {
          ElementPlus.ElMessage.info('已加入队列，前序任务完成后自动开始')
        } else {
          ElementPlus.ElMessage.success('训练已启动')
        }
      } catch (e) {
        ElementPlus.ElMessage.error('启动失败: ' + e.message)
      }
    },
    async resumeTask() {
      try {
        const resp = await fetch('/api/tasks/' + this.task.id + '/resume', { method: 'POST' })
        if (!resp.ok) {
          const err = await resp.json()
          ElementPlus.ElMessage.error(err.detail || '续训失败')
          return
        }
        const newTask = await resp.json()
        ElementPlus.ElMessage.success('已基于当前任务创建续训任务')
        this.$router.push('/task/' + newTask.id)
      } catch (e) {
        ElementPlus.ElMessage.error('续训失败: ' + e.message)
      }
    },
    async cancelQueue() {
      try {
        await fetch('/api/tasks/' + this.task.id + '/stop', { method: 'POST' })
        await this.loadTask(this.task.id)
        ElementPlus.ElMessage.info('已取消排队')
      } catch (e) {
        ElementPlus.ElMessage.error('取消失败')
      }
    },
    async stopTask() {
      try {
        await fetch('/api/tasks/' + this.task.id + '/stop', { method: 'POST' })
        await this.loadTask(this.task.id)
        ElementPlus.ElMessage.warning('训练已停止')
      } catch (e) {}
    },
    async runEval(refresh) {
      this.stopEvalPoll()
      this.evalLoading = true
      this.evalMetrics = null
      this.evalCached = false
      this.evalEvaluatedAt = null
      this.evalLogLines = []
      try {
        const q = new URLSearchParams({ split: this.evalSplit, refresh: refresh ? 1 : 0 })
        const resp = await fetch('/api/tasks/' + this.task.id + '/eval/start?' + q, { method: 'POST' })
        if (!resp.ok) {
          const err = await resp.json()
          ElementPlus.ElMessage.error(err.detail || '评估失败')
          this.evalLoading = false
          return
        }
        const data = await resp.json()
        if (data.cached && data.metrics) {
          this.evalMetrics = data.metrics
          this.evalCached = true
          this.evalEvaluatedAt = data.evaluated_at || null
          this.evalLoading = false
          ElementPlus.ElMessage.success('已加载缓存结果')
          return
        }
        if (!data.started) {
          this.evalLoading = false
          return
        }
        this.pollEvalStatus()
      } catch (e) {
        ElementPlus.ElMessage.error('评估失败: ' + e.message)
        this.evalLoading = false
      }
    },
    stopEvalPoll() {
      if (this.evalPollTimer) {
        clearInterval(this.evalPollTimer)
        this.evalPollTimer = null
      }
    },
    async pollEvalStatus() {
      const poll = async () => {
        try {
          const resp = await fetch('/api/tasks/' + this.task.id + '/eval/status')
          if (!resp.ok) return
          const data = await resp.json()
          this.evalLogLines = data.log_lines || []
          this.$nextTick(() => {
            const el = this.$refs.evalLogEl
            if (el) el.scrollTop = el.scrollHeight
          })
          if (!data.running) {
            this.stopEvalPoll()
            this.evalLoading = false
            if (data.error) {
              ElementPlus.ElMessage.error('评估失败: ' + data.error)
            } else if (data.metrics) {
              this.evalMetrics = data.metrics
              this.evalCached = false
              this.evalEvaluatedAt = new Date().toISOString()
              this.loadTask(this.task.id)
              ElementPlus.ElMessage.success('评估完成')
            }
          }
        } catch (e) {}
      }
      await poll()
      this.evalPollTimer = setInterval(poll, 1500)
    },
    syncEvalFromTask() {
      const cached = this.task?.eval_metrics?.[this.evalSplit]
      if (cached?.metrics) {
        this.evalMetrics = cached.metrics
        this.evalCached = true
        this.evalEvaluatedAt = cached.evaluated_at || null
      } else if (!this.evalLoading) {
        this.evalMetrics = null
        this.evalCached = false
        this.evalEvaluatedAt = null
      }
    },
    formatEvalTime(iso) {
      if (!iso) return ''
      try {
        const d = new Date(iso)
        return d.toLocaleString('zh-CN')
      } catch (_) {
        return iso
      }
    },
    async loadPredictions() {
      this.predLoading = true
      try {
        const resp = await fetch('/api/inference/' + this.task.id + '?max_images=8')
        if (resp.ok) {
          const data = await resp.json()
          this.predImages = data.images || []
          this.predMetrics = data.metrics || null
        } else {
          const err = await resp.json()
          ElementPlus.ElMessage.error(err.detail || '加载失败')
        }
      } catch (e) {
        ElementPlus.ElMessage.error('请求失败')
      } finally {
        this.predLoading = false
      }
    },
    statusType(s) {
      return { pending: 'info', queued: 'warning', running: '', completed: 'success', failed: 'danger', stopped: 'warning' }[s] || 'info'
    },
    statusText(s) {
      return { pending: '等待中', queued: '排队中', running: '训练中', completed: '已完成', failed: '失败', stopped: '已停止' }[s] || s
    },
  }
}
