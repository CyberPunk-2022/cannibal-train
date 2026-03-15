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
        <el-button v-if="task.status==='pending'" type="success" @click="startTask">启动训练</el-button>
        <el-button v-if="task.status==='queued'" type="info" @click="cancelQueue">取消排队</el-button>
        <el-button v-if="task.status==='running'" type="warning" @click="stopTask">停止训练</el-button>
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
  beforeUnmount() {
    if (this.ws) this.ws.close()
    if (this.timer) clearInterval(this.timer)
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
