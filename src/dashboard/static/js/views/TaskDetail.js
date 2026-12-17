/**
 * 任务详情页：进度条 + 曲线图 + 日志 + 预测可视化。
 */
const TaskDetail = {
  components: {},
  template: `
    <div v-loading="loading">
      <div class="detail-header">
        <el-button text @click="$router.push('/')">
          <el-icon><ArrowLeft /></el-icon>
        </el-button>
        <h2 style="font-size:20px;font-weight:600;">{{ task.name || '加载中...' }}</h2>
        <span v-if="task.project_id" style="font-size:12px;color:#909399;margin-left:8px;">项目 {{ projectDisplay }}</span>
        <el-tag :type="statusType(task.status)" v-if="task.status">{{ statusText(task.status) }}</el-tag>
        <div style="flex:1"></div>
        <el-button v-if="task.status==='pending' || task.status==='queued'" type="primary" @click="openEdit">编辑参数</el-button>
        <el-button v-if="task.status==='pending'" type="success" @click="startTask">启动训练</el-button>
        <el-button v-if="task.status==='queued'" type="info" @click="cancelQueue">取消排队</el-button>
        <el-button v-if="task.status==='running'" type="warning" @click="stopTask">停止训练</el-button>
        <el-button
          v-if="(task.status==='completed' || task.status==='stopped' || task.status==='failed')"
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
          <el-form-item label="Num Workers">
            <el-tooltip content="DataLoader 子进程数；0=主进程加载。卡死时可试 0。" placement="top">
              <el-input-number v-model="editForm.num_workers" :min="0" :max="32" style="width:100%" />
            </el-tooltip>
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
          <el-form-item v-if="editForm.augment" label="增强策略">
            <el-checkbox-group v-model="editForm.augmentStrategies" style="font-size:13px;">
              <div style="display:flex;flex-wrap:wrap;gap:8px 16px;">
                <el-checkbox label="horizontal_flip">水平翻转</el-checkbox>
                <el-checkbox label="vertical_flip">垂直翻转</el-checkbox>
                <el-checkbox label="color_jitter">色彩抖动</el-checkbox>
                <el-checkbox label="blur">高斯模糊</el-checkbox>
                <el-checkbox label="random_crop">随机裁剪</el-checkbox>
                <el-checkbox label="cutout">Cutout</el-checkbox>
                <el-checkbox label="mixup">Mixup</el-checkbox>
                <el-checkbox label="mosaic">Mosaic</el-checkbox>
              </div>
            </el-checkbox-group>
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
          <el-form-item label="诊断模式（卡死定位）">
            <el-tooltip content="开启后在 train.log 打 trace，卡死时看最后一行可定位卡点" placement="top">
              <el-switch v-model="editForm.debug_train" />
            </el-tooltip>
          </el-form-item>
          <el-form-item label="CUDA 同步">
            <el-tooltip content="CUDA_LAUNCH_BLOCKING：开=同步便于排错，关=异步更高 GPU 利用率" placement="top">
              <el-switch v-model="editForm.cuda_launch_blocking" />
            </el-tooltip>
          </el-form-item>
        </el-form>
        <template #footer>
          <span class="dialog-footer">
            <el-button @click="editVisible = false">取 消</el-button>
            <el-button type="primary" @click="saveEdit">保 存</el-button>
          </span>
        </template>
      </el-dialog>

      <!-- 续训参数弹窗 -->
      <el-dialog v-model="resumeVisible" title="继续训练" width="520px">
        <el-form label-width="132px" size="small">
          <el-form-item label="额外训练轮数">
            <el-input-number v-model="resumeForm.extra_epochs" :min="1" :max="200" style="width:100%" />
            <div style="font-size:12px;color:var(--el-text-color-secondary);line-height:1.45;margin-top:6px;">
              新任务总目标 = <strong>checkpoint 已完成轮数</strong> + 此处（例如早停于第 20 轮后再训 10 轮 → 总 30，不会变成原计划的 50+10）。
            </div>
          </el-form-item>
          <el-form-item label="Batch Size">
            <el-input-number v-model="resumeForm.batch_size" :min="1" :max="128" style="width:100%" />
          </el-form-item>
          <el-form-item label="Num Workers">
            <el-tooltip content="DataLoader 子进程数；0=主进程加载。卡死时可试 0。" placement="top">
              <el-input-number v-model="resumeForm.num_workers" :min="0" :max="32" style="width:100%" />
            </el-tooltip>
          </el-form-item>
          <el-form-item label="输入高度 (H)">
            <el-input-number v-model="resumeForm.image_height" :min="32" :max="4096" :step="32" style="width:100%" />
          </el-form-item>
          <el-form-item label="输入宽度 (W)">
            <el-input-number v-model="resumeForm.image_width" :min="32" :max="4096" :step="32" style="width:100%" />
          </el-form-item>
          <el-form-item label="学习率 (lr)">
            <el-input v-model="resumeForm.lr" />
          </el-form-item>
          <el-form-item label="权重衰减">
            <el-input v-model="resumeForm.weight_decay" />
          </el-form-item>
          <el-form-item label="启用 AMP">
            <el-switch v-model="resumeForm.amp" />
          </el-form-item>
          <el-form-item label="CUDA 同步">
            <div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px 12px;width:100%;">
              <el-switch v-model="resumeForm.cuda_launch_blocking" />
              <span style="font-size:12px;color:var(--el-text-color-secondary);line-height:1.5;flex:1;min-width:200px;">
                开：CUDA_LAUNCH_BLOCKING=1（同步，便于排错/复现卡死）；关：异步，GPU 利用率通常更高。默认开。
              </span>
            </div>
          </el-form-item>
          <el-form-item label="启用数据增强">
            <el-switch v-model="resumeForm.augment" />
          </el-form-item>
          <el-form-item v-if="resumeForm.augment" label="增强策略">
            <el-checkbox-group v-model="resumeForm.augmentStrategies" style="font-size:13px;">
              <div style="display:flex;flex-wrap:wrap;gap:8px 16px;">
                <el-checkbox label="horizontal_flip">水平翻转</el-checkbox>
                <el-checkbox label="vertical_flip">垂直翻转</el-checkbox>
                <el-checkbox label="color_jitter">色彩抖动</el-checkbox>
                <el-checkbox label="blur">高斯模糊</el-checkbox>
                <el-checkbox label="random_crop">随机裁剪</el-checkbox>
                <el-checkbox label="cutout">Cutout</el-checkbox>
                <el-checkbox label="mixup">Mixup</el-checkbox>
                <el-checkbox label="mosaic">Mosaic</el-checkbox>
              </div>
            </el-checkbox-group>
          </el-form-item>
          <el-form-item label="启用早停">
            <el-switch v-model="resumeForm.early_stop_enabled" />
          </el-form-item>
          <el-form-item label="早停耐心轮数">
            <el-input-number
              v-model="resumeForm.early_stop_patience"
              :min="1"
              :max="100"
              :disabled="!resumeForm.early_stop_enabled"
              style="width:100%"
            />
          </el-form-item>
          <el-form-item label="诊断模式（卡死定位）">
            <el-tooltip content="开启后在 train.log 打 trace，卡死时看最后一行可定位卡点" placement="top">
              <el-switch v-model="resumeForm.debug_train" />
            </el-tooltip>
          </el-form-item>
          <el-form-item label="P/R 置信度阈值">
            <el-input-number v-model="resumeForm.score_threshold" :min="resumeForm.ap_score_threshold || 0" :max="1"
                             :step="0.01" :precision="3" style="width:100%" />
          </el-form-item>
          <el-form-item label="AP 置信度下限">
            <el-input-number v-model="resumeForm.ap_score_threshold" :min="0" :max="resumeForm.score_threshold"
                             :step="0.001" :precision="3" style="width:100%" />
          </el-form-item>
        </el-form>
        <template #footer>
          <el-button @click="resumeVisible = false">取 消</el-button>
          <el-button type="primary" @click="confirmResume">确认续训</el-button>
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
              <el-descriptions-item label="数据增强">{{ formatAugment(cfg.train?.augment) }}</el-descriptions-item>
              <el-descriptions-item label="Num Workers">{{ cfg.train?.num_workers ?? '-' }}</el-descriptions-item>
              <el-descriptions-item label="Pin Memory">{{ cfg.train?.pin_memory ? '是' : '否' }}</el-descriptions-item>
              <el-descriptions-item label="CUDA 同步">{{ (cfg.train?.cuda_launch_blocking !== false) ? '是 (CUDA_LAUNCH_BLOCKING=1)' : '否 (异步)' }}</el-descriptions-item>
              <el-descriptions-item label="P/R 置信度阈值">{{ cfg.eval?.operating_score_threshold ?? cfg.eval?.score_threshold ?? 0.25 }}</el-descriptions-item>
            </el-descriptions>
          </el-tab-pane>
          <el-tab-pane label="测试集评估" name="eval">
            <div v-if="!(task.status==='completed' || task.status==='stopped')" style="text-align:center;padding:40px;color:#909399;">
              仅对已完成或已停止的任务提供评估
            </div>
            <div v-else>
              <div style="margin-bottom:16px;display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
                <el-select v-model="evalSplit" :disabled="evalLoading" size="small" style="width:100px;">
                  <el-option label="test" value="test" />
                  <el-option label="val" value="val" />
                </el-select>
                <el-button type="primary" size="small" @click="runEval(false)" :loading="evalLoading">
                  在 {{ evalSplit }} 集上评估
                </el-button>
                <el-button size="small" @click="runEval(true)" :loading="evalLoading">
                  重新评估
                </el-button>
                <span v-if="evalMetrics && !evalLoading" style="color:#909399;font-size:12px;">
                  {{ evalHistorical ? '（历史记录，未校验权重和划分）' : (evalCached ? '（缓存）' : '') }}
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
                  <el-tag type="success">mAP@50:95: {{ (evalMetrics.mAP * 100).toFixed(2) }}%</el-tag>
                  <el-tag type="success">AP50: {{ (evalMetrics.AP50 * 100).toFixed(2) }}%</el-tag>
                  <el-tag type="success">AP75: {{ (evalMetrics.AP75 * 100).toFixed(2) }}%</el-tag>
                  <el-tag>Precision (conf={{ evalMetrics.operating_score_threshold ?? 0.25 }}, IoU={{ evalMetrics.operating_iou_threshold ?? 0.5 }}): {{ (evalMetrics.precision * 100).toFixed(2) }}%</el-tag>
                  <el-tag>Recall (conf={{ evalMetrics.operating_score_threshold ?? 0.25 }}, IoU={{ evalMetrics.operating_iou_threshold ?? 0.5 }}): {{ (evalMetrics.recall * 100).toFixed(2) }}%</el-tag>
                  <span v-if="evalMetrics.ap_score_threshold != null" style="font-size:12px;color:#909399;align-self:center;">AP 置信度下限 {{ evalMetrics.ap_score_threshold }}</span>
                </div>
                <el-table v-if="evalMetrics.per_class?.length" :data="evalMetrics.per_class" size="small" border>
                  <el-table-column prop="class" label="类别" width="120" />
                  <el-table-column prop="num_gt" label="真实框数量" width="110">
                    <template #default="{ row }">{{ row.num_gt ?? 0 }}</template>
                  </el-table-column>
                  <el-table-column prop="tp" label="检出" width="80" />
                  <el-table-column prop="fp" label="误检" width="80" />
                  <el-table-column prop="fn" label="漏检" width="80" />
                  <el-table-column v-for="col in perClassCols" :key="col" :label="col" width="100">
                    <template #default="{ row }">
                      {{ row[col] == null ? '--' : (Number(row[col]) * 100).toFixed(2) + '%' }}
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
        num_workers: 8,
        lr: '',
        weight_decay: '',
        amp: true,
        augment: true,
        augmentStrategies: ['horizontal_flip', 'vertical_flip', 'color_jitter', 'blur'],
        early_stop_enabled: false,
        early_stop_patience: 0,
        debug_train: false,
        cuda_launch_blocking: false,
      },
      resumeVisible: false,
      resumeForm: {
        extra_epochs: 10,
        batch_size: 16,
        num_workers: 8,
        image_height: 640,
        image_width: 640,
        lr: '1e-4',
        weight_decay: '1e-4',
        amp: true,
        augment: true,
        augmentStrategies: ['horizontal_flip', 'vertical_flip', 'color_jitter', 'blur'],
        early_stop_enabled: false,
        early_stop_patience: 10,
        debug_train: false,
        cuda_launch_blocking: false,
        score_threshold: 0.25,
        ap_score_threshold: 0.001,
      },
      evalSplit: 'test',
      evalLoading: false,
      evalMetrics: null,
      evalCached: false,
      evalEvaluatedAt: null,
      evalLogLines: [],
      evalPollTimer: null,
      taskRequest: 0,
      projects: [],
    }
  },
  computed: {
    projectDisplay() {
      const pid = this.task.project_id
      if (!pid) return ''
      const p = this.projects.find(x => x.id === pid)
      return p ? p.name + ' (' + pid + ')' : pid
    },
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
    evalHistorical() {
      const record = this.task?.eval_metrics?.[this.evalSplit]
      return record?.historical || (record?.metrics && !record.input_key && record.metrics.metrics_version == null)
    },
    perClassCols() {
      const pc = this.evalMetrics?.per_class
      if (!pc?.length) return []
      return Object.keys(pc[0]).filter(k => k.startsWith('AP'))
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
    }, POLL_INTERVAL_TASKS)
  },
  watch: {
    evalSplit: 'syncEvalFromTask',
    'task.eval_metrics': 'syncEvalFromTask',
  },
  beforeUnmount() {
    if (this.ws) this.ws.close()
    if (this.timer) clearInterval(this.timer)
    this.evalLoading = false
    this.stopEvalPoll()
  },
  methods: {
    async loadTask(id) {
      const request = ++this.taskRequest
      try {
        const resp = await fetch('/api/tasks/' + id)
        if (resp.ok) {
          const task = await resp.json()
          if (request !== this.taskRequest) return
          this.task = task
        }
        if (!this.projects.length) {
          const pr = await fetch('/api/projects')
          if (pr.ok) this.projects = await pr.json()
        }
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
      this.editForm.num_workers = typeof t.train?.num_workers === 'number' ? t.train.num_workers : 8
      this.editForm.lr = String(t.optimizer?.lr ?? '1e-4')
      this.editForm.weight_decay = String(t.optimizer?.weight_decay ?? '1e-4')
      this.editForm.amp = t.train?.amp !== false
      this.editForm.augment = t.train?.augment !== false
      this.editForm.augmentStrategies = this._augmentToStrategies(t.train?.augment)
      const patience = t.train?.early_stop_patience ?? 0
      this.editForm.early_stop_enabled = !!patience
      this.editForm.early_stop_patience = patience || 10
      this.editForm.debug_train = !!t.train?.debug_train
      this.editForm.cuda_launch_blocking = t.train?.cuda_launch_blocking !== false
      this.editVisible = true
    },
    async saveEdit() {
      try {
        const aug = this._strategiesToAugment(this.editForm.augment, this.editForm.augmentStrategies)
        const body = {
          train: {
            epochs: this.editForm.epochs,
            batch_size: this.editForm.batch_size,
            amp: this.editForm.amp,
            augment: aug,
            early_stop_patience: this.editForm.early_stop_enabled
              ? (this.editForm.early_stop_patience || 10)
              : 0,
            debug_train: this.editForm.debug_train,
            cuda_launch_blocking: this.editForm.cuda_launch_blocking,
            num_workers: this.editForm.num_workers,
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
          msg.error(await parseApiError(resp))
          return
        }
        this.task = await resp.json()
        this.editVisible = false
        msg.success('参数已更新')
      } catch (e) {
        msg.error('保存失败: ' + e.message)
      }
    },
    async startTask() {
      try {
        const resp = await fetch('/api/tasks/' + this.task.id + '/start', { method: 'POST' })
        if (!resp.ok) {
          msg.error(await parseApiError(resp))
          return
        }
        const result = await resp.json()
        await this.loadTask(this.task.id)
        if (result.status === 'queued') {
          msg.info('已加入队列，前序任务完成后自动开始')
        } else {
          msg.success('训练已启动')
        }
      } catch (e) {
        msg.error('启动失败: ' + e.message)
      }
    },
    openResumeDialog() {
      const t = this.cfg
      this.resumeForm.extra_epochs = 10
      this.resumeForm.batch_size = t.train?.batch_size ?? 16
      this.resumeForm.num_workers = typeof t.train?.num_workers === 'number' ? t.train.num_workers : 8
      const imgSize = t.model?.image_size
      if (Array.isArray(imgSize)) {
        this.resumeForm.image_height = imgSize[0] ?? 640
        this.resumeForm.image_width = imgSize[1] ?? this.resumeForm.image_height
      } else {
        this.resumeForm.image_height = imgSize ?? 640
        this.resumeForm.image_width = imgSize ?? 640
      }
      this.resumeForm.lr = String(t.optimizer?.lr ?? '1e-4')
      this.resumeForm.weight_decay = String(t.optimizer?.weight_decay ?? '1e-4')
      this.resumeForm.amp = t.train?.amp !== false
      this.resumeForm.augment = t.train?.augment !== false
      this.resumeForm.augmentStrategies = this._augmentToStrategies(t.train?.augment)
      const patience = t.train?.early_stop_patience ?? 0
      this.resumeForm.early_stop_enabled = !!patience
      this.resumeForm.early_stop_patience = patience || 10
      this.resumeForm.debug_train = !!t.train?.debug_train
      this.resumeForm.cuda_launch_blocking = t.train?.cuda_launch_blocking !== false
      const ev = this.cfg.eval || {}
      this.resumeForm.ap_score_threshold = ev.ap_score_threshold ?? 0.001
      this.resumeForm.score_threshold = ev.operating_score_threshold ?? ev.score_threshold ?? 0.25
      this.resumeVisible = true
    },
    async confirmResume() {
      this.resumeVisible = false
      try {
        const f = this.resumeForm
        const aug = this._strategiesToAugment(f.augment, f.augmentStrategies)
        const body = JSON.stringify({
          extra_epochs: f.extra_epochs,
          overrides: {
            train: {
              batch_size: f.batch_size,
              num_workers: f.num_workers,
              amp: f.amp,
              augment: aug,
              early_stop_patience: f.early_stop_enabled ? (f.early_stop_patience || 10) : 0,
              debug_train: f.debug_train,
              cuda_launch_blocking: f.cuda_launch_blocking !== false,
            },
            optimizer: {
              lr: parseFloat(f.lr) || 1e-4,
              weight_decay: parseFloat(f.weight_decay) || 1e-4,
            },
            model: {
              image_size: [f.image_height || 640, f.image_width || 640],
            },
            eval: {
              ap_score_threshold: f.ap_score_threshold ?? 0.001,
              operating_score_threshold: f.score_threshold ?? 0.25,
            },
          },
        })
        const resp = await fetch('/api/tasks/' + this.task.id + '/resume', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body,
        })
        if (!resp.ok) {
          msg.error(await parseApiError(resp))
          return
        }
        const newTask = await resp.json()
        msg.success('已基于当前任务创建续训任务')
        this.$router.push('/task/' + newTask.id)
      } catch (e) {
        msg.error('续训失败: ' + e.message)
      }
    },
    async resumeTask() {
      this.openResumeDialog()
    },
    async cancelQueue() {
      try {
        const resp = await fetch('/api/tasks/' + this.task.id + '/stop', { method: 'POST' })
        if (!resp.ok) return msg.error(await parseApiError(resp))
        await this.loadTask(this.task.id)
        msg.info('已取消排队')
      } catch (e) {
        msg.error('取消失败')
      }
    },
    async stopTask() {
      try {
        const resp = await fetch('/api/tasks/' + this.task.id + '/stop', { method: 'POST' })
        if (!resp.ok) return msg.error(await parseApiError(resp))
        await this.loadTask(this.task.id)
        msg.warning('训练已停止')
      } catch (e) { msg.error('停止失败') }
    },
    async runEval(refresh) {
      if (this.evalLoading) return
      this.stopEvalPoll()
      this.evalLoading = true
      this.evalLogLines = []
      try {
        const q = new URLSearchParams({ split: this.evalSplit, refresh: refresh ? 1 : 0 })
        const resp = await fetch('/api/tasks/' + this.task.id + '/eval/start?' + q, { method: 'POST' })
        if (!resp.ok) {
          msg.error(await parseApiError(resp))
          this.evalLoading = false
          return
        }
        const data = await resp.json()
        if (data.cached && data.metrics) {
          // Ignore task requests started before this response.
          this.taskRequest++
          this.evalMetrics = data.metrics
          this.evalCached = true
          this.evalEvaluatedAt = data.evaluated_at || null
          this.evalLoading = false
          msg.success('已加载缓存结果')
          return
        }
        if (!data.started) {
          this.evalLoading = false
          return
        }
        this.pollEvalStatus()
      } catch (e) {
        msg.error('评估失败: ' + e.message)
        this.evalLoading = false
      }
    },
    stopEvalPoll() {
      if (this.evalPollTimer) {
        clearTimeout(this.evalPollTimer)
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
              msg.error('评估失败: ' + data.error)
            } else if (data.metrics) {
              this.evalMetrics = data.metrics
              this.evalCached = false
              this.evalEvaluatedAt = new Date().toISOString()
              this.loadTask(this.task.id)
              msg.success('评估完成')
            }
          }
        } catch (e) {
          // Retry transient request failures on the next tick.
        } finally {
          if (this.evalLoading) this.evalPollTimer = setTimeout(poll, POLL_INTERVAL_EVAL)
        }
      }
      await poll()
    },
    syncEvalFromTask() {
      if (this.evalLoading) return
      const cached = this.task?.eval_metrics?.[this.evalSplit]
      // Older dashboards persist unversioned metrics without an input key.
      // Display them as history. Keep keyed cache validation for modern records.
      if (Number.isFinite(cached?.metrics?.mAP) &&
          (!cached.input_key || cached.historical || cached.metrics.metrics_version === 2)) {
        this.evalMetrics = cached.metrics
        this.evalCached = true
        this.evalEvaluatedAt = cached.evaluated_at || null
      } else {
        this.evalMetrics = null
        this.evalCached = false
        this.evalEvaluatedAt = null
      }
    },
    _augmentToStrategies(aug) {
      const all = ['horizontal_flip', 'vertical_flip', 'color_jitter', 'blur', 'random_crop', 'cutout', 'mixup', 'mosaic']
      if (aug === false || aug == null) return []
      if (aug === true) return ['horizontal_flip', 'vertical_flip', 'color_jitter', 'blur']
      if (typeof aug === 'object') return all.filter(k => aug[k])
      return ['horizontal_flip', 'vertical_flip', 'color_jitter', 'blur']
    },
    _strategiesToAugment(enabled, strategies) {
      const all = ['horizontal_flip', 'vertical_flip', 'color_jitter', 'blur', 'random_crop', 'cutout', 'mixup', 'mosaic']
      if (!enabled) return false
      const sel = strategies || ['horizontal_flip', 'vertical_flip', 'color_jitter', 'blur']
      const out = {}
      all.forEach(k => { out[k] = sel.includes(k) })
      return out
    },
    formatAugment(aug) {
      if (aug === false || aug == null) return '关闭'
      if (aug === true) return '开启（全部）'
      const names = { horizontal_flip: '水平翻转', vertical_flip: '垂直翻转', color_jitter: '色彩抖动', blur: '高斯模糊', random_crop: '随机裁剪', cutout: 'Cutout', mixup: 'Mixup', mosaic: 'Mosaic' }
      const sel = Object.keys(aug).filter(k => aug[k]).map(k => names[k] || k)
      return sel.length ? sel.join('、') : '关闭'
    },
    formatEvalTime(iso) {
      if (!iso) return ''
      try {
        return new Date(iso).toLocaleString('zh-CN')
      } catch {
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
          msg.error(await parseApiError(resp))
        }
      } catch (e) {
        msg.error('请求失败')
      } finally {
        this.predLoading = false
      }
    },
    statusType: statusType,
    statusText: statusText,
  }
}
