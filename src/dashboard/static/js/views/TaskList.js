/**
 * 任务列表页：队列面板（可拖拽排序）+ 卡片式展示所有训练任务。
 */
const TaskList = {
  components: {},
  template: `
    <div>
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:20px;">
        <h2 style="font-size:20px;font-weight:600;">训练任务</h2>
        <el-button type="primary" @click="$router.push('/create')">
          <el-icon style="margin-right:4px;"><Plus /></el-icon> 新建任务
        </el-button>
      </div>

      <!-- 训练队列面板 -->
      <div v-if="queueTasks.length" class="queue-panel">
        <div class="queue-panel-header" @click="queueCollapsed = !queueCollapsed">
          <span class="queue-panel-title">
            <el-icon style="margin-right:6px;"><Sort /></el-icon>
            训练队列
            <el-tag size="small" type="info" style="margin-left:8px;">{{ queueTasks.length }}</el-tag>
          </span>
          <el-icon class="queue-collapse-icon" :class="{ collapsed: queueCollapsed }">
            <ArrowUp />
          </el-icon>
        </div>
        <div v-show="!queueCollapsed" class="queue-flow-wrap">
          <div class="queue-flow" ref="queueFlow">
            <div v-for="(t, idx) in queueTasks" :key="t.id"
                 class="queue-item" :class="t.status"
                 :data-id="t.id"
                 @click="$router.push('/task/' + t.id)">
              <div class="queue-item-drag" v-if="t.status === 'queued'">
                <el-icon><DCaret /></el-icon>
              </div>
              <div class="queue-item-body">
                <div class="queue-item-name">{{ t.name }}</div>
                <div class="queue-item-info">
                  <el-tag :type="statusType(t.status)" size="small" effect="dark">{{ statusText(t.status) }}</el-tag>
                  <span v-if="t.status === 'running'" class="queue-item-progress">
                    Epoch {{ t.current_epoch }}/{{ t.total_epochs }}
                  </span>
                  <span v-if="t.status === 'queued'" class="queue-item-pos">#{{ idx }}</span>
                </div>
              </div>
              <div class="queue-item-actions" @click.stop>
                <el-button v-if="t.status === 'queued'" size="small" text type="danger" @click="cancelQueue(t.id)">
                  <el-icon><Close /></el-icon>
                </el-button>
              </div>
            </div>
          </div>
          <div v-if="queueTasks.filter(t => t.status === 'queued').length" class="queue-hint">
            <el-icon><InfoFilled /></el-icon> 拖拽排队任务可调整执行顺序
          </div>
        </div>
      </div>

      <div v-if="tasks.length" class="task-cards">
        <el-card v-for="t in tasks" :key="t.id" class="task-card" shadow="hover"
                 @click="$router.push('/task/' + t.id)">
          <div class="card-header">
            <h3>{{ t.name }}</h3>
            <el-tag :type="statusType(t.status)" size="small">{{ statusText(t.status) }}</el-tag>
          </div>
          <div class="card-meta">
            <div>模型：{{ t.model_config_path }}</div>
            <div>创建：{{ formatTime(t.created_at) }}</div>
          </div>
          <el-progress
            :percentage="t.total_epochs ? Math.round(t.current_epoch / t.total_epochs * 100) : 0"
            :status="t.status === 'completed' ? 'success' : (t.status === 'failed' ? 'exception' : '')"
            :stroke-width="8"
          />
          <div style="font-size:12px;color:#909399;margin-top:4px;">
            Epoch {{ t.current_epoch }} / {{ t.total_epochs }}
          </div>
          <div class="card-actions" @click.stop>
            <el-button v-if="t.status === 'pending'" size="small" type="success" @click="startTask(t.id)">启动</el-button>
            <el-button v-if="t.status === 'queued'" size="small" type="info" @click="cancelQueue(t.id)">取消排队</el-button>
            <el-button v-if="t.status === 'running'" size="small" type="warning" @click="stopTask(t.id)">停止</el-button>
            <el-button size="small" type="danger" @click="deleteTask(t.id)">删除</el-button>
          </div>
        </el-card>
      </div>

      <div v-else class="empty-state">
        <el-empty description="暂无训练任务">
          <el-button type="primary" @click="$router.push('/create')">创建第一个任务</el-button>
        </el-empty>
      </div>
    </div>
  `,
  data() {
    return { tasks: [], timer: null, queueCollapsed: false }
  },
  computed: {
    queueTasks() {
      const running = this.tasks.filter(t => t.status === 'running')
      const queued = this.tasks
        .filter(t => t.status === 'queued')
        .sort((a, b) => (a.queue_order || 0) - (b.queue_order || 0))
      return [...running, ...queued]
    }
  },
  async created() {
    await this.loadTasks()
    this.timer = setInterval(() => this.loadTasks(), 3000)
  },
  mounted() {
    this._sortable = null
    this.$nextTick(() => this.initSortable())
  },
  updated() {
    this.$nextTick(() => this.initSortable())
  },
  beforeUnmount() {
    if (this.timer) clearInterval(this.timer)
    if (this._sortable) { this._sortable.destroy(); this._sortable = null }
  },
  methods: {
    initSortable() {
      const el = this.$refs.queueFlow
      if (!el) {
        if (this._sortable) { this._sortable.destroy(); this._sortable = null }
        return
      }
      if (this._sortable) return

      this._sortable = Sortable.create(el, {
        animation: 200,
        handle: '.queue-item-drag',
        draggable: '.queue-item.queued',
        ghostClass: 'queue-item-ghost',
        chosenClass: 'queue-item-chosen',
        onEnd: (evt) => {
          const items = el.querySelectorAll('.queue-item.queued')
          const ids = Array.from(items).map(item => item.dataset.id)
          this.saveQueueOrder(ids)
        }
      })
    },
    async saveQueueOrder(taskIds) {
      try {
        await fetch('/api/tasks/queue-order', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ task_ids: taskIds })
        })
        await this.loadTasks()
      } catch (e) {
        console.error('保存队列顺序失败', e)
      }
    },
    async loadTasks() {
      try {
        const resp = await fetch('/api/tasks')
        this.tasks = await resp.json()
      } catch (e) { console.error(e) }
    },
    statusType(s) {
      return { pending: 'info', queued: 'warning', running: '', completed: 'success', failed: 'danger', stopped: 'warning' }[s] || 'info'
    },
    statusText(s) {
      return { pending: '等待中', queued: '排队中', running: '训练中', completed: '已完成', failed: '失败', stopped: '已停止' }[s] || s
    },
    formatTime(iso) {
      if (!iso) return '-'
      const d = new Date(iso)
      return d.toLocaleString('zh-CN')
    },
    async startTask(id) {
      try {
        const resp = await fetch(`/api/tasks/${id}/start`, { method: 'POST' })
        if (!resp.ok) {
          const err = await resp.json()
          ElementPlus.ElMessage.error(err.detail || '启动失败')
          return
        }
        const result = await resp.json()
        await this.loadTasks()
        if (result.status === 'queued') {
          ElementPlus.ElMessage.info('已加入队列，前序任务完成后自动开始')
        } else {
          ElementPlus.ElMessage.success('任务已启动')
        }
      } catch (e) {
        ElementPlus.ElMessage.error('启动失败: ' + e.message)
      }
    },
    async cancelQueue(id) {
      try {
        await fetch(`/api/tasks/${id}/stop`, { method: 'POST' })
        await this.loadTasks()
        if (this._sortable) { this._sortable.destroy(); this._sortable = null }
        ElementPlus.ElMessage.info('已取消排队')
      } catch (e) {
        ElementPlus.ElMessage.error('取消失败')
      }
    },
    async stopTask(id) {
      try {
        await fetch(`/api/tasks/${id}/stop`, { method: 'POST' })
        await this.loadTasks()
        ElementPlus.ElMessage.warning('任务已停止')
      } catch (e) {
        ElementPlus.ElMessage.error('停止失败')
      }
    },
    async deleteTask(id) {
      try {
        await ElementPlus.ElMessageBox.confirm('确定删除此任务？', '确认', { type: 'warning' })
        await fetch(`/api/tasks/${id}`, { method: 'DELETE' })
        await this.loadTasks()
        if (this._sortable) { this._sortable.destroy(); this._sortable = null }
        ElementPlus.ElMessage.success('已删除')
      } catch (e) {}
    },
  }
}
