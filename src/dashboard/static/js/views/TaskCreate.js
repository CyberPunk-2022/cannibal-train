/**
 * 新建任务页：左侧表单 + 右侧 YAML 预览。
 */
const TaskCreate = {
  components: {},
  template: `
    <div>
      <div style="display:flex;align-items:center;margin-bottom:20px;">
        <el-button text @click="$router.push('/')">
          <el-icon><ArrowLeft /></el-icon>
        </el-button>
        <h2 style="font-size:20px;font-weight:600;margin-left:8px;">新建训练任务</h2>
      </div>
      <div class="create-layout">
        <el-card shadow="never">
          <el-form label-width="100px" style="margin-bottom:16px;">
            <el-form-item label="所属项目" required>
              <el-select v-model="projectId" placeholder="选择项目" style="width:100%;" filterable @change="onProjectChange">
                <el-option v-for="p in projects" :key="p.id" :label="p.name" :value="p.id" />
              </el-select>
            </el-form-item>
          </el-form>
          <config-form v-model="formData" />
          <el-button type="primary" style="width:100%;margin-top:16px;" @click="submit" :loading="submitting">
            创建并启动
          </el-button>
          <el-button style="width:100%;margin-top:8px;" @click="submitOnly" :loading="submitting">
            仅创建（稍后启动）
          </el-button>
        </el-card>
        <el-card shadow="never">
          <template #header><span style="font-weight:600;">配置预览</span></template>
          <pre class="yaml-preview"><template v-for="(line, i) in yamlPreviewLines" :key="i">{{ line }}
</template></pre>
        </el-card>
      </div>
    </div>
  `,
  inject: ['projectState', 'setCurrentProject'],
  data() {
    return {
      formData: {},
      submitting: false,
      projects: [],
      projectId: typeof localStorage !== 'undefined' ? (localStorage.getItem(CURRENT_PROJECT_KEY) || '') : '',
    }
  },
  async mounted() {
    try {
      const r = await fetch('/api/projects')
      if (r.ok) {
        this.projects = await r.json()
        const cur = this.projectState.currentProjectId
        if (cur && this.projects.some((p) => p.id === cur)) {
          this.projectId = cur
        } else if (!this.projectId && this.projects.length) {
          this.projectId = this.projects[0].id
        }
        if (this.projectId && !this.projects.some((p) => p.id === this.projectId) && this.projects.length) {
          this.projectId = this.projects[0].id
        }
      }
    } catch (e) {
      console.error(e)
    }
    this.$watch(
      () => this.projectState.currentProjectId,
      (v) => {
        if (v && this.projects.some((p) => p.id === v)) this.projectId = v
      }
    )
  },
  computed: {
    yamlPreview() {
      const f = this.formData
      const cfgPath = f.model_config || 'configs/models/retinanet.yaml'
      const modelName = cfgPath.split('/').pop().replace('.yaml', '')
      return [
        '# 训练配置预览 (' + modelName + ')',
        '',
        'model:',
        '  name: "' + modelName + '"',
        '  image_size: [' + (f.image_height || 640) + ', ' + (f.image_width || 640) + ']',
        '  pretrained_backbone: true',
        '',
        'train:',
        '  batch_size: ' + (f.batch_size || 16),
        '  epochs: ' + (f.epochs || 50),
        '  amp: ' + (f.amp !== false ? 'true' : 'false'),
        '  cuda_launch_blocking: ' + (f.cuda_launch_blocking !== false ? 'true' : 'false'),
        '  num_workers: ' + (f.num_workers != null && f.num_workers !== '' ? f.num_workers : 8),
        '  pin_memory: true',
        '  augment: ' + (f.augment === false ? 'false' : (f.augmentStrategies || ['horizontal_flip', 'vertical_flip', 'color_jitter', 'blur']).join(', ')),
        '  early_stop_patience: ' + (f.early_stop_enabled ? (f.early_stop_patience || 10) : '0  # 已关闭'),
        '',
        'eval:',
        '  ap_score_threshold: ' + (f.ap_score_threshold ?? 0.001),
        '  operating_score_threshold: ' + (f.score_threshold ?? 0.25),
        '',
        'optimizer:',
        '  name: "adamw"',
        '  lr: ' + (f.lr || '1e-4'),
        '  weight_decay: ' + (f.weight_decay || '1e-4'),
      ].join('\n')
    },
    yamlPreviewLines() {
      return this.yamlPreview.split('\n')
    }
  },
  methods: {
    onProjectChange() {
      if (this.projectId) this.setCurrentProject(this.projectId)
    },
    async submit() {
      const task = await this.createTask()
      if (task) {
        try {
          const resp = await fetch('/api/tasks/' + task.id + '/start', { method: 'POST' })
          if (resp.ok) {
            const result = await resp.json()
            if (result.status === 'queued') {
              msg.info('任务已创建，已加入队列等待执行')
            } else {
              msg.success('任务已创建并启动')
            }
          } else {
            msg.warning('任务已创建，但启动失败')
          }
        } catch(e) {
          msg.warning('任务已创建，但启动失败')
        }
        this.$router.push('/task/' + task.id)
      }
    },
    async submitOnly() {
      const task = await this.createTask()
      if (task) {
        msg.success('任务已创建')
        this.$router.push('/')
      }
    },
    async createTask() {
      if (!this.projectId) {
        msg.warning('请选择项目')
        return null
      }
      this.submitting = true
      const f = this.formData
      try {
        const body = {
          project_id: this.projectId,
          name: f.name || '训练任务',
          model_config_path: f.model_config || 'configs/models/retinanet.yaml',
          overrides: {
            train: {
              epochs: f.epochs || 50,
              batch_size: f.batch_size || 16,
              amp: f.amp !== false,
              augment: (() => {
                if (f.augment === false) return false
                const all = ['horizontal_flip', 'vertical_flip', 'color_jitter', 'blur', 'random_crop', 'cutout', 'mixup', 'mosaic']
                const sel = f.augmentStrategies || ['horizontal_flip', 'vertical_flip', 'color_jitter', 'blur']
                const out = {}
                all.forEach(k => { out[k] = sel.includes(k) })
                return out
              })(),
              early_stop_patience: f.early_stop_enabled ? (f.early_stop_patience || 10) : 0,
              debug_train: !!f.debug_train,
              cuda_launch_blocking: f.cuda_launch_blocking !== false,
              num_workers: typeof f.num_workers === 'number' ? f.num_workers : 8,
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
          }
        }
        const resp = await fetch('/api/tasks', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        })
        if (!resp.ok) {
          msg.error(await parseApiError(resp))
          return null
        }
        return await resp.json()
      } catch (e) {
        msg.error('请求失败')
        return null
      } finally {
        this.submitting = false
      }
    }
  }
}
