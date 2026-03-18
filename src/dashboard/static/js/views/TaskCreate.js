/**
 * 新建任务页：左侧表单 + 右侧 YAML 预览。
 */
const TaskCreate = {
  components: { ConfigForm },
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
  data() {
    return { formData: {}, submitting: false }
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
        '  image_size: [' + (f.image_size || 640) + ', ' + (f.image_size || 640) + ']',
        '  pretrained_backbone: true',
        '',
        'train:',
        '  batch_size: ' + (f.batch_size || 16),
        '  epochs: ' + (f.epochs || 50),
        '  amp: ' + (f.amp !== false ? 'true' : 'false'),
        '  num_workers: 8',
        '  pin_memory: true',
        '  augment: ' + (f.augment !== false ? 'true' : 'false'),
        '  early_stop_patience: ' + (f.early_stop_enabled ? (f.early_stop_patience || 10) : '0  # 已关闭'),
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
    async submit() {
      const task = await this.createTask()
      if (task) {
        try {
          const resp = await fetch('/api/tasks/' + task.id + '/start', { method: 'POST' })
          if (resp.ok) {
            const result = await resp.json()
            if (result.status === 'queued') {
              ElementPlus.ElMessage.info('任务已创建，已加入队列等待执行')
            } else {
              ElementPlus.ElMessage.success('任务已创建并启动')
            }
          } else {
            ElementPlus.ElMessage.warning('任务已创建，但启动失败')
          }
        } catch(e) {
          ElementPlus.ElMessage.warning('任务已创建，但启动失败')
        }
        this.$router.push('/task/' + task.id)
      }
    },
    async submitOnly() {
      const task = await this.createTask()
      if (task) {
        ElementPlus.ElMessage.success('任务已创建')
        this.$router.push('/')
      }
    },
    async createTask() {
      this.submitting = true
      const f = this.formData
      try {
        const body = {
          name: f.name || '训练任务',
          model_config_path: f.model_config || 'configs/models/retinanet.yaml',
          overrides: {
            train: {
              epochs: f.epochs || 50,
              batch_size: f.batch_size || 16,
              amp: f.amp !== false,
              augment: f.augment !== false,
              early_stop_patience: f.early_stop_enabled ? (f.early_stop_patience || 10) : 0,
            },
            optimizer: {
              lr: parseFloat(f.lr) || 1e-4,
              weight_decay: parseFloat(f.weight_decay) || 1e-4,
            },
            model: {
              image_size: [f.image_size || 640, f.image_size || 640],
            },
          }
        }
        const resp = await fetch('/api/tasks', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        })
        if (!resp.ok) {
          const err = await resp.json()
          ElementPlus.ElMessage.error(err.detail || '创建失败')
          return null
        }
        return await resp.json()
      } catch (e) {
        ElementPlus.ElMessage.error('请求失败')
        return null
      } finally {
        this.submitting = false
      }
    }
  }
}
