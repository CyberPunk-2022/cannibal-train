/**
 * 训练参数表单组件：可视化编辑常用训练参数。
 */
const ConfigForm = {
  props: {
    modelValue: { type: Object, default: () => ({}) },
  },
  emits: ['update:modelValue'],
  template: `
    <el-form label-position="top" size="default">
      <el-form-item label="任务名称">
        <el-input v-model="form.name" placeholder="如：RetinaNet 基线 50轮"></el-input>
      </el-form-item>
      <el-form-item label="模型配置">
        <el-select v-model="form.model_config" placeholder="选择模型配置" style="width:100%">
          <el-option v-for="c in configs" :key="c.path" :label="c.name" :value="c.path" />
        </el-select>
      </el-form-item>
      <el-divider content-position="left">训练参数</el-divider>
      <el-row :gutter="16">
        <el-col :span="12">
          <el-form-item label="训练轮数 (epochs)">
            <el-input-number v-model="form.epochs" :min="1" :max="500" style="width:100%" />
          </el-form-item>
        </el-col>
        <el-col :span="12">
          <el-form-item label="批大小 (batch_size)">
            <el-input-number v-model="form.batch_size" :min="1" :max="128" style="width:100%" />
          </el-form-item>
        </el-col>
      </el-row>
      <el-row :gutter="16">
        <el-col :span="12">
          <el-form-item label="DataLoader 进程数 (num_workers)">
            <el-tooltip content="0=主进程加载；&gt;0 用子进程预取。Windows 上若卡死可改回 0。" placement="top">
              <el-input-number v-model="form.num_workers" :min="0" :max="32" style="width:100%" />
            </el-tooltip>
          </el-form-item>
        </el-col>
      </el-row>
      <el-row :gutter="16">
        <el-col :span="12">
          <el-form-item label="学习率 (lr)">
            <el-input v-model="form.lr" placeholder="1e-4" />
          </el-form-item>
        </el-col>
        <el-col :span="12">
          <el-form-item label="权重衰减">
            <el-input v-model="form.weight_decay" placeholder="1e-4" />
          </el-form-item>
        </el-col>
      </el-row>
      <el-row :gutter="16">
        <el-col :span="12">
          <el-form-item label="输入高度 (H)">
            <el-input-number v-model="form.image_height" :min="32" :max="4096" :step="32" style="width:100%" />
          </el-form-item>
        </el-col>
        <el-col :span="12">
          <el-form-item label="输入宽度 (W)">
            <el-input-number v-model="form.image_width" :min="32" :max="4096" :step="32" style="width:100%" />
          </el-form-item>
        </el-col>
      </el-row>
      <el-row :gutter="16">
        <el-col :span="12">
          <el-form-item label="混合精度 (AMP)">
            <el-switch v-model="form.amp" />
          </el-form-item>
        </el-col>
      </el-row>
      <el-form-item label="CUDA 同步 (CUDA_LAUNCH_BLOCKING)">
        <el-tooltip content="开启：每个 CUDA 调用与 CPU 同步，便于对齐报错、复现部分 Windows 卡死，GPU 利用率可能偏低。关闭：异步调度，吞吐通常更高。" placement="top">
          <el-switch v-model="form.cuda_launch_blocking" />
        </el-tooltip>
        <span style="font-size:12px;color:var(--el-text-color-secondary);margin-left:10px;">默认关闭（异步）；排错时再开</span>
      </el-form-item>
      <el-divider content-position="left">数据增强</el-divider>
      <el-row :gutter="16">
        <el-col :span="8">
          <el-form-item label="启用数据增强">
            <el-switch v-model="form.augment" />
          </el-form-item>
        </el-col>
        <el-col :span="16" v-if="form.augment">
          <el-checkbox-group v-model="form.augmentStrategies" style="font-size:14px;">
            <div style="display:flex;flex-wrap:wrap;gap:10px 20px;padding-top:8px;">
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
        </el-col>
      </el-row>
      <el-divider content-position="left">早停策略</el-divider>
      <el-row :gutter="16">
        <el-col :span="8">
          <el-form-item label="启用早停">
            <el-switch v-model="form.early_stop_enabled" />
          </el-form-item>
        </el-col>
        <el-col :span="8">
          <el-form-item label="诊断模式（卡死定位）">
            <el-tooltip content="开启后在 train.log 打 trace，卡死时看最后一行可定位卡点" placement="top">
              <el-switch v-model="form.debug_train" />
            </el-tooltip>
          </el-form-item>
        </el-col>
        <el-col :span="16">
          <el-form-item label="耐心轮数（Val Loss 连续多少轮不降则停止）">
            <el-input-number v-model="form.early_stop_patience" :min="3" :max="50"
                             :disabled="!form.early_stop_enabled" style="width:100%" />
          </el-form-item>
        </el-col>
      </el-row>
      <el-divider content-position="left">评估参数</el-divider>
      <el-row :gutter="16">
        <el-col :span="12">
          <el-form-item label="精确率和召回率的置信度阈值">
            <el-input-number v-model="form.score_threshold" :min="form.ap_score_threshold || 0" :max="0.99" :step="0.01"
                             :precision="3" style="width:100%" />
          </el-form-item>
        </el-col>
        <el-col :span="12">
          <el-form-item label="AP 候选框置信度下限">
            <el-input-number v-model="form.ap_score_threshold" :min="0" :max="form.score_threshold"
                             :step="0.001" :precision="3" style="width:100%" />
          </el-form-item>
        </el-col>
      </el-row>
    </el-form>
  `,
  data() {
    return {
      configs: [],
      form: {
        name: '',
        model_config: 'configs/models/retinanet.yaml',
        epochs: 50,
        batch_size: 16,
        num_workers: 8,
        lr: '1e-4',
        weight_decay: '1e-4',
        image_height: 640,
        image_width: 640,
        amp: true,
        augment: true,
        augmentStrategies: ['horizontal_flip', 'vertical_flip', 'color_jitter', 'blur'],
        early_stop_enabled: false,
        early_stop_patience: 10,
        debug_train: false,
        cuda_launch_blocking: false,
        score_threshold: 0.25,
        ap_score_threshold: 0.001,
      }
    }
  },
  watch: {
    form: {
      handler(val) { this.$emit('update:modelValue', { ...val }) },
      deep: true,
    },
    'form.model_config'(newPath) {
      const cfg = this.configs.find(c => c.path === newPath)
      if (cfg && cfg.defaults) {
        const d = cfg.defaults
        if (d.epochs != null) this.form.epochs = d.epochs
        if (d.batch_size != null) this.form.batch_size = d.batch_size
        if (d.num_workers != null) this.form.num_workers = d.num_workers
        if (d.lr != null) this.form.lr = String(d.lr)
        if (d.weight_decay != null) this.form.weight_decay = String(d.weight_decay)
        if (d.image_size != null) {
          if (Array.isArray(d.image_size)) {
            this.form.image_height = d.image_size[0] ?? 640
            this.form.image_width = d.image_size[1] ?? this.form.image_height
          } else {
            this.form.image_height = d.image_size
            this.form.image_width = d.image_size
          }
        }
        if (d.amp != null) this.form.amp = d.amp
        this.form.ap_score_threshold = d.ap_score_threshold ?? 0.001
        this.form.score_threshold = d.operating_score_threshold ?? 0.25
        this.form.name = cfg.name.toUpperCase() + ' 训练'
      }
    },
  },
  async created() {
    try {
      const resp = await fetch('/api/configs')
      this.configs = await resp.json()
    } catch(e) { console.error(e) }
    this.$emit('update:modelValue', { ...this.form })
  }
}
