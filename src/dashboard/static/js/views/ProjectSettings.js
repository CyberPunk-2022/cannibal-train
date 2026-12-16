/**
 * 项目配置：仅展示左侧当前选中项目，导入数据、扫描类别、划分数据集等。
 */
const ProjectSettings = {
  template: `
    <div class="project-config-page">
      <div class="project-config-toolbar">
        <div class="project-config-toolbar-left">
          <el-button text @click="$router.push('/')"><el-icon><ArrowLeft /></el-icon></el-button>
          <div>
            <h2 class="project-config-title">项目配置</h2>
            <p class="project-config-sub">管理当前项目的数据路径、标注与 train/val/test 划分</p>
          </div>
        </div>
        <el-button type="primary" @click="showCreateDialog = true">
          <el-icon style="margin-right:4px;"><Plus /></el-icon> 新建项目
        </el-button>
      </div>

      <div v-if="!projectState.currentProjectId" class="project-config-empty">
        <el-empty description="请先在左侧选择一个项目">
          <el-button type="primary" @click="showCreateDialog = true">新建项目</el-button>
        </el-empty>
      </div>

      <div v-else v-loading="loading" class="project-config-body">
        <div v-if="currentProject" class="project-config-stack">
          <!-- 概览 -->
          <div class="project-config-hero">
            <div class="project-config-hero-icon" aria-hidden="true">◇</div>
            <div class="project-config-hero-text">
              <div class="project-config-hero-row">
                <span class="project-config-hero-name">{{ currentProject.name }}</span>
                <el-tag size="small" type="info" effect="plain">{{ currentProject.task_type }}</el-tag>
              </div>
              <div class="project-config-hero-id">项目 ID · {{ currentProject.id }}</div>
            </div>
          </div>

          <!-- 路径与类别 -->
          <el-card shadow="never" class="project-config-card">
            <template #header>
              <span class="project-config-card-title">路径与类别</span>
            </template>
            <el-descriptions :column="1" border size="small" class="project-config-desc">
              <el-descriptions-item label="数据根目录 (data_root)">
                <code class="project-config-code">{{ currentProject.data_root }}</code>
              </el-descriptions-item>
              <el-descriptions-item label="图像目录">{{ currentProject.images_dir }}</el-descriptions-item>
              <el-descriptions-item label="标注目录">{{ currentProject.annotations_dir }}</el-descriptions-item>
              <el-descriptions-item label="划分列表目录">{{ currentProject.splits_dir }}</el-descriptions-item>
              <el-descriptions-item label="划分比例">
                train / val / test = {{ splitRatioText }}
              </el-descriptions-item>
              <el-descriptions-item label="随机种子">{{ currentProject.split_seed }}</el-descriptions-item>
              <el-descriptions-item label="类别">
                <span v-if="(currentProject.class_names || []).length">
                  {{ (currentProject.class_names || []).join('、') }}
                </span>
                <span v-else class="project-config-muted">未配置，可先扫描或手动写入</span>
              </el-descriptions-item>
            </el-descriptions>
          </el-card>

          <!-- 导入数据 -->
          <el-card shadow="never" class="project-config-card">
            <template #header>
              <span class="project-config-card-title">导入数据</span>
              <span class="project-config-card-hint">上传到当前项目目录，保留子文件夹结构</span>
            </template>
            <input
              ref="folderInput"
              type="file"
              webkitdirectory
              directory
              multiple
              class="project-config-hidden-input"
              @change="onFolderInputChange"
            />
            <div class="project-config-actions-row">
              <el-button @click="$refs.folderInput.click()">
                <el-icon style="margin-right:4px;"><Folder /></el-icon> 选择文件夹
              </el-button>
              <el-button v-if="pendingFiles.length" text type="danger" @click="clearPending">清除已选</el-button>
            </div>
            <div
              class="dataset-drop-zone project-config-drop"
              :class="{ 'dataset-drop-zone--active': dropActive }"
              @dragenter.prevent="dropActive = true"
              @dragleave.prevent="onDragLeave"
              @dragover.prevent="dropActive = true"
              @drop.prevent="onDropFolder"
            >
              <el-icon class="project-config-drop-icon"><Upload /></el-icon>
              <p v-if="!pendingFiles.length" class="project-config-drop-text">
                拖拽本地数据集文件夹到此处，或点击上方「选择文件夹」
              </p>
              <p v-else class="project-config-drop-text">
                已选 <strong>{{ pendingFiles.length }}</strong> 个文件（约 {{ formatPendingSize() }}）
              </p>
            </div>
            <el-button
              type="primary"
              :loading="creating"
              :disabled="!pendingFiles.length"
              style="margin-top:12px;"
              @click="uploadToCurrentProject"
            >
              上传到当前项目
            </el-button>
            <p class="project-config-tip">
              LabelMe 图像与 JSON 需位于配置的标注目录下；路径与仓库内 <code>data/projects/&lt;ID&gt;/</code> 一致。
            </p>
          </el-card>

          <!-- Hugging Face 导入（一期：目标检测 COCO 风格） -->
          <el-card
            v-if="currentProject && currentProject.task_type === 'detection'"
            shadow="never"
            class="project-config-card"
          >
            <template #header>
              <span class="project-config-card-title">从 Hugging Face 导入</span>
              <span class="project-config-card-hint">需已安装 datasets（pip install datasets）；默认不信任远程代码</span>
            </template>
            <el-input
              v-model="hfUrl"
              type="textarea"
              :rows="2"
              placeholder="数据集链接或 org/name，例如 https://huggingface.co/datasets/... 或 username/dataset-name"
              clearable
            />
            <div class="project-config-actions-row" style="margin-top:12px;flex-wrap:wrap;gap:8px;">
              <el-select v-model="hfSplitMode" placeholder="划分模式" style="width:200px;">
                <el-option label="沿用 HF 划分 (hf_native)" value="hf_native" />
                <el-option label="合并后按项目比例重划 (resplit)" value="resplit" />
              </el-select>
              <el-input-number v-model="hfMaxSamples" :min="1" :max="500000" :step="100" />
              <span class="project-config-muted" style="font-size:12px;">max_samples</span>
            </div>
            <div style="margin-top:10px;">
              <el-checkbox v-model="hfTrustRemoteCode">允许 trust_remote_code（仅当加载失败且知悉风险时）</el-checkbox>
            </div>
            <el-button
              type="primary"
              style="margin-top:12px;"
              :loading="hfImporting"
              :disabled="!hfUrl.trim()"
              @click="importFromHuggingface"
            >
              导入到当前项目
            </el-button>
            <p v-if="hfLastSummary" class="project-config-scan-result" style="margin-top:10px;">{{ hfLastSummary }}</p>
          </el-card>
          <el-card
            v-else-if="currentProject && currentProject.task_type !== 'detection'"
            shadow="never"
            class="project-config-card"
          >
            <template #header>
              <span class="project-config-card-title">从 Hugging Face 导入</span>
            </template>
            <p class="project-config-muted">当前 task_type 非 detection，HF 导入将在后续版本开放。</p>
          </el-card>

          <!-- 类别扫描 -->
          <el-card shadow="never" class="project-config-card">
            <template #header>
              <span class="project-config-card-title">标注类别</span>
              <span class="project-config-card-hint">从 LabelMe JSON 统计矩形框标签</span>
            </template>
            <div class="project-config-actions-row">
              <el-button :loading="scanningId === projectState.currentProjectId" @click="scanClasses">
                扫描类别
              </el-button>
              <el-button
                type="success"
                :disabled="!lastScanClasses.length"
                @click="applyClasses"
              >
                写入类别到项目
              </el-button>
            </div>
            <div v-if="lastScanText" class="project-config-scan-result">{{ lastScanText }}</div>
            <p v-else class="project-config-muted">扫描后在此显示各类样本数</p>
          </el-card>

          <!-- 划分 -->
          <el-card shadow="never" class="project-config-card">
            <template #header>
              <span class="project-config-card-title">数据集划分</span>
              <span class="project-config-card-hint">生成 train.txt / val.txt / test.txt</span>
            </template>
            <el-button
              type="warning"
              :loading="splittingId === projectState.currentProjectId"
              @click="runSplit"
            >
              执行划分
            </el-button>
            <div v-if="lastSplitSummary" class="project-config-split-result">{{ lastSplitSummary }}</div>
          </el-card>
        </div>
      </div>

      <el-dialog v-model="showCreateDialog" title="新建项目" width="480px" destroy-on-close @opened="onCreateDialogOpened">
        <el-form label-position="top">
          <el-form-item label="项目名称" required>
            <el-input v-model="newName" placeholder="例如：产线 A 缺陷检测" clearable />
          </el-form-item>
          <el-form-item label="导入数据（可选）">
            <input
              ref="dialogFolderInput"
              type="file"
              webkitdirectory
              directory
              multiple
              class="project-config-hidden-input"
              @change="onDialogFolderChange"
            />
            <el-button size="small" @click="$refs.dialogFolderInput.click()">选择文件夹</el-button>
            <span v-if="dialogPendingFiles.length" style="margin-left:8px;font-size:13px;color:#606266;">
              已选 {{ dialogPendingFiles.length }} 个文件
            </span>
          </el-form-item>
        </el-form>
        <template #footer>
          <el-button @click="showCreateDialog = false">取消</el-button>
          <el-button type="primary" :loading="creating" :disabled="!newName.trim()" @click="createProject">创建</el-button>
          <el-button
            type="success"
            :loading="creating"
            :disabled="!newName.trim() || !dialogPendingFiles.length"
            @click="createProjectWithUpload"
          >
            创建并导入
          </el-button>
        </template>
      </el-dialog>
    </div>
  `,
  inject: ['projectState', 'reloadProjects', 'setCurrentProject'],
  data() {
    return {
      projects: [],
      loading: false,
      creating: false,
      newName: '',
      showCreateDialog: false,
      dialogPendingFiles: [],
      scanningId: null,
      splittingId: null,
      lastScanClasses: [],
      lastScanText: '',
      lastSplitSummary: '',
      pendingFiles: [],
      dropActive: false,
      hfUrl: '',
      hfSplitMode: 'hf_native',
      hfMaxSamples: 2000,
      hfTrustRemoteCode: false,
      hfImporting: false,
      hfLastSummary: '',
    }
  },
  computed: {
    currentProject() {
      const id = this.projectState.currentProjectId
      if (!id) return null
      return this.projects.find((p) => p.id === id) || null
    },
    splitRatioText() {
      const p = this.currentProject
      if (!p || !p.split_ratio) return '—'
      const r = p.split_ratio
      return `${r[0]} / ${r[1]} / ${r[2]}`
    },
  },
  watch: {
    'projectState.currentProjectId'() {
      this.lastScanText = ''
      this.lastScanClasses = []
      this.lastSplitSummary = ''
      this.pendingFiles = []
      this.hfLastSummary = ''
      this.hfUrl = ''
      this.refresh()
    },
    $route: {
      handler(to) {
        if (to.query && to.query.action === 'new') {
          this.showCreateDialog = true
          this.$router.replace({ path: '/projects', query: {} })
        }
      },
      immediate: true,
    },
  },
  async created() {
    await this.refresh()
  },
  methods: {
    onCreateDialogOpened() {
      this.dialogPendingFiles = []
      if (this.$refs.dialogFolderInput) this.$refs.dialogFolderInput.value = ''
    },
    onDialogFolderChange(e) {
      const fl = e.target.files
      e.target.value = ''
      if (!fl || !fl.length) return
      const out = []
      for (let i = 0; i < fl.length; i++) {
        const f = fl[i]
        const rel = f.webkitRelativePath || f.name
        if (rel) out.push({ file: f, path: rel })
      }
      this.dialogPendingFiles = out
    },
    async refresh() {
      this.loading = true
      try {
        const r = await fetch('/api/projects')
        this.projects = r.ok ? await r.json() : []
        if (typeof this.reloadProjects === 'function') await this.reloadProjects()
      } catch (e) {
        console.error(e)
        this.projects = []
      } finally {
        this.loading = false
      }
    },
    formatPendingSize() {
      const n = this.pendingFiles.reduce((s, x) => s + (x.file && x.file.size ? x.file.size : 0), 0)
      if (n < 1024) return n + ' B'
      if (n < 1024 * 1024) return (n / 1024).toFixed(1) + ' KB'
      return (n / (1024 * 1024)).toFixed(1) + ' MB'
    },
    clearPending() {
      this.pendingFiles = []
      if (this.$refs.folderInput) this.$refs.folderInput.value = ''
    },
    onFolderInputChange(e) {
      this.collectInputFiles(e.target.files)
      e.target.value = ''
    },
    collectInputFiles(fileList) {
      if (!fileList || !fileList.length) return
      const out = []
      for (let i = 0; i < fileList.length; i++) {
        const f = fileList[i]
        const rel = f.webkitRelativePath || f.name
        if (rel) out.push({ file: f, path: rel })
      }
      this.pendingFiles = out
    },
    onDragLeave(e) {
      if (!e.currentTarget.contains(e.relatedTarget)) this.dropActive = false
    },
    async onDropFolder(e) {
      this.dropActive = false
      const dt = e.dataTransfer
      if (!dt || !dt.items || !dt.items.length) return
      const collected = []
      for (let i = 0; i < dt.items.length; i++) {
        const item = dt.items[i]
        const entry = item.webkitGetAsEntry && item.webkitGetAsEntry()
        if (entry) await this._walkFileEntry(entry, '', collected)
      }
      if (!collected.length) {
        msg.warning('未识别到文件（请拖入文件夹，或改用「选择文件夹」）')
        return
      }
      this.pendingFiles = collected
    },
    async _walkFileEntry(entry, pathPrefix, out) {
      if (entry.isFile) {
        const file = await new Promise((resolve, reject) => {
          entry.file(resolve, reject)
        })
        out.push({ file, path: pathPrefix + file.name })
        return
      }
      if (entry.isDirectory) {
        const reader = entry.createReader()
        const prefix = pathPrefix + entry.name + '/'
        let batch
        do {
          batch = await new Promise((resolve, reject) => {
            reader.readEntries(resolve, reject)
          })
          for (const e of batch) await this._walkFileEntry(e, prefix, out)
        } while (batch.length > 0)
      }
    },
    uploadToCurrentProject() {
      const pid = this.projectState.currentProjectId
      if (pid) this.uploadToProjectId(pid)
    },
    async uploadToProjectId(projectId) {
      if (!this.pendingFiles.length) {
        msg.warning('请先选择或拖入文件夹')
        return
      }
      this.creating = true
      try {
        const fd = new FormData()
        for (const { file, path } of this.pendingFiles) {
          fd.append('files', file, path.replace(/\\/g, '/'))
        }
        const r = await fetch('/api/projects/' + projectId + '/upload-dataset', {
          method: 'POST',
          body: fd,
        })
        if (!r.ok) {
          msg.error(await parseApiError(r))
          return
        }
        const data = await r.json()
        msg.success('已写入 ' + data.written + ' 个文件' + (data.skipped ? '（跳过 ' + data.skipped + '）' : ''))
        if (data.errors && data.errors.length) console.warn(data.errors)
        this.clearPending()
        await this.refresh()
      } catch (e) {
        msg.error('上传失败')
      } finally {
        this.creating = false
      }
    },
    async createProject() {
      const name = (this.newName || '').trim()
      if (!name) {
        msg.warning('请输入项目名称')
        return
      }
      this.creating = true
      try {
        const r = await fetch('/api/projects', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name, task_type: 'detection' }),
        })
        if (!r.ok) {
          msg.error(await parseApiError(r))
          return
        }
        const proj = await r.json()
        this.newName = ''
        this.showCreateDialog = false
        this.dialogPendingFiles = []
        msg.success('项目已创建')
        this.setCurrentProject(proj.id)
        await this.refresh()
      } catch (e) {
        msg.error('创建失败')
      } finally {
        this.creating = false
      }
    },
    async createProjectWithUpload() {
      const name = (this.newName || '').trim()
      if (!name) {
        msg.warning('请输入项目名称')
        return
      }
      if (!this.dialogPendingFiles.length) {
        msg.warning('请先选择文件夹')
        return
      }
      this.creating = true
      try {
        const r = await fetch('/api/projects', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name, task_type: 'detection' }),
        })
        if (!r.ok) {
          msg.error(await parseApiError(r))
          return
        }
        const proj = await r.json()
        this.newName = ''
        const fd = new FormData()
        for (const { file, path } of this.dialogPendingFiles) {
          fd.append('files', file, path.replace(/\\/g, '/'))
        }
        const up = await fetch('/api/projects/' + proj.id + '/upload-dataset', {
          method: 'POST',
          body: fd,
        })
        if (!up.ok) {
          msg.error(await parseApiError(up))
          this.showCreateDialog = false
          this.setCurrentProject(proj.id)
          await this.refresh()
          return
        }
        const data = await up.json()
        msg.success('项目已创建，已写入 ' + data.written + ' 个文件')
        this.dialogPendingFiles = []
        this.showCreateDialog = false
        this.setCurrentProject(proj.id)
        await this.refresh()
      } catch (e) {
        msg.error('创建或上传失败')
      } finally {
        this.creating = false
      }
    },
    async scanClasses() {
      const pid = this.projectState.currentProjectId
      if (!pid) return
      this.scanningId = pid
      this.lastScanText = ''
      this.lastScanClasses = []
      try {
        const r = await fetch('/api/projects/' + pid + '/scan-classes', { method: 'POST' })
        if (!r.ok) {
          msg.error(await parseApiError(r))
          return
        }
        const data = await r.json()
        const classes = data.classes || []
        this.lastScanClasses = classes
        this.lastScanText = classes.length
          ? classes.map((c) => c.name + '（' + c.count + '）').join(' · ')
          : '未发现矩形标注类别'
        msg.success('扫描完成：' + classes.length + ' 个类别')
      } catch (e) {
        msg.error('扫描失败')
      } finally {
        this.scanningId = null
      }
    },
    async applyClasses() {
      const pid = this.projectState.currentProjectId
      if (!pid) return
      try {
        const r = await fetch('/api/projects/' + pid + '/apply-scanned-classes', { method: 'POST' })
        if (!r.ok) {
          msg.error(await parseApiError(r))
          return
        }
        msg.success('已写入 class_names')
        await this.refresh()
      } catch (e) {
        msg.error('写入失败')
      }
    },
    async importFromHuggingface() {
      const pid = this.projectState.currentProjectId
      if (!pid) return
      const url = (this.hfUrl || '').trim()
      if (!url) {
        msg.warning('请填写 Hugging Face 数据集链接或 org/name')
        return
      }
      this.hfImporting = true
      this.hfLastSummary = ''
      try {
        const r = await fetch('/api/projects/' + pid + '/import/huggingface', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            url_or_id: url,
            split_mode: this.hfSplitMode,
            max_samples: this.hfMaxSamples,
            adapter: 'auto',
            trust_remote_code: this.hfTrustRemoteCode,
          }),
        })
        if (!r.ok) {
          msg.error(await parseApiError(r))
          return
        }
        const data = await r.json()
        const w = (data.warnings || []).join('；')
        this.hfLastSummary =
          '已写入图像 ' +
          (data.written_images ?? 0) +
          '，JSON ' +
          (data.written_json ?? 0) +
          (w ? '。' + w : '') +
          (data.suggested_class_names && data.suggested_class_names.length
            ? ' 建议类别：' + data.suggested_class_names.join('、')
            : '')
        msg.success('HF 导入完成')
        await this.refresh()
      } catch (e) {
        msg.error('导入失败')
      } finally {
        this.hfImporting = false
      }
    },
    async runSplit() {
      const pid = this.projectState.currentProjectId
      if (!pid) return
      this.splittingId = pid
      this.lastSplitSummary = ''
      try {
        const r = await fetch('/api/projects/' + pid + '/split', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({}),
        })
        if (!r.ok) {
          msg.error(await parseApiError(r))
          return
        }
        const data = await r.json()
        const c = data.counts || {}
        this.lastSplitSummary =
          '已生成划分：train ' + (c.train ?? 0) + ' · val ' + (c.val ?? 0) + ' · test ' + (c.test ?? 0)
        msg.success('划分完成')
        await this.refresh()
      } catch (e) {
        msg.error('划分失败')
      } finally {
        this.splittingId = null
      }
    },
  },
}
