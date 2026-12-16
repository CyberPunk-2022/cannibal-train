/**
 * 模型对比页：选择多个已完成任务，表格 + 雷达图对比。
 */
const ModelCompare = {
  components: {},
  template: `
    <div>
      <h2 style="font-size:20px;font-weight:600;margin-bottom:20px;">模型对比</h2>

      <p v-if="projectState.currentProjectId" style="font-size:13px;color:#909399;margin-bottom:12px;">
        当前项目下的已完成任务；切换左侧项目可对比其他项目。
      </p>
      <el-card shadow="never" style="margin-bottom:20px;">
        <el-select v-model="selected" multiple placeholder="选择要对比的任务" style="width:100%;" filterable>
          <el-option v-for="t in completedTasks" :key="t.id" :label="t.name" :value="t.id" />
        </el-select>
        <el-button type="primary" style="margin-top:12px;" @click="loadComparison" :loading="loading"
                   :disabled="selected.length < 1">
          加载对比
        </el-button>
      </el-card>

      <div v-if="compareData.length">
        <el-alert v-if="differentSplits" title="测试集划分不一致或缺少历史清单，指标不宜直接比较。"
                  type="warning" :closable="false" style="margin-bottom:12px;" />
        <!-- 汇总表格 -->
        <el-card shadow="never" style="margin-bottom:20px;">
          <template #header><span style="font-weight:600;">指标对比</span></template>
          <el-table :data="compareData" border stripe>
            <el-table-column prop="name" label="任务名" min-width="160" />
            <el-table-column prop="mAP" label="mAP" width="100" />
            <el-table-column prop="AP50" label="AP50" width="100" />
            <el-table-column prop="AP75" label="AP75" width="100" />
            <el-table-column prop="precision" label="Precision" width="100" />
            <el-table-column prop="recall" label="Recall" width="100" />
            <el-table-column prop="epochs" label="Epochs" width="80" />
          </el-table>
        </el-card>

        <!-- Loss 对比曲线 -->
        <div class="charts-row" v-if="lossChartSeries.length">
          <div class="chart-box">
            <metrics-chart
              title="Train Loss 对比"
              :x-data="maxEpochs"
              :series="trainLossSeries"
              y-axis-name="Loss"
            />
          </div>
          <div class="chart-box">
            <metrics-chart
              title="Val Loss 对比"
              :x-data="maxEpochs"
              :series="valLossSeries"
              y-axis-name="Loss"
            />
          </div>
        </div>

        <!-- 雷达图 -->
        <el-card shadow="never" v-if="radarReady" style="margin-top:20px;">
          <template #header><span style="font-weight:600;">各类别 AP50 雷达图</span></template>
          <div ref="radarEl" class="compare-chart"></div>
        </el-card>
      </div>

      <div v-else-if="!loading && !projectState.currentProjectId" class="empty-state">
        <el-empty description="请先在左侧选择一个项目" />
      </div>
      <div v-else-if="!loading && !completedTasks.length" class="empty-state">
        <el-empty description="当前项目下暂无已完成的任务" />
      </div>
    </div>
  `,
  inject: ['projectState'],
  data() {
    return {
      tasks: [],
      selected: [],
      compareData: [],
      metricsMap: {},
      loading: false,
      radarChart: null,
      radarReady: false,
    }
  },
  computed: {
    differentSplits() {
      if (this.compareData.length < 2) return false
      const splits = this.compareData.map(row => row.testHash)
      return splits.some(hash => !hash) || new Set(splits).size > 1
    },
    completedTasks() {
      return this.tasks.filter(t => ['completed', 'stopped'].includes(t.status))
    },
    lossChartSeries() {
      return Object.keys(this.metricsMap).length > 0 ? [1] : []
    },
    maxEpochs() {
      let max = 0
      for (const ms of Object.values(this.metricsMap)) {
        if (ms.length > max) max = ms.length
      }
      return Array.from({ length: max }, (_, i) => i + 1)
    },
    trainLossSeries() {
      return this.selected.map(id => {
        const t = this.tasks.find(x => x.id === id)
        return { name: t?.name || id, data: (this.metricsMap[id] || []).map(m => m.train_loss) }
      })
    },
    valLossSeries() {
      return this.selected.map(id => {
        const t = this.tasks.find(x => x.id === id)
        return { name: t?.name || id, data: (this.metricsMap[id] || []).map(m => m.val_loss) }
      })
    },
  },
  created() {
    this.loadTasks()
    this.$watch(
      () => this.projectState.currentProjectId,
      () => {
        this.selected = []
        this.compareData = []
        this.metricsMap = {}
        this.loadTasks()
      }
    )
  },
  beforeUnmount() {
    if (this.radarChart) this.radarChart.dispose()
  },
  methods: {
    async loadTasks() {
      const pid = this.projectState.currentProjectId
      if (!pid) {
        this.tasks = []
        return
      }
      try {
        const resp = await fetch('/api/tasks?project_id=' + encodeURIComponent(pid))
        this.tasks = resp.ok ? await resp.json() : []
      } catch (e) {
        this.tasks = []
      }
    },
    async loadComparison() {
      this.loading = true
      this.compareData = []
      this.metricsMap = {}
      this.radarReady = false

      try {
        const allClassAps = []

        for (const id of this.selected) {
          const task = this.tasks.find(t => t.id === id)
          if (!task) continue

          const [metricsResp, evalResp] = await Promise.all([
            fetch('/api/metrics/' + id),
            fetch('/api/tasks/' + id + '/eval?split=test&refresh=0').catch(() => null),
          ])
          const metrics = metricsResp.ok ? await metricsResp.json() : []
          this.metricsMap[id] = metrics

          let evalMetrics = null
          if (evalResp && evalResp.ok) {
            const d = await evalResp.json()
            evalMetrics = d.metrics || null
          }
          evalMetrics = evalMetrics || {}

          this.compareData.push({
            name: task.name,
            testHash: task.config?.split_hashes?.test,
            mAP: evalMetrics.mAP?.toFixed(4) ?? '--',
            AP50: evalMetrics.AP50?.toFixed(4) ?? '--',
            AP75: evalMetrics.AP75?.toFixed(4) ?? '--',
            precision: evalMetrics.precision?.toFixed(4) ?? '--',
            recall: evalMetrics.recall?.toFixed(4) ?? '--',
            epochs: task.current_epoch || task.total_epochs,
          })

          const perClassForRadar = this._perClassToObject(evalMetrics.per_class)
          if (perClassForRadar && Object.keys(perClassForRadar).length) {
            allClassAps.push({ name: task.name, per_class: perClassForRadar })
          }
        }

        if (allClassAps.length) {
          this.radarReady = true
          this.$nextTick(() => this.drawRadar(allClassAps))
        }
      } catch (e) {
        console.error(e)
      } finally {
        this.loading = false
      }
    },
    _perClassToObject(perClass) {
      if (!perClass || !Array.isArray(perClass)) return null
      const obj = {}
      for (const c of perClass) {
        const name = c.class
        if (!name || c.num_gt === 0) continue
        obj[name] = { AP50: c['AP0.5'] ?? c.AP50 ?? 0, 'AP0.5': c['AP0.5'] ?? c.AP50 ?? 0, 'AP0.75': c['AP0.75'] ?? c.AP75 ?? 0 }
      }
      return Object.keys(obj).length ? obj : null
    },
    drawRadar(data) {
      if (!this.$refs.radarEl) return
      if (this.radarChart) this.radarChart.dispose()
      const isDark = document.documentElement.classList.contains('dark')
      // 不用 ECharts 内置 dark 主题（会铺紫/蓝底色）；与 MetricsChart 一致用透明底 + 自配文字/网格色，贴合卡片背景
      this.radarChart = echarts.init(this.$refs.radarEl)
      const text = isDark ? '#e5eaf3' : '#303133'
      const axisName = isDark ? '#a3a6ad' : '#909399'
      const line = isDark ? '#414243' : '#e4e7ed'
      const band = isDark
        ? ['rgba(255,255,255,0.03)', 'rgba(255,255,255,0.06)']
        : ['rgba(0,0,0,0.02)', 'rgba(0,0,0,0.04)']

      const classNames = Object.keys(data[0].per_class)
      const indicator = classNames.map(c => ({ name: c, max: 1 }))
      const seriesData = data.map(d => ({
        name: d.name,
        value: classNames.map(c => d.per_class[c]?.AP50 ?? 0),
      }))

      this.radarChart.setOption({
        backgroundColor: 'transparent',
        textStyle: { color: text },
        tooltip: { trigger: 'item' },
        legend: { bottom: 0, textStyle: { color: text } },
        radar: {
          indicator,
          radius: '65%',
          axisName: { color: axisName },
          axisLine: { lineStyle: { color: line } },
          splitLine: { lineStyle: { color: line } },
          splitArea: { show: true, areaStyle: { color: band } },
        },
        series: [{ type: 'radar', data: seriesData }],
      })
    },
  }
}
