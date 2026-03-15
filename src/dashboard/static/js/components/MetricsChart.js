/**
 * ECharts 曲线组件：展示 loss / mAP 等折线图，支持动态追加数据。
 */
const MetricsChart = {
  props: {
    title: { type: String, default: '' },
    series: { type: Array, default: () => [] },
    xData: { type: Array, default: () => [] },
    yAxisName: { type: String, default: '' },
  },
  template: `<div ref="chartEl" class="chart-container"></div>`,
  data() {
    return { chart: null }
  },
  mounted() {
    this.initChart()
    this.updateChart()
    window.addEventListener('resize', this.handleResize)
    this._themeObserver = new MutationObserver(() => this.reinitChart())
    this._themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] })
  },
  beforeUnmount() {
    window.removeEventListener('resize', this.handleResize)
    if (this._themeObserver) this._themeObserver.disconnect()
    if (this.chart) this.chart.dispose()
  },
  watch: {
    series: { handler() { this.updateChart() }, deep: true },
    xData: { handler() { this.updateChart() }, deep: true },
  },
  methods: {
    isDark() {
      return document.documentElement.classList.contains('dark')
    },
    initChart() {
      if (this.chart) this.chart.dispose()
      this.chart = echarts.init(this.$refs.chartEl, this.isDark() ? 'dark' : null)
    },
    reinitChart() {
      this.initChart()
      this.updateChart()
    },
    handleResize() {
      if (this.chart) this.chart.resize()
    },
    updateChart() {
      if (!this.chart) return
      const seriesData = this.series.map(s => ({
        name: s.name,
        type: 'line',
        smooth: true,
        symbol: 'circle',
        symbolSize: 4,
        data: s.data,
        lineStyle: { width: 2 },
      }))
      this.chart.setOption({
        backgroundColor: 'transparent',
        title: { text: this.title, left: 'center', textStyle: { fontSize: 14, fontWeight: 500 } },
        tooltip: { trigger: 'axis' },
        legend: { bottom: 0, textStyle: { fontSize: 12 } },
        grid: { top: 40, right: 20, bottom: 40, left: 50 },
        xAxis: { type: 'category', data: this.xData, name: 'Epoch' },
        yAxis: { type: 'value', name: this.yAxisName, splitLine: { lineStyle: { type: 'dashed' } } },
        series: seriesData,
      }, true)
    }
  }
}
