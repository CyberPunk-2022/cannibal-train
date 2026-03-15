/**
 * 日志查看器组件：终端风格显示训练日志，自动滚到底部。
 */
const LogViewer = {
  props: {
    lines: { type: Array, default: () => [] },
  },
  template: `
    <div class="log-viewer" ref="logEl">
      <div v-for="(line, i) in lines" :key="i" style="white-space:pre-wrap;">{{ line }}</div>
      <div v-if="!lines.length" style="color:#666;">暂无日志</div>
    </div>
  `,
  watch: {
    lines() { this.$nextTick(() => this.scrollToBottom()) },
  },
  methods: {
    scrollToBottom() {
      const el = this.$refs.logEl
      if (el) el.scrollTop = el.scrollHeight
    }
  }
}
