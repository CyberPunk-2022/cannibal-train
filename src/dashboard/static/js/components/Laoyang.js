/** 老杨的桌宠。Each cell is one pixel in the original sprite. */
const YangSprite = (() => {
  const colors = {
    x: '#172849', n: '#203477', b: '#2958c9', a: '#388cf6', c: '#62ccff',
    h: '#bcf5ff', w: '#f9fdff', p: '#ffc9a7', f: '#ffe4bf', r: '#fb9189',
    d: '#45517e', s: '#8194b8', y: '#ffc447',
  }
  const pixels = (lines, dx, dy) => lines.flatMap((row, i) => [...row].flatMap((key, j) =>
    colors[key] ? [{ x: j + dx, y: i + dy, fill: colors[key] }] : []))
  const head = pixels([
    '.........xxx............',
    '........xccax..xxx......',
    '........xabaxxxcax......',
    '.....xxxxbaaacaaaxx.....',
    '...xxacccccccaaaaabxx...',
    '..xachhhhcccaaccccabax..',
    '..xccccccaacaaachccabx..',
    '.xacaaacaaaabaaacaabbax.',
    '.xaabacaaabaabbbaaabbbx.',
    'xabbaaaaabbabxpbbabaabx.',
    'xxbbbaabbxpbbxfpxbbabbxx',
    '.xnbbabxpfxbxfffpxbbbnx.',
    '.xnnbbxfffxfffffffbbnnx.',
    '..xnbxffxxffffxxfffbbx..',
    '..xppxffxxffffxxfffxpx..',
    '..xfpxffxxffffxxfffxfx..',
    '...xxfrrffffffffrrfxx...',
    '....xpfffffxxfffffpx....',
    '.....xxpffffffffpxx.....',
    '.......xxxppppxxx.......',
  ], 4, 0)
  const body = pixels([
    '.....xxbbbbbbxx.....',
    '....xabxccppcxax....',
    '...xaabxbcwwcbxbx...',
    '...xbabwybwwbyxbx...',
    '...xbbbwabwwbaxbxx..',
    '...xnbbxabwwbaxbbx..',
    '...xppxnabwwbaxppx..',
    '....xxnbbbwwbbnxx...',
    '......xxxxxxxx......',
    '......xddxxddx......',
    '.....xnnsxxsnnx.....',
    '.....xwwwxxwwwx.....',
    '.....xxxxxxxxxx.....',
  ], 6, 18)
  const sleeve = body.filter(p => p.x >= 21 && p.y >= 22)
  const jacket = body.filter(p => !sleeve.includes(p))
  const wave = pixels(['...x.x.', '..xfxfx', '.xxfffx', 'xppffpx', '.xpppx.', '.xbbbx.', '.xabax.', 'xxbbbx.', 'axbxx..', 'bxx....'], 23, 13)
  return {
    data: () => ({ head, body:jacket, sleeve, wave }),
    template: `<svg viewBox="0 0 32 32" shape-rendering="crispEdges" aria-hidden="true" class="ly-sprite">
        <g><rect v-for="(p,i) in body" :key="i" v-bind="p" width="1" height="1"/></g>
        <g class="ly-sleeve"><rect v-for="(p,i) in sleeve" :key="i" v-bind="p" width="1" height="1"/></g>
        <g class="ly-head">
          <rect v-for="(p,i) in head" :key="i" v-bind="p" width="1" height="1"/>
          <path fill="#ffe4bf" class="ly-blink" d="M11 13h2v2h-2z M17 13h2v2h-2z"/>
          <path fill="#fff" d="M11 13h1v1h-1z M17 13h1v1h-1z" class="ly-shine"/>
        </g>
        <g class="ly-wave"><rect v-for="(p,i) in wave" :key="i" v-bind="p" width="1" height="1"/></g>
      </svg>`,
  }
})()

// Never render model-supplied HTML or load remote images.
const YangMarkdown = (() => {
  if (!window.markdownit) return {props:['text'], template:'<div class="ly-text">{{ text }}</div>'}
  const md = window.markdownit({ html:false, breaks:true, linkify:false })
  md.validateLink = url => /^https?:\/\//i.test(url)
  md.renderer.rules.image = (tokens, i) => md.utils.escapeHtml(tokens[i].content || '图片')
  md.renderer.rules.link_open = (tokens, i, options, env, self) => {
    tokens[i].attrSet('target', '_blank')
    tokens[i].attrSet('rel', 'noreferrer noopener')
    return self.renderToken(tokens, i, options)
  }
  return {
    props: ['text'],
    computed: { rendered() { return md.render(this.text || '') } },
    template: '<div class="ly-md" v-html="rendered"></div>',
  }
})()

const Laoyang = {
  inject: ['projectState'],
  components: { YangSprite, YangMarkdown },
  template: `
    <div class="ly-root" @keydown.esc="close">
      <button v-if="!opened" ref="pet" class="ly-pet" type="button" @click="open"
              aria-label="问问老杨" aria-haspopup="dialog" :class="{'ly-busy':progress}">
        <span class="ly-hint">问问老杨</span>
        <span class="ly-ground"></span><yang-sprite></yang-sprite>
        <svg class="ly-star" viewBox="0 0 14 14" aria-hidden="true">
          <path fill="#efa621" d="M6 0h2v4h2v2h4v2h-4v2H8v4H6v-4H4V8H0V6h4V4h2z"/>
          <path fill="#ffe780" d="M6 4h2v6H6zM4 6h6v2H4z"/>
        </svg>
        <span v-if="unread" class="ly-unread"></span>
      </button>
      <section v-else role="dialog" aria-labelledby="ly-title" class="ly-panel">
        <header class="ly-header">
          <div class="ly-avatar"><yang-sprite></yang-sprite></div>
          <div class="ly-heading"><strong id="ly-title">老杨</strong>
            <span><i :class="{online:configured && !offline}"></i>{{ offline ? '服务未连接' : progress || (configured ? '实验助手' : '待连接模型') }} · {{ projectName }}</span>
          </div>
          <button type="button" class="ly-icon" aria-label="新对话" title="新对话" :disabled="!!progress || offline" @click="newChat">
            <svg viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg></button>
          <button type="button" class="ly-icon" aria-label="模型设置" title="模型设置" @click="toggleSettings">
            <svg viewBox="0 0 24 24"><path d="M4 7h5m4 0h7M4 17h8m4 0h4"/><circle cx="11" cy="7" r="2.3"/><circle cx="14" cy="17" r="2.3"/></svg></button>
          <button type="button" class="ly-icon" aria-label="收起对话" title="收起" @click="close">
            <svg viewBox="0 0 24 24"><path d="M5 9l7 7 7-7"/></svg></button>
        </header>
        <div class="ly-flow" ref="flow" aria-live="polite">
          <div v-if="!events.length" class="ly-intro">
            <yang-sprite></yang-sprite>
            <h3>你好，我是老杨！</h3>
            <p>一起看看实验结果，聊聊下一轮怎么训。</p>
            <div class="ly-prompts">
              <button v-for="(item,i) in prompts" :key="item" @click="choose(item)">
                <svg viewBox="0 0 24 24" v-if="!i"><path d="M3 19h18M5 15l5-6 4 3 5-7M15 5h4v4"/></svg>
                <svg viewBox="0 0 24 24" v-else-if="i===1"><path d="M9 3h6m-5 0v7L4 19q0 2 2 2h12q2 0 2-2l-6-9V3M8 14h8"/></svg>
                <svg viewBox="0 0 24 24" v-else><path d="M10 4l10 8-10 8zM5 4v16"/></svg>
                {{ item }}<span>↗</span>
              </button>
            </div>
          </div>
          <div v-for="e in events" :key="e.id" class="ly-row" :class="'ly-'+e.role">
            <template v-if="e.role==='action'">
              <strong>{{ labels[e.status] }}</strong><pre>{{ e.content }}</pre>
              <div v-if="e.status==='waiting'" class="ly-decisions">
                <button @click="decide(e,false)">拒绝</button>
                <button class="ly-primary" @click="decide(e,true)">确认执行</button>
              </div>
            </template>
            <template v-else-if="e.role==='assistant'"><b>老杨</b><yang-markdown :text="e.content" /></template>
            <div v-else class="ly-text">{{ e.content }}</div>
          </div>
          <div v-if="live && progress && events.at(-1)?.role!=='assistant'" class="ly-row ly-assistant ly-live">
            <b>老杨</b><yang-markdown :text="live" />
          </div>
          <div class="ly-thinking" v-if="progress && !live"><i></i><i></i><i></i>{{ progress }}</div>
        </div>
        <div v-if="problem" class="ly-problem" role="alert">{{ problem }}</div>
        <div class="ly-setup" v-if="settings && !offline">
          <label for="ly-key">DeepSeek API Key · {{ model }}</label>
          <form @submit.prevent="saveKey">
            <input ref="key" id="ly-key" type="password" autocomplete="off" v-model="secret" placeholder="输入专用 Key" required>
            <button class="ly-primary" type="submit" :disabled="!secret.trim() || !!progress">保存</button>
          </form>
          <small>仅保存在助手进程内存中。对话和调用的资料会发送给模型。
            <button class="ly-link" v-if="configured" @click="clearKey">断开</button></small>
        </div>
        <div class="ly-setup" v-if="offline">
          <span>请启动独立助手服务。</span>
          <a class="ly-link" :href="assistantUrl" v-if="alternate && assistantUrl">打开助手入口</a>
          <button class="ly-link" @click="refresh">重新连接</button>
        </div>
        <div class="ly-composer">
          <textarea rows="2" ref="draft" v-model="draft" maxlength="12000" aria-label="给老杨发消息"
                    placeholder="问问老杨…" @keydown.enter="enter"></textarea>
          <div class="ly-bar"><small>{{ taskId ? '当前任务 · '+taskId : '当前项目 · '+projectName }}</small>
            <button class="ly-send" type="button" v-if="progress" @click="post('stop')" aria-label="停止回复"><svg viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" fill="currentColor" rx="2"/></svg></button>
            <button class="ly-send" type="button" v-else @click="send" :disabled="!draft.trim() || pending || offline" aria-label="发送消息">
              <svg viewBox="0 0 24 24"><path d="M12 19V5m-7 7 7-7 7 7"/></svg>
            </button>
          </div>
        </div>
      </section>
    </div>`,
  data: () => ({
    opened: false, configured: false, offline: false, alternate: false, settings: false,
    progress: '', pending: false, draft: '', secret: '', events: [], model: '', problem: '',
    unread: false, timer: null, generation: 0, live: '',
    prompts: ['最近几次实验，哪个模型表现最好？', '下一轮消融实验该怎么设计？', '帮我规划一个新的训练任务'],
    labels: { waiting: '等你确认', approved: '已确认', running: '执行中', done: '已执行',
              rejected: '已拒绝', expired: '已过期', failed: '执行失败', interrupted: '已中断，请核对结果' },
  }),
  computed: {
    pid() { return this.projectState.currentProjectId || 'default' },
    projectName() { return this.projectState.projects.find(p => p.id === this.pid)?.name || '当前项目' },
    taskId() { return this.$route.params.id || '' },
    assistantUrl() { return location.port === '8003' ? '' : location.protocol + '//' + location.hostname + ':8003/' },
  },
  watch: {
    pid() {
      this.stopStream()
      this.generation++
      this.events = []
      this.draft = this.secret = this.progress = this.problem = ''
      this.settings = this.pending = this.unread = false
      clearTimeout(this.timer)
      if (this.opened) this.refresh()
    },
  },
  beforeUnmount() { this.stopStream(); clearTimeout(this.timer) },
  methods: {
    stopStream() {
      this._source?.close()
      this._source = null
      this.live = ''
    },
    startStream() {
      if (this._source || !window.EventSource) return
      const source = this._source = new EventSource('/laoyang/'+this.pid+'/stream')
      source.onmessage = ({data}) => {
        if (this._source !== source) return
        const {reset,text} = JSON.parse(data)
        const el = this.$refs.flow
        const pinned = !el || el.scrollHeight - el.clientHeight - el.scrollTop < 72
        this.live = reset ? text : this.live + text
        if (pinned) this.scroll()
      }
      source.addEventListener('done', () => {
        source.close()
        if (this._source === source) {
          this._source = null
          this.refresh()
        }
      })
    },
    async open() {
      this.opened = true
      this.unread = false
      await this.refresh()
      this.scroll()
      this.$refs.draft?.focus()
    },
    close() {
      this.opened = this.settings = false
      this.secret = ''
      this.$nextTick(() => this.$refs.pet?.focus({preventScroll:true}))
    },
    scroll() { this.$nextTick(() => { const el = this.$refs.flow; if (el) el.scrollTop = el.scrollHeight }) },
    toggleSettings() {
      this.settings = !this.settings
      this.secret = ''
      if (this.settings) this.$nextTick(() => this.$refs.key?.focus())
    },
    choose(text) { this.draft = text; this.$refs.draft.focus() },
    enter(e) { if (!e.isComposing && !e.shiftKey && e.keyCode !== 229) { e.preventDefault(); this.send() } },
    async send() {
      if (!this.draft.trim() || this.pending || this.progress || this.offline) return
      if (!this.configured) {
        if (!this.settings) this.toggleSettings()
        this.$refs.key?.focus()
        return
      }
      const text = this.draft
      if (await this.post('send', {text, task_id:this.taskId}) && this.draft === text) this.draft = ''
    },
    async saveKey() {
      const value = this.secret.trim()
      this.secret = ''
      if (await this.post('key', {key:value})) { this.settings = false; this.$refs.draft?.focus() }
    },
    clearKey() { this.secret = ''; this.saveKey() },
    async newChat() { if (await this.post('new')) { this.draft = ''; this.settings = false } },
    decide(e, approve) { this.post('action/'+e.id, {approve}) },
    refresh() { return this.post('') },
    async post(action, body) {
      if (this.pending) return false
      const gen = ++this.generation
      clearTimeout(this.timer)
      const prev = this.events.at(-1)
      if (action) this.pending = true
      try {
        const url = '/laoyang/'+(action === 'key' ? 'key' : this.pid+(action ? '/'+action : ''))
        const res = await fetch(url, action ? {method:'POST',headers:{'Content-Type':'application/json','X-Laoyang':'1'},body:JSON.stringify(body || {})} : {})
        if (gen !== this.generation) return false
        const data = await res.json().catch(() => ({}))
        if (gen !== this.generation) return false
        if (!res.ok) {
          this.alternate = res.status === 404
          throw new Error(typeof data.detail === 'string' && !this.alternate ? data.detail : '助手服务暂不可用')
        }
        this.offline = false
        this.problem = ''
        this.configured = data.configured
        if (action === 'key') return true
        this.events = data.events
        this.model = data.model
        this.progress = data.progress
        if (this.progress && this.events.at(-1)?.role !== 'assistant') this.startStream()
        else this.stopStream()
        if (prev?.id !== data.events.at(-1)?.id || prev?.status !== data.events.at(-1)?.status) {
          this.scroll()
          if (!this.opened) this.unread = true
        }
        return true
      } catch (e) {
        if (gen === this.generation) { this.offline = !action; this.problem = e.message }
        return false
      } finally {
        if (gen === this.generation) {
          this.pending = false
          if (this.progress || (this.opened && this.offline && !this.alternate)) {
            this.timer = setTimeout(() => this.refresh(), this.offline ? 3500 : 800)
          }
        }
      }
    },
  },
}
