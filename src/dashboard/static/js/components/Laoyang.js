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

// Keep the preferred rectangle separate from the visible one. Temporarily
// shrinking the browser or opening a phone keyboard must not overwrite it.
const YangWindow = (() => {
  const key = 'cannibal-train.laoyang.window.v1'
  const clamp = (n, min, max) => Math.min(max, Math.max(min, n))
  function viewport() {
    const v = window.visualViewport
    return { x: v?.offsetLeft || 0, y: v?.offsetTop || 0,
      w: v?.width || window.innerWidth, h: v?.height || window.innerHeight }
  }
  function fit(view, preferred, maximized = false) {
    const { x, y, w, h } = view
    const narrow = w <= 560
    const maxW = Math.max(1, w - 20), maxH = Math.max(1, h - 20)
    if (maximized) return { x:x+10, y:y+10, w:maxW, h:maxH }
    const width = clamp(preferred?.w ?? (narrow ? maxW : 405), 320, maxW)
    const height = clamp(preferred?.h ?? (narrow ? 660 : Math.min(635, h-52)), 360, maxH)
    return {
      x:clamp(preferred?.x ?? x+w-width-(narrow ? 10 : 24), x+10, x+w-width-10),
      y:clamp(preferred?.y ?? y+h-height-(narrow ? 10 : 20), y+10, y+h-height-10),
      w:width, h:height,
    }
  }
  function adjust(view, box, edge, dx, dy) {
    if (!edge) return fit(view, { ...box, x:box.x+dx, y:box.y+dy })
    // The opposite edge stays anchored even at the minimum size.
    let { x, y, w, h } = box
    const right = x+w, bottom = y+h
    if (edge.includes('w')) x = clamp(x+dx, view.x+10, right-Math.min(320,w))
    if (edge.includes('n')) y = clamp(y+dy, view.y+10, bottom-Math.min(360,h))
    w = edge.includes('e') ? clamp(w+dx,320,view.x+view.w-x-10) : right-x
    h = edge.includes('s') ? clamp(h+dy,360,view.y+view.h-y-10) : bottom-y
    return fit(view, {x,y,w,h})
  }
  function read() {
    try {
      const saved = JSON.parse(localStorage.getItem(key))
      const r = saved?.rect
      if (r == null || [r.x,r.y,r.w,r.h].every(Number.isFinite)) return saved
    } catch {}
  }
  return {
    data() {
      const saved = read()
      return { view:viewport(), preferred:saved?.rect || null, maximized:saved?.maximized === true,
        gesture:null, edges:['n','e','s','w','nw','ne','sw','se'] }
    },
    computed: {
      windowRect() { return fit(this.view, this.preferred, this.maximized) },
      windowStyle() {
        if (!this.opened) return null
        const { x,y,w,h } = this.windowRect
        return { left:x+'px', top:y+'px', width:w+'px', height:h+'px', right:'auto', bottom:'auto' }
      },
    },
    mounted() {
      window.addEventListener('resize', this.fitViewport)
      window.visualViewport?.addEventListener('resize', this.fitViewport)
      window.visualViewport?.addEventListener('scroll', this.fitViewport)
    },
    beforeUnmount() {
      window.removeEventListener('resize', this.fitViewport)
      window.visualViewport?.removeEventListener('resize', this.fitViewport)
      window.visualViewport?.removeEventListener('scroll', this.fitViewport)
    },
    watch: {
      windowRect(box, prev) {
        if (prev.w === box.w && prev.h === box.h) return
        const el = this.$refs.flow
        if (el && this.events.length && el.scrollHeight - el.scrollTop - el.clientHeight < 48) this.scroll()
      },
    },
    methods: {
      fitViewport() { this.view = viewport() },
      saveWindow() {
        try {
          if (this.preferred || this.maximized) {
            localStorage.setItem(key, JSON.stringify({rect:this.preferred, maximized:this.maximized}))
          } else localStorage.removeItem(key)
        } catch {}
      },
      resetWindow() {
        this.preferred = null
        this.maximized = false
        this.saveWindow()
      },
      toggleMax() {
        this.maximized = !this.maximized
        this.saveWindow()
      },
      beginWindow(e, edge = '') {
        if (this.gesture || this.maximized || !e.isPrimary || e.button !== 0 || e.target.closest('button')) return
        e.preventDefault()
        e.currentTarget.setPointerCapture(e.pointerId)
        this.gesture = { id:e.pointerId, edge, x:e.clientX, y:e.clientY, box:this.windowRect, original:this.preferred }
      },
      moveWindow(e) {
        const g = this.gesture
        if (!g || e.pointerId !== g.id) return
        const dx = e.clientX-g.x, dy = e.clientY-g.y
        if (!dx && !dy && this.preferred === g.original) return
        this.preferred = adjust(this.view, g.box, g.edge, dx, dy)
      },
      endWindow(e) {
        const g = this.gesture
        if (!g || e.pointerId !== g.id) return
        if (e.type === 'pointercancel') this.preferred = g.original
        this.gesture = null
        this.saveWindow()
      },
      windowKey(e) {
        if (e.key === 'Home') { e.preventDefault(); this.resetWindow(); return }
        if (this.maximized || !['ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].includes(e.key)) return
        e.preventDefault()
        const dx = e.key === 'ArrowLeft' ? -16 : e.key === 'ArrowRight' ? 16 : 0
        const dy = e.key === 'ArrowUp' ? -16 : e.key === 'ArrowDown' ? 16 : 0
        const r = this.windowRect
        this.preferred = e.shiftKey ? fit(this.view, {...r, w:r.w+dx, h:r.h+dy}) : adjust(this.view,r,'',dx,dy)
        this.saveWindow()
      },
    },
  }
})()

const Laoyang = {
  mixins: [YangWindow],
  inject: ['projectState'],
  components: { YangSprite, YangMarkdown },
  template: `
    <div class="ly-root" :style="windowStyle" :class="{'ly-adjusting':gesture,'ly-max':maximized && opened}"
         @keydown.esc="close" @pointermove="moveWindow" @pointerup="endWindow"
         @pointercancel="endWindow" @lostpointercapture="endWindow">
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
        <header class="ly-header" @pointerdown="beginWindow($event)" @dblclick="!$event.target.closest('button') && toggleMax()">
          <div class="ly-avatar"><yang-sprite></yang-sprite></div>
          <div class="ly-heading" tabindex="0" @keydown="windowKey" title="拖动窗口，双击切换最大化"
               aria-label="方向键移动，Shift 加方向键调整大小，Home 恢复默认布局">
            <strong id="ly-title">老杨</strong>
            <span><i :class="{online:configured && !offline}"></i>{{ offline ? '服务未连接' : progress || (configured ? '实验助手' : '待连接模型') }} · {{ projectName }}</span>
          </div>
          <button type="button" class="ly-icon" aria-label="新对话" title="新对话" :disabled="!!progress || offline" @click="newChat">
            <svg viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg></button>
          <button type="button" class="ly-icon" aria-label="模型设置" title="模型设置" @click="toggleSettings">
            <svg viewBox="0 0 24 24"><path d="M4 7h5m4 0h7M4 17h8m4 0h4"/><circle cx="11" cy="7" r="2.3"/><circle cx="14" cy="17" r="2.3"/></svg></button>
          <button v-if="preferred && !maximized" type="button" class="ly-icon" aria-label="恢复默认布局" title="恢复默认布局" @click="resetWindow">
            <svg viewBox="0 0 24 24"><path d="M4 5v5h5 M4.5 10a8 8 0 1 1 1.2 7"/></svg></button>
          <button type="button" class="ly-icon" :aria-label="maximized ? '还原窗口' : '最大化窗口'"
                  :title="maximized ? '还原窗口' : '最大化窗口'" @click="toggleMax">
            <svg viewBox="0 0 24 24"><path v-if="maximized" d="M4 8h12v12H4z M8 8V4h12v12h-4"/>
              <path v-else d="M4 10V4h6 M14 4h6v6 M20 14v6h-6 M10 20H4v-6"/></svg></button>
          <button type="button" class="ly-icon" aria-label="收起对话" title="收起" @click="close">
            <svg viewBox="0 0 24 24"><path d="M5 9l7 7 7-7"/></svg></button>
        </header>
        <div v-if="bookOpen" class="ly-flow ly-book">
          <div class="ly-book-title">
            <strong>项目记忆</strong>
            <button @click="readBook" :disabled="bookBusy">刷新</button>
            <button @click="closeBook">返回对话</button>
          </div>
          <p v-if="bookError" class="ly-error" role="alert">{{ bookError }}</p>
          <p v-if="!book && bookBusy" aria-live="polite">正在核对项目资料…</p>
          <template v-if="book">
            <article>
              <b>实时快照</b><small>每轮更新 · {{ new Date(book.facts.at).toLocaleTimeString() }}</small>
              <div v-if="book.facts.project?.class_names?.length">{{ book.facts.project.class_names.join(' · ') }}</div>
              <div v-if="book.facts.current_manifests">
                <span v-for="(value,key) in book.facts.current_manifests" :key="key" class="ly-split">{{ key }} {{ value.count }}</span>
              </div>
              <div v-if="book.facts.experiments">登记 {{ book.facts.experiments.registered }} 次实验，类别和顺序一致 {{ book.facts.experiments.same_class_order }} 次</div>
              <small v-if="book.facts.source">代码 {{ book.facts.source.head }} · 索引 {{ book.facts.source.indexed }} 个文件</small>
              <small v-if="book.facts.unavailable.length">暂缺 {{ book.facts.unavailable.join('、') }}</small>
            </article>
            <details v-if="book.guide"><summary>项目手册</summary><yang-markdown :text="book.guide" /></details>
            <div class="ly-book-title"><b>长期记忆 · {{ book.memories.length }}</b></div>
            <p v-if="!book.enabled">自动提取和召回已关闭。</p>
            <p v-else-if="book.learning" aria-live="polite">正在整理上一轮对话…</p>
            <p v-else-if="book.failed">上轮记忆整理失败，对话已保留。</p>
            <p v-else-if="!book.memories.length">暂无记录。对话里的研究决定、实验发现和待验证假设会自动整理到这里。</p>
            <article v-for="item in book.memories" :key="item.id">
              <b>{{ kinds[item.kind] }}</b><small>{{ new Date(item.created*1000).toLocaleString() }}</small>
              <div v-if="item.review.length" class="ly-review">待复核 · {{ item.review.join('、') }}</div>
              <div>{{ item.summary }}</div>
              <details><summary>查看依据</summary>
                <blockquote>{{ item.quote }}</blockquote>
                <div v-if="item.task_ids.length">任务 {{ item.task_ids.join('、') }}</div>
                <small>数据 {{ item.versions.dataset || '未知' }} · 代码 {{ item.versions.code || '未知' }}</small>
              </details>
              <template v-if="forgetId === item.id">
                <span>保留原对话，仅移除这条记忆？</span>
                <button @click="forgetId=null">取消</button>
                <button @click="readBook(item.id)" :disabled="bookBusy">确认忘记</button>
              </template>
              <button v-else @click="forgetId=item.id">忘记</button>
            </article>
          </template>
        </div>
        <div v-else class="ly-flow" ref="flow" aria-live="polite">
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
            <button class="ly-notes" type="button" v-if="!offline" @click="bookOpen ? closeBook() : readBook()"
                    :aria-expanded="bookOpen" aria-label="项目记忆" title="项目手册、实时快照与长期记忆">
              <svg viewBox="0 0 24 24"><path d="M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5Q17 3 12 6v14"/></svg>记忆</button>
            <button class="ly-send" type="button" v-if="progress" @click="post('stop')" aria-label="停止回复"><svg viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" fill="currentColor" rx="2"/></svg></button>
            <button class="ly-send" type="button" v-else @click="send" :disabled="!draft.trim() || pending || offline" aria-label="发送消息">
              <svg viewBox="0 0 24 24"><path d="M12 19V5m-7 7 7-7 7 7"/></svg>
            </button>
          </div>
        </div>
      </section>
      <template v-if="opened && !maximized">
        <span v-for="edge in edges" :key="edge" class="ly-resize" :class="'ly-resize-'+edge" aria-hidden="true"
              title="拖动调整大小" @pointerdown="beginWindow($event, edge)"></span>
      </template>
    </div>`,
  data: () => ({
    opened: false, configured: false, offline: false, alternate: false, settings: false,
    progress: '', pending: false, draft: '', secret: '', events: [], model: '', problem: '',
    bookOpen: false, bookBusy: false, book: null, bookError: '', bookTurn: 0, forgetId: null,
    kinds: { decision: '研究决定', finding: '实验发现', hypothesis: '待验证假设' },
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
      this.closeBook()
      this.stopStream()
      this.generation++
      this.events = []
      this.draft = this.secret = this.progress = this.problem = ''
      this.settings = this.pending = this.unread = false
      clearTimeout(this.timer)
      if (this.opened) this.refresh()
    },
  },
  beforeUnmount() { this.closeBook(); this.stopStream(); clearTimeout(this.timer) },
  methods: {
    closeBook() {
      this.bookTurn++
      clearTimeout(this._bookTimer)
      this.bookOpen = this.bookBusy = false
      this.book = this.forgetId = null
      this.bookError = ''
      this.scroll()
    },
    async readBook(item) {
      if (this.bookBusy) return
      const turn = ++this.bookTurn
      const url = '/laoyang/'+this.pid
      clearTimeout(this._bookTimer)
      this.bookBusy = this.bookOpen = true
      this.settings = false
      this.secret = this.bookError = ''
      try {
        if (typeof item === 'number') {
          const res = await fetch(url+'/forget/'+item, {method:'POST', headers:{'X-Laoyang':'1'}})
          if (!res.ok) throw new Error('无法移除记忆，请刷新后重试')
          if (turn !== this.bookTurn) return
          this.forgetId = null
        }
        const res = await fetch(url+'/knowledge')
        if (!res.ok) throw new Error('暂时无法读取项目资料')
        const data = await res.json()
        if (turn !== this.bookTurn) return
        this.book = data
        if (data.learning) this._bookTimer = setTimeout(() => this.readBook(), 3000)
      } catch (e) {
        if (turn === this.bookTurn) this.bookError = e.message
      } finally {
        if (turn === this.bookTurn) this.bookBusy = false
      }
    },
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
      this.closeBook()
      if (this.gesture) this.endWindow({pointerId:this.gesture.id})
      this.opened = this.settings = false
      this.secret = ''
      this.$nextTick(() => this.$refs.pet?.focus({preventScroll:true}))
    },
    scroll() { this.$nextTick(() => { const el = this.$refs.flow; if (el) el.scrollTop = el.scrollHeight }) },
    toggleSettings() {
      if (this.bookOpen) this.closeBook()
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
      if (this.bookOpen) this.closeBook()
      const text = this.draft
      if (await this.post('send', {text, task_id:this.taskId}) && this.draft === text) this.draft = ''
    },
    async saveKey() {
      const value = this.secret.trim()
      this.secret = ''
      if (await this.post('key', {key:value})) { this.settings = false; this.$refs.draft?.focus() }
    },
    clearKey() { this.secret = ''; this.saveKey() },
    async newChat() { this.closeBook(); if (await this.post('new')) { this.draft = ''; this.settings = false } },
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
        if (this.bookOpen && this.events.some(e => e.status === "waiting")) this.closeBook()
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
