/**
 * Vue 3 根应用：路由定义 + 全局注册 + 主题切换 + 左侧项目栏（全局当前项目）。
 */
const { createApp, computed, ref, reactive, provide, onMounted, onUnmounted } = Vue
const { createRouter, createWebHashHistory, useRoute } = VueRouter

/** 全局项目上下文：左侧栏切换，子页 inject('projectState') 与 API ?project_id= 解耦数据 */
const projectState = reactive({
  currentProjectId: typeof localStorage !== 'undefined' ? (localStorage.getItem(CURRENT_PROJECT_KEY) || '') : '',
  projects: [],
})

const THEME_KEY = 'cotton-cv-theme'

function applyTheme(mode) {
  let dark = false
  if (mode === 'dark') {
    dark = true
  } else if (mode === 'auto') {
    dark = window.matchMedia('(prefers-color-scheme: dark)').matches
  }
  document.documentElement.classList.toggle('dark', dark)
}

const Fallback = { template: '<div style="padding:24px;">页面加载失败，请刷新重试</div>' }
const routes = [
  { path: '/', component: TaskList || Fallback },
  { path: '/projects', component: ProjectSettings || Fallback },
  { path: '/create', component: TaskCreate || Fallback },
  { path: '/task/:id', component: TaskDetail || Fallback },
  { path: '/compare', component: ModelCompare || Fallback },
  { path: '/alerts', component: AlertsHistory || Fallback },
]

const router = createRouter({
  history: createWebHashHistory(),
  routes,
})

async function loadProjectsForSidebar() {
  try {
    const r = await fetch('/api/projects')
    if (!r.ok) return
    projectState.projects = await r.json()
    if (!projectState.currentProjectId && projectState.projects.length) {
      projectState.currentProjectId = projectState.projects[0].id
      localStorage.setItem(CURRENT_PROJECT_KEY, projectState.currentProjectId)
    }
    if (
      projectState.currentProjectId &&
      !projectState.projects.some((p) => p.id === projectState.currentProjectId) &&
      projectState.projects.length
    ) {
      projectState.currentProjectId = projectState.projects[0].id
      localStorage.setItem(CURRENT_PROJECT_KEY, projectState.currentProjectId)
    }
  } catch (e) {
    console.error(e)
  }
}

function setCurrentProject(id) {
  projectState.currentProjectId = id
  localStorage.setItem(CURRENT_PROJECT_KEY, id)
}

const app = createApp({
  setup() {
    provide('projectState', projectState)
    provide('setCurrentProject', setCurrentProject)
    provide('reloadProjects', loadProjectsForSidebar)

    const route = useRoute()
    const activeRoute = computed(() => {
      if (route.path.startsWith('/task/')) return '/'
      if (route.path === '/projects') return '/projects'
      if (route.path === '/alerts') return '/alerts'
      return route.path
    })
    const zhCn = typeof ElementPlusLocaleZhCn !== 'undefined' ? ElementPlusLocaleZhCn : {}

    const themeMode = ref(localStorage.getItem(THEME_KEY) || 'auto')

    const themeIcon = computed(() => {
      if (themeMode.value === 'light') return 'Sunny'
      if (themeMode.value === 'dark') return 'Moon'
      return 'Monitor'
    })

    function setTheme(mode) {
      themeMode.value = mode
      localStorage.setItem(THEME_KEY, mode)
      applyTheme(mode)
    }

    const mediaQuery = window.matchMedia('(prefers-color-scheme: dark)')
    function onSystemChange() {
      if (themeMode.value === 'auto') applyTheme('auto')
    }

    let healthTimer = null

    async function checkHealth() {
      try {
        const ctrl = new AbortController()
        const t = setTimeout(() => ctrl.abort(), 3000)
        const resp = await fetch('/api/tasks', { signal: ctrl.signal })
        clearTimeout(t)
        if (!resp.ok) throw new Error()
      } catch {
        healthTimer = setInterval(async () => {
          try {
            const ctrl = new AbortController()
            const t = setTimeout(() => ctrl.abort(), 3000)
            const r = await fetch('/api/tasks', { signal: ctrl.signal })
            clearTimeout(t)
            if (r.ok) { clearInterval(healthTimer); loadProjectsForSidebar() }
          } catch {}
        }, POLL_INTERVAL_HEALTH)
      }
    }

    onMounted(() => {
      applyTheme(themeMode.value)
      mediaQuery.addEventListener('change', onSystemChange)
      checkHealth()
      loadProjectsForSidebar()
      setInterval(loadProjectsForSidebar, 30000)
    })
    onUnmounted(() => {
      mediaQuery.removeEventListener('change', onSystemChange)
      if (healthTimer) clearInterval(healthTimer)
    })

    return {
      activeRoute,
      zhCn,
      themeMode,
      themeIcon,
      setTheme,
      projectState,
      setCurrentProject,
    }
  },
})

app.config.errorHandler = (err, instance, info) => {
  console.error('[Vue Error]', info, err)
}

app.use(router)
app.use(ElementPlus)

const icons = ElementPlusIconsVue || {}
for (const [key, comp] of Object.entries(icons)) {
  app.component(key, comp)
}

app.component('metrics-chart', MetricsChart)
app.component('log-viewer', LogViewer)
app.component('config-form', ConfigForm)
app.component('laoyang-pet', Laoyang)

router.onError((err) => {
  console.error('[Router Error]', err)
})

app.mount('#app')
