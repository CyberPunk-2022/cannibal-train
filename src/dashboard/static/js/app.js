/**
 * Vue 3 根应用：路由定义 + 全局注册 + 主题切换。
 */
const { createApp, computed, ref, onMounted, onUnmounted, watch } = Vue
const { createRouter, createWebHashHistory, useRoute } = VueRouter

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

const routes = [
  { path: '/', component: TaskList },
  { path: '/create', component: TaskCreate },
  { path: '/task/:id', component: TaskDetail },
  { path: '/compare', component: ModelCompare },
]

const router = createRouter({
  history: createWebHashHistory(),
  routes,
})

const app = createApp({
  setup() {
    const route = useRoute()
    const activeRoute = computed(() => {
      if (route.path.startsWith('/task/')) return '/'
      return route.path
    })
    const zhCn = ElementPlusLocaleZhCn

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

    onMounted(() => {
      applyTheme(themeMode.value)
      mediaQuery.addEventListener('change', onSystemChange)
    })
    onUnmounted(() => {
      mediaQuery.removeEventListener('change', onSystemChange)
    })

    return { activeRoute, zhCn, themeMode, themeIcon, setTheme }
  },
})

app.use(router)
app.use(ElementPlus)

for (const [key, comp] of Object.entries(ElementPlusIconsVue || {})) {
  app.component(key, comp)
}

app.component('metrics-chart', MetricsChart)
app.component('log-viewer', LogViewer)
app.component('config-form', ConfigForm)

app.mount('#app')
