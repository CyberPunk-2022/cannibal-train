/**
 * 前端共享工具：API 封装、状态映射、格式化、消息提示。
 */

/** localStorage：新建任务默认项目 */
const CURRENT_PROJECT_KEY = 'cv_current_project_id'

/** 轮询间隔（毫秒） */
const POLL_INTERVAL_TASKS = 3000
const POLL_INTERVAL_EVAL = 1500
const POLL_INTERVAL_HEALTH = 2000

/** 任务状态 -> Element Plus tag type */
function statusType(s) {
  return { pending: 'info', queued: 'warning', running: '', completed: 'success', failed: 'danger', stopped: 'warning' }[s] || 'info'
}

/** 任务状态 -> 中文文案 */
function statusText(s) {
  return { pending: '等待中', queued: '排队中', running: '训练中', completed: '已完成', failed: '失败', stopped: '已停止' }[s] || s
}

/** ISO 时间 -> 本地化字符串 */
function formatTime(iso) {
  if (!iso) return '-'
  try {
    return new Date(iso).toLocaleString('zh-CN')
  } catch {
    return iso
  }
}

/** 消息提示（依赖 ElementPlus 全局） */
const msg = {
  success(t) { if (typeof ElementPlus !== 'undefined') ElementPlus.ElMessage.success(t) },
  error(t) { if (typeof ElementPlus !== 'undefined') ElementPlus.ElMessage.error(t) },
  warning(t) { if (typeof ElementPlus !== 'undefined') ElementPlus.ElMessage.warning(t) },
  info(t) { if (typeof ElementPlus !== 'undefined') ElementPlus.ElMessage.info(t) },
}

/** 解析 API 错误响应中的 detail */
async function parseApiError(resp) {
  try {
    const err = await resp.json()
    return err.detail || '请求失败'
  } catch {
    return '请求失败'
  }
}

/** 封装 fetch，统一处理 JSON 与错误 */
async function api(path, options = {}) {
  const resp = await fetch(path, {
    ...options,
    headers: { 'Content-Type': 'application/json', ...options.headers },
  })
  if (!resp.ok && options.throwOnError) {
    throw new Error(await parseApiError(resp))
  }
  return resp
}
