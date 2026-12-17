// Run with node --test tests/task_detail.test.cjs. No network or GPU required.
const { test } = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')

const source = fs.readFileSync(path.join(__dirname, '../src/dashboard/static/js/views/TaskDetail.js'), 'utf8')
const response = data => ({ ok: true, json: async () => data })
const record = (mAP, extra = {}) => ({ metrics: { mAP }, ...extra })
function detail(fetch) {
  const view = vm.runInNewContext(source + '\nTaskDetail', {
    statusType() {}, statusText() {}, URLSearchParams, fetch, msg: { success() {}, error: assert.fail },
    setTimeout() { assert.fail('Finished evaluations must not poll again') }, POLL_INTERVAL_EVAL: 1,
  })
  const ctx = { ...view.data(), ...view.methods, $nextTick: () => {}, projects: [{}] }
  ctx.task = { id: 'sample', eval_metrics: {} }
  return ctx
}

test('keep cached results across repeated task refreshes, including unversioned and zero scores', async () => {
  for (const r of [record(0), record(0.52), record(0.71, { historical: true }),
    { input_key: 'abc', metrics: { metrics_version: 2, mAP: 0.68 } }]) {
    const ctx = detail(async () => response({ cached: true, metrics: r.metrics }))
    await ctx.runEval(false)
    for (let i = 0; i < 3; i++) {
      ctx.task.eval_metrics = { test: structuredClone(r) }
      ctx.syncEvalFromTask()
      assert.equal(ctx.evalMetrics.mAP, r.metrics.mAP)
    }
  }
})

test('split changes and invalidated evaluations do not show stale results', () => {
  const ctx = detail()
  ctx.task.eval_metrics = { test: record(0.4), val: record(0.7) }
  for (const split of ['test', 'val', 'test']) {
    ctx.evalSplit = split
    ctx.syncEvalFromTask()
    assert.equal(ctx.evalMetrics.mAP, split === 'val' ? 0.7 : 0.4)
  }
  for (const entry of [undefined, record(0.2, { input_key: 'old' }), { metrics: {} }]) {
    ctx.task.eval_metrics = { test: entry }
    ctx.syncEvalFromTask()
    assert.equal(ctx.evalMetrics, null)
  }
})

test('a delayed task response cannot erase a newer evaluation', async () => {
  let finish
  const slow = new Promise(resolve => { finish = resolve })
  const ctx = detail(url => url.endsWith('/sample') ? slow : response({ cached: true, metrics: { mAP: 0.64 } }))
  const original = ctx.task
  const older = ctx.loadTask('sample')
  await ctx.runEval(false)
  finish(response({ id: 'sample', eval_metrics: {} }))
  await older
  assert.equal(ctx.evalMetrics.mAP, 0.64)
  assert.equal(ctx.task, original)
})

test('an immediately finished evaluation stops polling and preserves its results', async () => {
  const ctx = detail(async () => response({ running: false, metrics: { mAP: 0.7 } }))
  ctx.loadTask = () => {}
  ctx.evalLoading = true
  await ctx.pollEvalStatus()
  assert.equal(ctx.evalLoading, false)
  assert.equal(ctx.evalPollTimer, null)
  assert.equal(ctx.evalMetrics.mAP, 0.7)
})
