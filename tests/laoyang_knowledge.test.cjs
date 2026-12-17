const { test } = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')

const source = fs.readFileSync(path.join(__dirname, '../src/dashboard/static/js/components/Laoyang.js'), 'utf8')
function panel(fetch) {
  const app = vm.runInNewContext(source + '\nLaoyang', { window:{}, fetch, clearTimeout, setTimeout })
  return { ...app.data(), ...app.methods, pid:'demo', scroll() {}, changed:app.watch.pid }
}

test('a late project response cannot populate another project or reopen the pane', async () => {
  let resolve
  const chat = panel(() => new Promise(done => { resolve = done }))
  const pending = chat.readBook()
  chat.pid = 'other'
  chat.changed()
  resolve({ok:true, json:async () => ({guide:'previous project'})})
  await pending
  assert.equal(chat.book, null)
  assert.equal(chat.bookOpen, false)
  assert.equal(chat.bookBusy, false)
})

test('reading is side effect free and forgetting is project scoped and refreshes the list', async () => {
  const calls = []
  const chat = panel(async (url, opts) => {
    calls.push([url, opts])
    return {ok:true, json:async () => ({memories:calls.length === 1 ? [{id:9}] : []})}
  })
  await chat.readBook({type:'click'})
  assert.equal(calls[0][0], '/laoyang/demo/knowledge')
  assert.equal(calls[0][1], undefined)
  assert.equal(chat.book.memories.length, 1)
  await chat.readBook(9)
  assert.equal(calls[1][0], '/laoyang/demo/forget/9')
  assert.equal(calls[1][1].method, 'POST')
  assert.equal(calls[1][1].headers['X-Laoyang'], '1')
  assert.equal(calls[2][0], '/laoyang/demo/knowledge')
  assert.equal(chat.book.memories.length, 0)
})
