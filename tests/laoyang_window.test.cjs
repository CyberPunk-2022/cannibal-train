// Exercise the dashboard window mixin without a browser, model or training server.
const { test } = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')

const source = fs.readFileSync(path.join(__dirname, '../src/dashboard/static/js/components/Laoyang.js'), 'utf8')
function windowIn(browser) {
  const mixin = vm.runInNewContext(source + '\nYangWindow', { window:browser, localStorage:browser.localStorage })
  const panel = { ...mixin.data(), ...mixin.methods }
  Object.defineProperty(panel, 'windowRect', { get: mixin.computed.windowRect })
  return panel
}
const screen = () => ({ innerWidth:1280, innerHeight:800 })
const pointer = (x,y) => ({
  pointerId:1, isPrimary:true, button:0, clientX:x, clientY:y,
  preventDefault() {}, target:{ closest:() => null }, currentTarget:{ setPointerCapture() {} },
})
function drag(panel, edge, dx, dy, cancel=false) {
  panel.beginWindow(pointer(100,100),edge)
  panel.moveWindow(pointer(100+dx,100+dy))
  panel.endWindow({ pointerId:1, type:cancel ? 'pointercancel' : 'pointerup' })
}
function bounds(panel) {
  const {x,y,w,h} = panel.windowRect
  return [x,y,x+w,y+h]
}

test('all eight grips keep the opposite edges anchored', () => {
  for (const edge of ['n','e','s','w','nw','ne','sw','se']) {
    const panel = windowIn(screen())
    panel.preferred = {x:200,y:130,w:550,h:490}
    drag(panel,edge,30,40)
    assert.deepEqual(bounds(panel),[200,130,750,620].map((n,i) =>
      n + (edge.includes('wnes'[i]) ? (i%2 ? 40 : 30) : 0)))
  }
})

test('move and resize clamp at the viewport and minimum dimensions', () => {
  const panel = windowIn(screen())
  drag(panel,'',-2000,-2000)
  assert.deepEqual(bounds(panel),[10,10,415,645])
  drag(panel,'se',3000,3000)
  assert.deepEqual(bounds(panel),[10,10,1270,790])
  drag(panel,'nw',3000,3000)
  assert.deepEqual(bounds(panel),[950,430,1270,790])
  drag(panel,'',-100,-100,true)
  assert.deepEqual(bounds(panel),[950,430,1270,790])
})

test('a small viewport, maximization and reload preserve the preferred layout', () => {
  let saved = 'invalid JSON'
  const browser = { ...screen(), localStorage:{
    getItem:() => saved, setItem:(_,value) => { saved=value }, removeItem:() => { saved=null },
  } }
  let panel = windowIn(browser)
  const initial = bounds(panel)
  drag(panel,'',-350,-20)
  drag(panel,'nw',-88,-45)
  const custom = bounds(panel)
  panel.toggleMax()
  panel = windowIn(browser)
  assert.deepEqual(bounds(panel),[10,10,1270,790])
  panel.toggleMax()
  browser.visualViewport={width:310,height:330,offsetLeft:0,offsetTop:30}
  panel.fitViewport()
  assert.deepEqual(bounds(panel),[10,40,300,350])
  delete browser.visualViewport
  panel.fitViewport()
  assert.deepEqual(bounds(panel),custom)
  panel.resetWindow()
  assert.deepEqual(bounds(panel),initial)
  assert.equal(saved,null)
})
