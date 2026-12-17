// The SDK's session events are durable messages. Listen to DSH's live frames
// separately, forwarding only visible text (never reasoning or tool inputs).
const fs = require('node:fs')
exports.name = 'laoyang-stream'
exports.apply = function (ctx, { file }) {
  ctx.on('agent/assistant-stream', ({ frame }) => {
    if (frame.type === 'start') fs.writeFileSync(file, '', { mode: 0o600 })
    if (frame.type === 'chunk' && frame.chunk.type === 'text-delta') {
      fs.appendFileSync(file, frame.chunk.text, { mode: 0o600 })
    }
  })
}
