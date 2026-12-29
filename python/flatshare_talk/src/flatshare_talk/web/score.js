// The score: you, the voice and the agent as three staves of one piece, the last minute of it.
//
// It shows what a list cannot: that you spoke while the tests ran, and that the agent had your words before its next step.

const SECONDS = 60
const LANES = ['you', 'voice', 'agent']
const LANE = 30
const GAP = 10
const TOP = 6
const FOOT = 18
const HEIGHT = TOP + LANES.length * LANE + (LANES.length - 1) * GAP + FOOT

const MARK = 80 // the least room between two marks of time, in px
const BAR = 3 // the width of one bar of a voice, in px

export class Score {
  constructor(canvas) {
    this.canvas = canvas
    this.pen = canvas.getContext('2d')
    this.levels = { you: [], voice: [] } // [time, 0..1], the last minute
    this.colors()
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => this.colors())
  }

  colors() {
    const style = getComputedStyle(document.documentElement)
    this.color = Object.fromEntries(['dim', 'rule', 'you', 'voice', 'agent', 'agent-ink', 'words', 'pale', 'bad', 'you-pale', 'voice-pale']
      .map(name => [name, style.getPropertyValue(`--${name}`).trim()]))
  }

  level(lane, t, level) {
    const list = this.levels[lane]
    list.push([t, Math.min(1, level)])
    while (list.length && list[0][0] < t - SECONDS - 1) list.shift()
  }

  draw(state, now) {
    const { canvas, pen, color } = this
    const width = canvas.clientWidth
    if (!width) return // on its way into another window
    const ratio = devicePixelRatio
    if (canvas.width !== width * ratio || canvas.height !== HEIGHT * ratio) {
      canvas.width = width * ratio
      canvas.height = HEIGHT * ratio
    }
    pen.setTransform(ratio, 0, 0, ratio, 0, 0)
    pen.clearRect(0, 0, width, HEIGHT)
    const x = t => width - (now - t) * width / SECONDS
    const y = lane => TOP + LANES.indexOf(lane) * (LANE + GAP)

    pen.font = '11px ' + getComputedStyle(document.body).fontFamily
    pen.textBaseline = 'middle'
    pen.lineWidth = 1

    // Time, at whole tens of seconds by the clock.
    const { at: began } = state.talk
    pen.fillStyle = color.dim
    pen.strokeStyle = color.rule
    pen.textAlign = 'center'
    const step = [10, 20, 30].find(s => s * width / SECONDS >= MARK) ?? 60
    for (let time = Math.floor((began + now) / step) * step; x(time - began) > -20; time -= step) {
      const at = Math.round(x(time - began)) + 0.5
      pen.beginPath()
      pen.moveTo(at, TOP)
      pen.lineTo(at, HEIGHT - FOOT + 2)
      pen.stroke()
      if (time >= began && at > 20 && at < width - 24) pen.fillText(clock(time), at, HEIGHT - FOOT / 2 + 2)
    }

    // The agent's steps.
    pen.textAlign = 'left'
    for (const span of state.spans) {
      if (span.lane !== 'agent') continue
      const to = span.to ?? now
      if (x(to) < 0) continue
      const left = Math.max(-8, x(span.from))
      const wide = Math.max(4, x(to) - left - 1.5)
      const top = y('agent')
      pen.beginPath()
      pen.roundRect(left, top, wide, LANE, 5)
      if (span.state === 'back' || span.state === 'waits') { // it did not start
        pen.strokeStyle = color.agent
        pen.setLineDash([3, 3])
        pen.stroke()
        pen.setLineDash([])
      } else {
        pen.fillStyle = span.state === 'failed' ? color.bad : color.pale
        pen.globalAlpha = span.state === 'failed' ? 0.18 : 1
        pen.fill()
        pen.globalAlpha = 1
      }
      const from = Math.max(0, left) + 9
      pen.fillStyle = color['agent-ink']
      pen.fillText(fit(pen, span.title, left + wide - 9 - from), from, top + LANE / 2 + 0.5)
    }

    // The two voices, as loud as they were.
    for (const lane of ['you', 'voice']) {
      const middle = y(lane) + LANE / 2
      pen.fillStyle = color.rule
      pen.fillRect(0, middle - 0.5, width, 1)
      pen.fillStyle = color[`${lane}-pale`]
      for (const span of state.spans) {
        const to = x(span.to ?? now)
        if (span.lane !== lane || to < 0) continue
        pen.beginPath()
        pen.roundRect(x(span.from), y(lane), Math.max(4, to - x(span.from)), LANE, 5)
        pen.fill()
      }
      pen.fillStyle = color[lane]
      for (const [t, level] of this.levels[lane]) {
        const tall = Math.max(0, level) * LANE
        if (tall < 2) continue
        pen.beginPath()
        pen.roundRect(x(t) - BAR / 2, middle - tall / 2, BAR, tall, BAR / 2)
        pen.fill()
      }
    }

    // Your words, from when you had said them to when the agent had read them.
    for (const { said, read } of state.words) {
      const at = x(read ?? now)
      if (at < 0) continue
      const from = y('you') + LANE / 2
      const to = y('agent') - 3
      pen.strokeStyle = pen.fillStyle = color.words
      pen.beginPath()
      pen.moveTo(x(said), from)
      pen.bezierCurveTo(x(said), (from + to) / 2, at, (from + to) / 2, at, to - 4)
      pen.stroke()
      pen.beginPath()
      pen.arc(x(said), from, 2.5, 0, 7)
      pen.fill()
      if (read === null) continue
      pen.beginPath()
      pen.moveTo(at - 4, to - 5)
      pen.lineTo(at + 4, to - 5)
      pen.lineTo(at, to + 1)
      pen.fill()
    }
  }
}

// As many whole words of a text as there is room for, or characters where it is Chinese.
function fit(pen, text, room) {
  let fits = ''
  for (const word of text.match(/\p{Script=Han}|[^\s\p{Script=Han}]+|\s+/gu) ?? []) {
    if (pen.measureText(fits + word).width > room) break
    fits += word
  }
  return fits
}

const clock = time => new Date(time * 1000).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit', second: '2-digit' }).replace(/ [AP]M/, '')
