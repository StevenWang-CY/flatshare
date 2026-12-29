import { inline, prose } from './prose.js'
import { Score } from './score.js'
import { begin, take } from './state.js'
import { words as wordsOf } from './words.js'

// The parts of the page by their id, looked up once: four of them move into the small window and back.
const $ = Object.fromEntries([...document.querySelectorAll('[id]')].map(node => [node.id, node]))
const make = (tag, set = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), set)
  node.append(...children.filter(Boolean))
  return node
}
const fill = (node, ...children) => node.replaceChildren(...children.filter(Boolean))
const written = part => (typeof part === 'string' ? part : make(part.tag, part.start && { start: part.start }, ...part.parts.map(written)))

let state = begin()
let say = wordsOf('en')
let socket
let clock = 0 // performance.now() at the talk's second 0
let sound // the audio, once the talk is on
let muted = false
const score = new Score($.score.querySelector('canvas'))
const now = () => (performance.now() - clock) / 1000

// The worker -----------------------------------------------------------------------------------------------------------

function connect() {
  const key = encodeURIComponent(location.hash.slice(1))
  socket = new WebSocket(`${location.origin.replace('http', 'ws')}/line?key=${key}`)
  socket.binaryType = 'arraybuffer'
  socket.onmessage = ({ data }) => {
    if (data instanceof ArrayBuffer) return sound?.mouth.port.postMessage({ type: 'sound', pcm: data }, [data])
    const message = JSON.parse(data)
    if (message.type === 'past') {
      state = begin()
      clock = performance.now() - message.now * 1000
      message.events.forEach(event => take(state, event))
      $.float.hidden = !('documentPictureInPicture' in window)
      label()
      welcome(say.first(state.talk.agent), say.start)
    } else if (message.type === 'event') {
      const { event } = message.of
      if (event === 'you.start' || event === 'you.stop') sound?.mouth.port.postMessage({ type: 'yours', now: event === 'you.start' })
      take(state, message.of)
      if (event === 'talk.close') return leave(say.closed)
      if (event === 'talk.language') {
        label()
        if (!sound) welcome(say.first(state.talk.agent), say.start)
      }
      show()
    } else if (message.type === 'taken') leave(say.taken, say.again)
    else sound?.mouth.port.postMessage(message)
  }
  socket.onclose = () => end(say.lost, say.again)
}

function leave(why, action) {
  socket.onclose = null
  socket.close()
  end(why, action)
}

const tell = message => socket.readyState === WebSocket.OPEN && socket.send(message instanceof ArrayBuffer ? message : JSON.stringify(message))

// The microphone and the speaker -----------------------------------------------------------------------------------------

async function start() {
  const button = $.welcome.querySelector('button')
  button.disabled = true
  button.textContent = say.starting
  if (socket.readyState !== WebSocket.OPEN) return location.reload()
  try {
    // The browser removes the echo of what this page plays, so the voice does not hear itself.
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    })
    const [listen, speak] = [new AudioContext({ sampleRate: 16000 }), new AudioContext({ sampleRate: 48000 })]
    await Promise.all([listen, speak].map(context => context.audioWorklet.addModule('web/audio.js')))
    const ear = new AudioWorkletNode(listen, 'ear')
    const mouth = new AudioWorkletNode(speak, 'mouth', { numberOfInputs: 0, outputChannelCount: [1] })
    stream.getAudioTracks()[0].onended = () => end(say.unplugged, say.start)
    listen.createMediaStreamSource(stream).connect(ear).connect(listen.destination)
    mouth.connect(speak.destination)
    ear.port.postMessage({ muted }) // it may take the place of one that you have muted
    ear.port.onmessage = ({ data }) => {
      score.level('you', now(), loudness(new Int16Array(data)))
      tell(data)
    }
    mouth.port.onmessage = ({ data }) => {
      if (data.type === 'level') score.level('voice', now(), Math.sqrt(data.level) * 0.9)
      else tell(data)
    }
    sound = { stream, listen, speak, ear, mouth }
    await Promise.all([listen.resume(), speak.resume()])
    document.body.dataset.state = 'open'
    show()
    scroller().scrollTop = scroller().scrollHeight
    draw()
  } catch (error) {
    console.error(error)
    welcome(error.name === 'NotAllowedError' ? say.denied : String(error), say.start)
  }
}

function loudness(samples) {
  let sum = 0
  for (const sample of samples) sum += sample * sample
  return Math.sqrt(Math.sqrt(sum / samples.length) / 32768) * 1.6 - 0.12
}

function end(why, action) {
  tell({ type: 'left' }) // if it can still be reached: without a microphone it hears no more of you
  globalThis.documentPictureInPicture?.window?.close()
  sound?.stream.getTracks().forEach(track => track.stop())
  sound?.listen.close()
  sound?.speak.close()
  sound = null
  document.body.dataset.state = 'closed'
  welcome(why, action)
}

// What is shown ----------------------------------------------------------------------------------------------------------

// All that is written on the page before the talk says anything, in its language.
function label() {
  const { talk } = state
  say = wordsOf(talk.language)
  document.documentElement.lang = talk.language
  $.repo.textContent = talk.repo.split('/').at(-1)
  $.repo.title = talk.repo
  fill($.score.querySelector('ul'), ...[say.you, say.voice, say.agent].map(name => make('li', { textContent: name })))
  $.text.placeholder = say.type
  $.stop.textContent = say.stop
  $.float.textContent = say.float
  $.language.textContent = say.other
  $.lines.replaceChildren()
  delete $.yours.dataset.ids
  show()
}

function welcome(text, action) {
  const [p, button, small] = $.welcome.children
  p.textContent = text
  button.textContent = action
  button.hidden = !action
  button.disabled = false
  small.textContent = say.local
}

function show() {
  $.mic.textContent = muted ? say.unmute : say.mute
  $.mic.classList.toggle('muted', muted)
  $.stop.disabled = !(state.busy || running().length) // a command may run on after the agent's last message
  $.who.textContent = [state.talk.agent, state.model].filter(Boolean).join(' · ')
  $.lost.hidden = !state.lost
  $.lost.textContent = state.lost && say.voiceless(state.lost)
  showLines()
  showYours()
  showNow()
  showBefore()
  const [run] = running()
  const yours = state.needs.length ? say.needs : state.question && say.awaits // what waits for you comes first
  const title = yours || (run ? percent(run) + run.title : state.busy || state.result ? how() : 'Flatshare')
  document.title = `${title} · ${$.repo.textContent}`
}

// How the agent is doing when nothing runs.
const how = () => (state.busy ? say.thinking : !state.result ? say.idle : state.result.ok ? say.done : say.notdone)
const running = () => state.steps.filter(step => step.state === 'runs' || step.state === 'waits')
const waits = step => state.needs.some(need => need.id === step.id)
const percent = step => (step.print?.percent != null ? `${step.print.percent}% ` : '')

// On a narrow page the work and the conversation scroll together.
const scroller = () => (matchMedia('(max-width: 760px)').matches ? document.querySelector('main') : $.talk)

function showLines() {
  const list = $.lines
  const box = scroller()
  const atEnd = box.scrollHeight - box.scrollTop - box.clientHeight < 60
  state.lines.filter(line => line.text).forEach((line, i) => {
    const { who, number, words, aside } = line
    const text = who === 'voice' ? line.text.replaceAll('`', '') : line.text // nobody hears a backtick
    const node = list.children[i] ?? list.appendChild(make('li', {}, make('b'), make('p'), make('small', { className: 'num' }), make('button', { textContent: say.pass })))
    const [name, p, small, pass] = node.children
    const note = !words ? '' : words.read === null ? say.unread : say.read(words.read - words.said)
    node.className = who
    for (const [part, content] of [[name, say[who]], [p, text], [small, note]]) if (part.textContent !== content) part.textContent = content
    pass.hidden = !aside
    pass.onclick = () => tell({ type: 'type', text, turn: number }) // the voice kept it to itself, and was wrong
  })
  if (atEnd) box.scrollTop = box.scrollHeight
}

// What the agent needs from you: a click, or an answer. Built anew only when there is something else, or an event between
// the press and the release would swallow a click.
function showYours() {
  const { needs, question } = state
  const ids = [...needs.map(need => need.id), question].join(' ')
  if ($.yours.dataset.ids === ids) return
  $.yours.dataset.ids = ids
  fill($.yours, ...needs.map(permission), question && make('div', { className: 'card' }, make('h2', { textContent: say.awaits }), make('p', {}, ...inline(question).map(written))))
}

function permission({ id, title, detail }) {
  const click = allowed => () => tell({ type: 'click', id, allowed })
  return make('div', { className: 'card' },
    make('h2', { textContent: say.needs }),
    make('p', { textContent: title }),
    detail !== title && make('pre', { textContent: detail }),
    make('div', {},
      make('button', { className: 'button strong', textContent: say.allow, onclick: click(true) }),
      make('button', { className: 'button plain', textContent: say.deny, onclick: click(false) })))
}

function showNow() {
  const runs = running().filter(step => !waits(step)).map(step => {
    const { print } = step
    const time = make('time', { className: 'num' })
    time.dataset.from = step.from
    const counts = print && [print.passed && say.passed(print.passed), print.failed && make('span', { className: 'bad', textContent: say.fails(print.failed) })].filter(Boolean)
    return make('div', { className: 'run' },
      make('p', { textContent: step.title }),
      step.state === 'waits' ? make('small', { textContent: say.waits }) : time,
      print?.percent != null && make('progress', { max: 100, value: print.percent }),
      counts?.length && make('small', { className: 'num' }, ...counts.flatMap((part, i) => (i ? [' · ', part] : [part])), print.names?.length ? ` · ${print.names.join(', ')}` : ''),
      print?.text && !counts?.length && make('code', { textContent: print.text }))
  })
  const { busy, result, remark, question } = state
  const still = !runs.length && !state.needs.length
  const text = (still || !busy) && remark // what it has started may run on after its last message
  if (still || text) {
    runs.push(make('div', { className: 'run' },
      still && (busy || !question) && make('p', { className: busy || result ? '' : 'idle', textContent: how() }),
      text && make('div', { className: 'text' }, ...prose(text).map(written))))
  }
  fill($.now, ...runs)
  tick()
}

function showBefore() {
  const steps = state.steps.filter(step => !['runs', 'waits'].includes(step.state)).slice(-12).reverse()
  fill($.before, steps.length && make('h2', { textContent: say.before }), steps.length && make('ol', { id: 'steps' },
    ...steps.map(step => make('li', { className: step.state, title: step.detail }, make('span', { textContent: step.title }),
      make('small', { className: step.state === 'failed' ? 'num bad' : 'num', textContent: say.ended[step.state] ?? length(step.to - step.from) })))))
}

const length = s => (s < 60 ? say.seconds(Math.max(1, Math.round(s))) : `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`)

function tick() {
  for (const time of $.now.querySelectorAll('time')) time.textContent = length(now() - time.dataset.from)
}

let rest = () => {} // calls the next frame off

// In the window that the score is in: the other one may be covered, and has no frames then.
function draw() {
  rest()
  if (!sound) return
  score.draw(state, now())
  const view = $.score.ownerDocument.defaultView
  const frame = view.requestAnimationFrame(draw)
  rest = () => view.cancelAnimationFrame(frame)
}

// What you do ------------------------------------------------------------------------------------------------------------

$.welcome.querySelector('button').onclick = start
$.mic.onclick = () => {
  muted = !muted
  sound?.ear.port.postMessage({ muted })
  show()
}
$.stop.onclick = () => tell({ type: 'stop' })
$.language.onclick = () => tell({ type: 'language', language: state.talk.language === 'zh' ? 'en' : 'zh' })
$.type.onsubmit = event => {
  event.preventDefault()
  const text = $.text.value.trim()
  if (text) tell({ type: 'type', text })
  $.text.value = ''
}
$.float.onclick = async () => { // a small window that stays over the editor
  const small = await documentPictureInPicture.requestWindow({ width: 420, height: 320 })
  small.document.head.append(make('link', { rel: 'stylesheet', href: new URL('web/page.css', location.href).href }))
  small.document.body.dataset.state = 'open'
  small.document.body.className = 'small'
  const parts = [$.score, $.yours, $.now, $.mic]
  const homes = parts.map(part => [part, part.parentNode, part.nextSibling])
  small.document.body.append(...parts)
  $.float.hidden = true
  draw()
  small.addEventListener('pagehide', () => {
    homes.reverse().forEach(([part, home, next]) => home.insertBefore(part, next))
    $.float.hidden = false
    draw()
  })
}
setInterval(tick, 1000)
connect()
