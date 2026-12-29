// The microphone and the speaker, on the browser's audio thread.
//
// "ear" cuts what it hears into blocks of 80 ms, the voice model's frame. The browser has already cancelled the echo of
// "mouth" in it, which is why both live in one page. "mouth" plays the voice's speech as it arrives.

const BLOCK = 1280 // samples at 16 kHz

class Ear extends AudioWorkletProcessor {
  constructor() {
    super()
    this.block = new Int16Array(BLOCK)
    this.at = 0
    this.muted = false
    this.port.onmessage = ({ data }) => { this.muted = data.muted }
  }

  process([[input]]) {
    // Without a microphone there is silence, and never nothing: the blocks are the model's clock.
    for (let i = 0; i < 128; i++) {
      const sample = this.muted || !input ? 0 : Math.max(-1, Math.min(1, input[i]))
      this.block[this.at++] = sample * 32767
      if (this.at === BLOCK) {
        this.port.postMessage(this.block.buffer, [this.block.buffer])
        this.block = new Int16Array(BLOCK)
        this.at = 0
      }
    }
    return true
  }
}

const HEAD = 0.12 * sampleRate // what a reply gathers before it starts, against gaps
const REST = sampleRate // how long it may run dry before the voice counts as silent
const FADE = 0.01 * sampleRate
const LOW = 0.3 // how loud the voice is while you speak over it
const TURN = 1 / (0.04 * sampleRate) // how fast it gets there

class Mouth extends AudioWorkletProcessor {
  constructor() {
    super()
    this.replies = [] // those that are not over, the newest last
    this.sounding = false // since the first sound, and through gaps
    this.dry = 0 // for how long there has been nothing to play, in samples
    this.fade = 0 // samples left of the fade after an interruption
    this.gain = this.aim = 1
    this.last = 0
    this.heard = 0
    this.loud = 0
    this.port.onmessage = ({ data }) => this[data.type](data)
  }

  // Another reply begins, and the one before has all its sound.
  segment({ id }) {
    this.whole()
    this.replies.push({ id, chunks: [], at: 0, left: 0, begun: false, whole: false, awaited: false, dropped: false })
  }

  sound({ pcm }) {
    if (!this.replies.length) this.segment({ id: '' }) // this page has opened within a reply
    const reply = this.replies.at(-1)
    if (reply.dropped) return
    const samples = new Int16Array(pcm)
    reply.chunks.push(samples)
    reply.left += samples.length
  }

  // The newest reply has all its sound.
  whole() { if (this.replies.length) this.replies.at(-1).whole = true }

  // It has, and the model waits to hear that it has been played.
  end({ id }) {
    const reply = this.replies.at(-1)
    if (reply && ['', id].includes(reply.id)) Object.assign(reply, { id, whole: true, awaited: true })
    else this.port.postMessage({ type: 'played', id })
  }

  // The newest reply says again what the one before has said. Nobody hears it unless it has begun.
  retract({ id }) {
    const reply = this.replies.at(-1)
    if (reply?.id === id && !reply.begun) Object.assign(reply, { chunks: [], left: 0, dropped: true })
  }

  // You begin to speak, or stop. The voice makes room at once, and the model decides whether to be silent: you may only
  // have said "mm-hmm".
  yours({ now }) { this.aim = now ? LOW : 1 }

  // You interrupt.
  hush() {
    if (this.sounding && !this.dry) this.fade = FADE
    this.replies = []
    this.sounding = false
  }

  process(_, [[output]]) {
    for (let i = 0; i < output.length; i++) {
      const sample = this.next()
      output[i] = sample
      this.loud = Math.max(this.loud, Math.abs(sample))
    }
    this.heard += output.length
    if (this.heard >= sampleRate / 20) {
      this.port.postMessage({ type: 'level', level: this.loud })
      this.heard = this.loud = 0
    }
    return true
  }

  next() {
    if (this.fade) return this.last * (--this.fade / FADE)
    while (this.replies.length && this.replies[0].whole && !this.replies[0].left) {
      const { id, awaited } = this.replies.shift()
      if (!this.replies.length) this.quiet()
      if (awaited) this.port.postMessage({ type: 'played', id })
    }
    const [reply] = this.replies
    const starts = !this.sounding || this.dry || !reply?.begun
    if (!reply?.left || (starts && reply.left < HEAD && !reply.whole)) {
      if (this.sounding && ++this.dry >= REST) this.quiet()
      return 0
    }
    if (!this.sounding || !reply.begun) this.port.postMessage({ type: 'sounds', id: reply.id })
    else if (this.dry) this.port.postMessage({ type: 'gap', ms: Math.round(this.dry * 1000 / sampleRate) })
    if (!reply.begun) this.gain = this.aim = 1
    this.sounding = reply.begun = true
    this.dry = 0
    this.gain += (this.aim - this.gain) * TURN
    this.last = this.gain * reply.chunks[0][reply.at++] / 32768
    reply.left--
    if (reply.at === reply.chunks[0].length) {
      reply.chunks.shift()
      reply.at = 0
    }
    return this.last
  }

  quiet() {
    if (this.sounding) this.port.postMessage({ type: 'silent' })
    this.sounding = false
    this.dry = 0
  }
}

registerProcessor('ear', Ear)
registerProcessor('mouth', Mouth)
