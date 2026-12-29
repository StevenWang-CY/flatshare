// The browser's audio thread, without a browser.

import assert from 'node:assert/strict'
import { test } from 'node:test'

const made = {}
globalThis.sampleRate = 48000
globalThis.currentFrame = 0
globalThis.registerProcessor = (name, kind) => { made[name] = kind }
globalThis.AudioWorkletProcessor = class {
  constructor() { this.told = []; this.port = { postMessage: message => this.told.push(message) } }
}
await import('../../src/flatshare_talk/web/audio.js')

const mouth = () => {
  const node = new made.mouth()
  const send = (type, more) => node.port.onmessage({ data: { type, ...more } })
  return {
    node,
    send,
    sound: ms => send('sound', { pcm: new Int16Array(48 * ms).fill(16384).buffer }),
    play(ms) {
      const out = []
      for (let i = 0; i < 48 * ms; i += 128) {
        const block = new Float32Array(128)
        node.process([], [[block]])
        currentFrame += 128
        out.push(...block)
      }
      return out
    },
    told: () => node.told.splice(0).filter(message => message.type !== 'level'),
  }
}

test('the ear cuts what it hears into blocks of 80 ms, and is silent when muted', () => {
  const ear = new made.ear()
  const hear = () => { for (let i = 0; i < 10; i++) ear.process([[new Float32Array(128).fill(0.5)]]) }
  hear()
  assert.equal(ear.told.length, 1)
  assert.deepEqual([ear.told[0].byteLength, new Int16Array(ear.told[0])[0]], [2560, 16383])
  ear.port.onmessage({ data: { muted: true } })
  hear()
  assert.equal(new Int16Array(ear.told[1])[0], 0, 'the blocks go on: they are the clock of the voice model')
  ear.process([[]]) // a microphone that is not there yet
})

const names = messages => messages.map(({ type, id }) => (id === undefined ? type : `${type} ${id}`))

test('a reply gathers a little before it starts, and is played to its end', () => {
  const { send, sound, play, told } = mouth()
  send('segment', { id: '1' })
  sound(80)
  assert.equal(Math.max(...play(100)), 0)
  assert.deepEqual(told(), [])
  sound(80)
  assert.equal(play(50)[0], 0.5)
  assert.deepEqual(names(told()), ['sounds 1'])
  send('end', { id: '1' })
  play(200)
  assert.deepEqual(names(told()), ['silent', 'played 1'])
})

test('sound that comes too late is a gap, and an end that comes late is none', () => {
  const { send, sound, play, told } = mouth()
  send('segment', { id: '1' })
  sound(160)
  play(300)
  told()
  sound(160)
  play(100)
  const [gap] = told()
  assert.equal(gap.type, 'gap')
  assert.ok(gap.ms > 130 && gap.ms < 150, gap.ms)
  play(200)
  send('end', { id: '1' })
  play(20)
  assert.deepEqual(names(told()), ['silent', 'played 1'])
})

test('an interruption fades the voice out at once', () => {
  const { send, sound, play, told } = mouth()
  send('segment', { id: '1' })
  sound(1000)
  play(200)
  send('hush')
  const out = play(50)
  assert.ok(out[0] > 0.49 && out[0] < 0.5, 'no click')
  assert.equal(Math.max(...out.slice(480)), 0)
  told()
  send('segment', { id: '2' })
  sound(200)
  assert.equal(play(20)[0], 0.5, 'the next reply is not held up')
})

test('a reply that another one replaces is heard to its end, and holds nothing up', () => {
  const { send, sound, play, told } = mouth()
  send('segment', { id: '1' })
  sound(300)
  play(100)
  send('segment', { id: '2' }) // the model never says that the first has ended
  sound(300)
  send('end', { id: '2' })
  assert.equal(play(490).at(-1), 0.5)
  assert.deepEqual(names(told()), ['sounds 1', 'sounds 2'], 'to you it is one voice that goes on')
  play(20)
  assert.deepEqual(names(told()), ['silent', 'played 2'])
})

test('the replies of the next session have the same numbers', () => {
  const { send, sound, play, told } = mouth()
  send('segment', { id: '1' })
  sound(300)
  play(100)
  send('segment', { id: '1' })
  sound(300)
  send('end', { id: '1' })
  play(600)
  assert.deepEqual(names(told()), ['sounds 1', 'sounds 1', 'silent', 'played 1'])
})

test('nothing is heard of a reply that is taken back before it began', () => {
  const { send, sound, play, told } = mouth()
  send('segment', { id: '1' })
  sound(200)
  play(100)
  send('segment', { id: '2' })
  sound(80)
  send('retract', { id: '2' })
  sound(80) // it goes on coming
  send('end', { id: '2' })
  assert.equal(play(90).at(-1), 0.5)
  play(20)
  assert.equal(Math.max(...play(100)), 0)
  assert.deepEqual(names(told()), ['sounds 1', 'silent', 'played 2'])
})

test('a reply whose end nobody announces is over when it is whole, or after a second', () => {
  const { send, sound, play, told } = mouth()
  send('segment', { id: '1' })
  sound(200)
  send('whole')
  play(210)
  assert.deepEqual(names(told()), ['sounds 1', 'silent'])
  send('segment', { id: '2' })
  sound(200)
  play(1100)
  assert.deepEqual(names(told()), ['sounds 2'])
  play(200)
  assert.deepEqual(names(told()), ['silent'])
})

test('a page that opens within a reply plays the rest of it', () => {
  const { send, sound, play, told } = mouth()
  sound(200)
  send('end', { id: '7' })
  play(300)
  assert.deepEqual(names(told()), ['sounds 7', 'silent', 'played 7'])
  send('end', { id: '8' }) // nothing of it has reached this page
  assert.deepEqual(names(told()), ['played 8'])
})

test('the voice makes room while you speak over it', () => {
  const { send, sound, play } = mouth()
  const near = (a, b) => assert.ok(Math.abs(a - b) < 0.01, `${a} is not ${b}`)
  send('segment', { id: '1' })
  sound(2000)
  near(play(50).at(-1), 0.5)
  send('yours', { now: true })
  near(play(400).at(-1), 0.15)
  send('yours', { now: false }) // it was only "mm-hmm"
  near(play(400).at(-1), 0.5)
  send('yours', { now: true })
  send('hush')
  send('segment', { id: '2' })
  sound(200)
  near(play(100).at(-1), 0.5) // the answer is as loud as ever
})
