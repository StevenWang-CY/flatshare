// The page itself, in a stand-in for a browser.

import assert from 'node:assert/strict'
import { test } from 'node:test'

import { browser } from './browser.mjs'

const { document, $, told, ears, tracks, says } = await browser()
const happens = (t, event, more) => says({ type: 'event', of: { t, event, ...more } })
const begins = (t, id, title, by = '') => happens(t, 'step.start', { id, tool: 'Bash', title, detail: '', acts: true, by })
const words = (t, id, text) => happens(t, 'words.send', { id, turn: id, text, since: t, at: t, by: 'voice' })
const done = (t, text, asks = '') => happens(t, 'agent.done', { ok: true, text, asks, more: false })
const starts = async () => { await $.welcome.querySelector('button').click() }

says({ type: 'past', now: 1, events: [{ t: 0, event: 'talk.open', repo: '/r/shop', agent: 'Claude Code', voice: 'AmphionLive 4B', language: 'en', at: 0 }] })

test('it says what there is to do, and the tab says how it goes', () => {
  assert.equal($.repo.textContent, 'shop')
  assert.match($.welcome.textContent, /Claude Code is ready to work here.*Start talking/)
  assert.equal(document.title, 'Flatshare · shop')
  assert.equal($.now.textContent, 'Nothing runs')
  words(1, 1, 'Run the tests.')
  assert.equal(document.title, 'Thinking · shop')
  begins(2, 'a', 'Run the tests')
  assert.equal(document.title, 'Run the tests · shop')
})

test('what runs on after the last message can be stopped', () => {
  words(9, 2, "Don't touch the database yet.")
  happens(10, 'words.read', { id: 2 })
  done(12, 'Understood. The tests still run.')
  assert.match($.now.textContent, /Run the tests.*Understood/)
  $.stop.click()
  assert.deepEqual(told.splice(0), [{ type: 'stop' }])
  happens(14, 'step.stop', { id: 'a', ok: false })
  assert.equal($.stop.disabled, true)
})

test('what the agent asks is shown until that is over, whatever goes on', () => {
  const asks = 'Shall it use `staging.toml`?'
  const read = 'Shall it use staging.toml?'
  const card = `Waits for your answer${read}`
  words(20, 3, 'Build the login page.')
  begins(22, 't', 'Build the login page')
  done(25, `A subagent builds it. ${asks}`, asks)
  begins(26, 's', 'Read routes.py', 'sub-1')
  assert.deepEqual([$.yours.textContent, document.title], [card, 'Waits for your answer · shop'])
  assert.equal($.yours.querySelector('code').textContent, 'staging.toml')
  happens(27, 'step.stop', { id: 's', ok: true })
  happens(28, 'step.stop', { id: 't', ok: true })
  assert.equal($.now.textContent, `A subagent builds it. ${read}`) // and nobody says that it is done
  // The agent looks at something that the voice had kept.
  happens(30, 'words.send', { id: 4, turn: 4, text: 'Is anything uncommitted?', since: 27, at: 28, by: 'aside' })
  assert.match($.now.textContent, /^ThinkingA subagent builds it/)
  done(31, '')
  assert.equal($.yours.textContent, card)
  happens(40, 'agent.settle')
  assert.equal($.yours.textContent, '')
  assert.match($.now.textContent, /^DoneA subagent builds it/)
})

test('a microphone that takes the place of a muted one is muted', async () => {
  await starts()
  $.mic.click()
  assert.equal($.mic.textContent, 'Unmute')
  tracks.at(-1).onended() // the headset is unplugged
  assert.match($.welcome.textContent, /The microphone is gone/)
  assert.deepEqual(told.splice(0), [{ type: 'left' }])
  await starts()
  assert.equal(ears.length, 2)
  assert.deepEqual(ears[1].got.at(-1), { muted: true })
})
