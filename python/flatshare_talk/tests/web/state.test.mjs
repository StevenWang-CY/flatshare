// What the page makes of the journal's events.

import assert from 'node:assert/strict'
import { test } from 'node:test'

import { begin, take } from '../../src/flatshare_talk/web/state.js'
import { words } from '../../src/flatshare_talk/web/words.js'

const after = (...events) => events.reduce((s, [t, event, more]) => take(s, { t, event, ...more }), begin())
const step = (id, title) => ({ id, tool: 'Bash', title, detail: '', acts: true })

test('words go to the agent, and an arrow shows when it had them', () => {
  const s = after(
    [1, 'you.start'],
    [3.14, 'you.stop'],
    [3.2, 'words.send', { id: 1, turn: 1, text: 'Run the tests.', since: 2.5, at: 2.5, by: 'voice' }],
    [4.5, 'words.read', { id: 1 }],
    [6, 'words.send', { id: 2, turn: 0, text: 'All of them.', since: 6, at: 6, by: 'key' }])
  assert.deepEqual(s.words.map(({ said, read }) => [said, read]), [[2.5, 4.5], [6, null]])
  assert.equal(s.busy, true)
  assert.equal(s.spans[0].to, 2.5) // and your voice in the score ends with your last word
})

test('a call that waits for you and then runs is one step', () => {
  const s = after(
    [1, 'step.start', step('a', 'Apply the migration')],
    [1, 'step.wait', { id: 'a' }],
    [4, 'step.start', step('a', 'Apply the migration')],
    [9, 'step.stop', { id: 'a', ok: false }])
  assert.equal(s.steps.length, 1)
  assert.deepEqual([s.steps[0].state, s.steps[0].to], ['failed', 9])
  assert.deepEqual(s.spans.map(({ state, from, to }) => [state, from, to]), [['waits', 1, 4], ['failed', 4, 9]])
})

test('a call that was turned back never ran', () => {
  const s = after([1, 'step.start', step('a', 'Apply the migration')], [1.2, 'step.back', { id: 'a' }])
  assert.deepEqual([s.steps[0].state, s.spans[0].state, s.spans[0].to], ['back', 'back', 1.2])
})

test('the running time excludes the wait for permission and any speech after the click', () => {
  const s = after(
    [1, 'step.start', step('a', 'Run tests')],
    [2, 'agent.needs', { id: 'a', title: 'Run tests', detail: 'make test' }])
  const spans = () => s.spans.map(({ state, from, to }) => [state, from, to])
  assert.deepEqual(spans(), [['waits', 1, null]])
  take(s, { t: 42, event: 'you.click', id: 'a', allowed: true })
  assert.equal(s.steps[0].from, 42)
  assert.deepEqual(spans(), [['waits', 1, 42], ['runs', 42, null]])
  take(s, { t: 42, event: 'step.wait', id: 'a' })
  take(s, { t: 50, event: 'step.start', ...step('a', 'Run tests') })
  assert.equal(s.steps[0].from, 50)
  assert.deepEqual(spans(), [['waits', 1, 42], ['waits', 42, 50], ['runs', 50, null]])
})

test('a click cannot start a new span after withdrawal', () => {
  const s = after(
    [1, 'step.start', step('a', 'Run tests')],
    [2, 'agent.needs', { id: 'a', title: 'Run tests', detail: 'make test' }],
    [3, 'step.back', { id: 'a' }],
    [3, 'you.click', { id: 'a', allowed: true }])
  assert.equal(s.needs.length, 0)
  assert.equal(s.steps[0].state, 'back')
  assert.deepEqual(s.spans.map(({ state, from, to }) => [state, from, to]), [['back', 1, 3]])
})

test('each line stands where it began', () => {
  const s = after(
    [2, 'you.text', { turn: 1, since: 1, text: 'Run the test' }],
    [3, 'voice.text', { reply: 1, text: 'On it.' }],
    [4, 'words.send', { id: 1, turn: 1, text: 'Run the tests.', since: 2.4, at: 2.4, by: 'voice' }],
    [7, 'voice.text', { reply: 2, text: 'Eleven' }],
    [7.1, 'you.text', { turn: 2, since: 6, text: 'How is it going?' }], // written down after the answer has begun
    [7.2, 'voice.text', { reply: 2, text: 'Eleven have passed.' }],
    [9, 'words.send', { id: 2, turn: 0, text: 'Skip the slow ones.', since: 9, at: 9, by: 'key' }],
    [9, 'words.send', { id: 3, turn: 0, text: 'Skip the slow ones.', since: 9, at: 9, by: 'key' }])
  assert.deepEqual(s.lines.map(line => line.text),
    ['Run the tests.', 'On it.', 'How is it going?', 'Eleven have passed.', 'Skip the slow ones.', 'Skip the slow ones.'])
})

test('what the voice has kept is an aside until the agent takes it on, or you send it', () => {
  for (const by of ['aside', 'key']) {
    const s = after(
      [2, 'you.text', { turn: 1, since: 1, text: 'Run the tests' }],
      [3, 'voice.text', { reply: 1, text: 'Whenever you like.' }],
      [4, 'words.aside', { turn: 1, text: 'Run the tests.' }])
    assert.equal(s.lines[0].aside, true)
    take(s, { t: 6, event: 'words.send', id: 1, turn: 1, text: 'Run the tests.', since: 2, at: 2, by })
    take(s, { t: 7, event: 'words.read', id: 1 })
    assert.equal(s.lines.length, 2)
    assert.deepEqual([s.lines[0].aside, s.lines[0].words.read], [false, 7])
  }
})

test('what somebody has stopped has not failed', () => {
  const s = after([1, 'step.start', step('a', 'Run the tests')], [5, 'step.stop', { id: 'a', ok: null }])
  assert.deepEqual([s.steps[0].state, s.spans[0].state, s.spans[0].to], ['stopped', 'stopped', 5])
})

test('what the agent asks stays until that is over, whatever it writes meanwhile', () => {
  const s = after(
    [1, 'agent.done', { ok: true, text: 'They pass. Shall I push it?', asks: 'Shall I push it?', more: false }],
    [9, 'agent.say', { text: 'The server has stopped.', asks: '' }])
  assert.deepEqual([s.question, s.remark], ['Shall I push it?', 'The server has stopped.'])
  assert.equal(take(s, { t: 12, event: 'agent.settle' }).question, '')
})

test('its last message stays while it works, and makes way for other work', () => {
  const sends = id => ({ id, turn: 0, text: 'Go on.', since: id, at: id, by: 'key' })
  const s = after([1, 'words.send', sends(1)], [2, 'agent.say', { text: 'Two tests fail.', asks: '' }], [3, 'words.send', sends(2)])
  assert.equal(s.remark, 'Two tests fail.')
  take(s, { t: 4, event: 'agent.done', ok: true, text: 'I have fixed both.', asks: '', more: false })
  assert.equal(take(s, { t: 5, event: 'words.send', ...sends(3) }).remark, null)
})

test('a voice that cannot be reached is missed until it answers again', () => {
  const s = after([1, 'line.lost', { why: 'no model' }])
  assert.equal(s.lost, 'no model')
  assert.equal(take(s, { t: 2, event: 'line.ready', ms: 3 }).lost, null)
})

test('the agent is busy until its turn has ended, unless it has words of yours to read', () => {
  const sends = id => [id, 'words.send', { id, turn: 0, text: 'Run the tests.', since: id, at: id, by: 'key' }]
  const done = (t, more) => [t, 'agent.done', { ok: true, text: 'They run.', asks: '', more }]
  assert.equal(after(sends(1), done(5, true)).busy, true)
  const s = after(sends(1), [2, 'step.start', step('a', 'Run the tests')], done(5, false))
  assert.deepEqual([s.busy, s.steps[0].state, s.result.text], [false, 'runs', 'They run.'])
  assert.equal(take(s, { t: 9, event: 'agent.say', text: 'They have finished.', asks: '' }).busy, true) // of its own accord
})

test('a reply grows in place, and a permission goes away once it is answered', () => {
  const s = after(
    [1, 'voice.start', { reply: 1, turn: 0 }],
    [1, 'voice.text', { reply: 1, text: 'Eleven' }],
    [2, 'voice.text', { reply: 1, text: 'Eleven have passed.' }],
    [3, 'voice.stop', { reply: 1, cut: false }],
    [4, 'agent.needs', { id: 'a', title: 'Push', detail: 'git push' }],
    [5, 'you.click', { id: 'a', allowed: true }])
  assert.deepEqual(s.lines.map(line => line.text), ['Eleven have passed.'])
  assert.deepEqual([s.needs, s.spans.at(-1).to], [[], 3])
})

test('both languages say everything', () => {
  assert.deepEqual(Object.keys(words('zh')).sort(), Object.keys(words('en')).sort())
  for (const [name, text] of Object.entries(words('zh'))) assert.equal(typeof text, typeof words('en')[name], name)
  assert.deepEqual(Object.keys(words('zh').ended), Object.keys(words('en').ended))
})
