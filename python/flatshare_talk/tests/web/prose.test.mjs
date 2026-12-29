// The agent's messages, as the page reads them.

import assert from 'node:assert/strict'
import { test } from 'node:test'

import { inline, prose } from '../../src/flatshare_talk/web/prose.js'

const code = text => ({ tag: 'code', parts: [text] })
const li = (...parts) => ({ tag: 'li', parts })

test('code and strong words within a line', () => {
  assert.deepEqual(inline('**Run `make test`**, see [the README](README.md) or 2 * 3.'), [
    { tag: 'b', parts: ['Run ', code('make test')] }, ', see ', 'the README', ' or 2 * 3.'])
  assert.deepEqual(inline('a `b'), ['a `b'])
})

test('a message as its blocks', () => {
  assert.deepEqual(prose('All 20 tests pass.\nNothing else changed.\n\n## Changes\n- `shop.db` has one\n  more column\n- none\n\n1. Commit?\n\n2. Push?\nYour turn.'), [
    { tag: 'p', parts: ['All 20 tests pass.\nNothing else changed.'] },
    { tag: 'h3', parts: ['Changes'] },
    { tag: 'ul', parts: [li(code('shop.db'), ' has one\nmore column'), li('none')] },
    { tag: 'ol', parts: [li('Commit?'), li('Push?')] },
    { tag: 'p', parts: ['Your turn.'] }])
})

test('steps are numbered on, whatever stands between them', () => {
  assert.deepEqual(prose('1. Run:\n```\nmake\n```\n2. Look.').map(({ tag, start }) => [tag, start]),
    [['ol', undefined], ['pre', undefined], ['ol', 2]])
})

test('a block of code is left alone', () => {
  assert.deepEqual(prose('Run:\n```sh\nmake  **all**\n\n# done\n```\nThen look.'), [
    { tag: 'p', parts: ['Run:'] },
    { tag: 'pre', parts: ['make  **all**\n\n# done'] },
    { tag: 'p', parts: ['Then look.'] }])
  assert.deepEqual(prose('```\nnever closed'), [{ tag: 'pre', parts: ['never closed'] }])
  assert.deepEqual(prose(''), [])
})
