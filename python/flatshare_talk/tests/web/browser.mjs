// As much of a browser as the page needs, to open it as it is.

import { readFileSync } from 'node:fs'

const WEB = new URL('../../src/flatshare_talk/web/', import.meta.url)
const ALONE = ['img', 'input', 'link', 'meta'] // elements that nothing ends

class Element {
  constructor(tagName, ownerDocument) {
    const classes = new Set()
    const classList = { toggle: (name, on) => { on ? classes.add(name) : classes.delete(name) }, contains: name => classes.has(name) }
    Object.assign(this, { tagName, ownerDocument, classList, children: [], dataset: {}, disabled: false, own: '' })
  }
  get textContent() { return this.own + this.children.map(child => child.textContent).join('') }
  set textContent(text) { this.children = []; this.own = text ?? '' }
  append(...nodes) { this.children.push(...nodes.map(node => (typeof node === 'string' ? { textContent: node } : node))) }
  appendChild(node) { this.append(node); return node }
  replaceChildren(...nodes) { this.textContent = ''; this.append(...nodes) }
  querySelectorAll(what) {
    const wanted = what === '[id]' ? node => node.id : node => node.tagName === what
    return this.children.flatMap(child => (child instanceof Element ? [...(wanted(child) ? [child] : []), ...child.querySelectorAll(what)] : []))
  }
  querySelector(what) { return this.querySelectorAll(what)[0] ?? null }
  getContext() { return {} }
  click() { if (!this.disabled) return this.onclick() }
}

// The document that index.html describes.
function read(html) {
  const document = new Element('document')
  const open = [document]
  for (const [, ends, tag, attributes] of html.matchAll(/<(\/?)([a-z][a-z0-9]*)([^>]*)>/g)) {
    if (ends) { open.pop(); continue }
    const element = open.at(-1).appendChild(new Element(tag, document))
    for (const [, name, value] of attributes.matchAll(/([a-z-]+)(?:="([^"]*)")?/g)) element[name] = value ?? true
    if (!ALONE.includes(tag)) open.push(element)
  }
  document.documentElement = document.querySelector('html')
  document.body = document.querySelector('body')
  document.createElement = tag => new Element(tag, document)
  document.defaultView = { requestAnimationFrame: () => 0, cancelAnimationFrame() {} }
  return document
}

// The page is open, and `says` tells it what the talk would. What it answers is in `told`.
export async function browser() {
  const document = read(readFileSync(new URL('index.html', WEB), 'utf8'))
  const told = [], ears = [], tracks = []
  let socket
  const globals = {
    document,
    window: globalThis,
    location: { hash: '#key', origin: 'http://127.0.0.1:18090', href: 'http://127.0.0.1:18090/' },
    getComputedStyle: () => ({ getPropertyValue: () => '' }),
    matchMedia: () => ({ matches: false, addEventListener() {} }),
    setInterval: () => 0,
    WebSocket: class {
      static OPEN = 1
      readyState = 1
      constructor() { socket = this }
      send(message) { if (typeof message === 'string') told.push(JSON.parse(message)) }
    },
    AudioContext: class {
      audioWorklet = { addModule: async () => {} }
      createMediaStreamSource() { return { connect: node => node } }
      async resume() {}
      close() {}
    },
    AudioWorkletNode: class {
      got = []
      port = { postMessage: message => this.got.push(message) }
      constructor(_, name) { if (name === 'ear') ears.push(this) }
      connect(node) { return node }
    },
    navigator: {
      mediaDevices: {
        async getUserMedia() {
          const track = { stop() {} }
          tracks.push(track)
          return { getAudioTracks: () => [track], getTracks: () => [track] }
        },
      },
    },
  }
  for (const [name, value] of Object.entries(globals)) Object.defineProperty(globalThis, name, { value, configurable: true })
  await import(new URL('page.js', WEB))
  const $ = Object.fromEntries(document.querySelectorAll('[id]').map(node => [node.id, node]))
  return { document, $, told, ears, tracks, says: message => socket.onmessage({ data: JSON.stringify(message) }) }
}
