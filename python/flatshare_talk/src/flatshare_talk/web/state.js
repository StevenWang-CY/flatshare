// The journal's events (journal.py) as what the page shows. The page keeps no state of its own about the work.

const PAUSE = 0.64 // the silence after which the ear (ear.py) is sure that you have stopped

export const begin = () => ({
  talk: null,
  model: '', // the agent's
  lines: [], // the conversation: who, its number, since when, the text, and of yours the words for the agent, or that it was an aside
  steps: [], // what the agent did, newest last
  needs: [], // the permissions that it needs
  words: [], // your words for the agent: when you had said them, and when it had read them
  spans: [], // the score: a lane, from, to (null while it lasts), and what it is
  busy: false, // the agent works: from your words to the end of its turn
  remark: null, // what it has written last
  question: '', // what it asks you, until that is over
  result: null, // while it does not work, how its last turn ended
  lost: null, // why there is no voice
})

const last = (list, test) => list.findLast(test)

const open = (s, lane, t, more) => s.spans.push({ lane, from: t, to: null, ...more })
const shut = (s, test, t) => { const span = last(s.spans, span => span.to === null && test(span)); if (span) span.to = t }

// The line of your turn, or of the voice's reply, with this number. Each stands where it began. What you type has none.
function line(s, who, number, since) {
  const old = number && last(s.lines, line => line.who === who && line.number === number)
  if (old) return old
  const line = { who, number, since, text: '' }
  s.lines.splice(s.lines.findLastIndex(other => other.since <= since) + 1, 0, line)
  return line
}

const works = s => { s.busy = true; s.result = null }
const writes = (s, e) => { s.remark = e.text || s.remark; s.question = e.asks || s.question }

function starts(s, step, t) {
  step.state = 'runs'
  step.from = t
  shut(s, span => span.id === step.id, t)
  open(s, 'agent', t, { id: step.id, title: step.title, state: 'runs' })
}

export function take(s, e) {
  const { t } = e
  const step = e.id && last(s.steps, step => step.id === e.id)
  switch (e.event) {
    case 'talk.open': s.talk = e; break
    case 'talk.language': s.talk = { ...s.talk, language: e.language }; break
    case 'you.start': open(s, 'you', t); break
    case 'you.text': line(s, 'you', e.turn, e.since).text = e.text; break
    case 'you.stop': shut(s, span => span.lane === 'you', t - PAUSE); break
    case 'voice.start': open(s, 'voice', t); break
    case 'voice.stop': shut(s, span => span.lane === 'voice', t); break
    case 'voice.text': line(s, 'voice', e.reply, t).text = e.text; break
    case 'words.send': {
      const words = { id: e.id, said: e.at, read: null }
      s.words.push(words)
      Object.assign(line(s, 'you', e.turn, e.since), { text: e.text, words, aside: false })
      if (!s.busy && e.by !== 'aside') s.remark = null // an aside may be about its last message
      works(s)
      break
    }
    case 'words.aside': Object.assign(line(s, 'you', e.turn, t), { text: e.text, aside: true }); break
    case 'words.read': s.words.find(words => words.id === e.id).read = t; break
    case 'step.start': {
      if (!e.by) works(s) // a subagent's step may come after the agent's last message
      const current = step ?? { ...e, to: null, print: null }
      if (!step) s.steps.push(current)
      starts(s, current, t)
      break
    }
    case 'step.wait':
      step.state = 'waits'
      last(s.spans, span => span.id === e.id).state = 'waits'
      break
    case 'step.back':
      Object.assign(step, { state: 'back', to: t })
      last(s.spans, span => span.id === e.id).state = 'back'
      shut(s, span => span.id === e.id, t)
      break
    case 'step.print': step.print = e; break
    case 'step.stop':
      Object.assign(step, { state: e.ok ? 'done' : e.ok === null ? 'stopped' : 'failed', to: t })
      last(s.spans, span => span.id === e.id).state = step.state
      shut(s, span => span.id === e.id, t)
      break
    case 'agent.open': s.model = e.model; break
    case 'agent.say': works(s); writes(s, e); break
    case 'agent.settle': s.question = ''; break
    case 'agent.needs':
      s.needs.push(e)
      if (step) last(s.spans, span => span.id === e.id).state = 'waits'
      break
    case 'you.click':
      s.needs = s.needs.filter(need => need.id !== e.id)
      if (step && step.to === null && e.allowed) starts(s, step, t)
      break
    case 'agent.done':
      writes(s, e)
      s.busy = e.more
      s.result = e.more ? null : e
      break
    case 'line.lost': s.lost = e.why; break
    case 'line.ready': s.lost = null; break
  }
  return s
}
