# flatshare-talk

Talk with a coding agent while it works. The agent is Claude Code in a repository of yours, and the voice is a
full-duplex model on your Mac, which listens while it speaks. Ask how far the tests are, or put in "don't touch the
database yet", and the agent has read it before its next action.
[ARCHITECTURE.md](../../docs/ARCHITECTURE.md#the-talk) says how the parts work together.

## Start

```sh
./talk ~/your/repository
```

It needs a Mac with Apple silicon, 6 GB of free memory, [uv](https://docs.astral.sh/uv/getting-started/installation),
and [Claude Code](https://code.claude.com/docs/en/setup), signed in. The first start installs its Python packages and
downloads 7 GB of models, and macOS looks through the new libraries, which takes it some minutes. If the download breaks
off, the next start goes on from there. Later starts take 10 to 20 seconds. The page opens in your browser and asks for
the microphone. It is tested in Chrome and Edge, which cancel the voice's echo, so you need no headset.

| Option | Meaning |
|---|---|
| `--language zh` | Speak Chinese. The page can change the language too, and the next talk begins in the one you spoke last |
| `--voice serena` | Another voice than `ryan` |
| `--model MODEL` | The agent's model, as Claude Code takes it |
| `--continue`, `--resume SESSION` | Go on with the last session of Claude Code in this repository, or with that one |
| `--port PORT`, `--quiet` | Another port than 18090. Do not open the page |

The agent runs with your settings and the project's, as it does in a terminal. Only its language is the talk's, since
the voice reads to you what it writes. When Ctrl-C ends the talk, the last line says how to go on with its session
there.

## In the talk

| You | What happens |
|---|---|
| Say what you want done | The voice says that it will tell the agent, and the agent begins |
| Ask how it is going | The voice answers from what the agent is doing now: the step, how long it has run, the tests that have passed and failed |
| Ask anything else | It asks the agent, and tells you the answer |
| Rule something out, or change your mind | The agent reads it at once. A command that runs goes on, and nothing else starts before |
| Say "stop" | What runs is ended, in the background too, and the agent asks what next. "Stop the tests" ends the tests alone: the agent sees to that |
| Answer the agent | When it ends with a question, the voice asks you that, and then even a mere "yes" goes to the agent |
| Speak over the voice | It lowers itself, and falls silent if you mean it. "Mm-hmm" does not stop it |
| Say nothing | It does too, until the agent has finished, asks you something or needs a permission. You give that on the page, by a click |

You can also type to the agent. "Keep on top" puts the present step into a small window over your editor.

## Privacy

Your voice is heard, understood and written down on the Mac, and no sound is stored. Claude Code sends the agent what
you said in writing. The journal of each talk is a file in `~/.flatshare/talks` that only you can read. The page is on
the loopback address and opens with the key in its address alone.

## Modules

| Module | What it holds |
|---|---|
| `cli` | The command: it starts the voice's process, the agent and the page, and ends them |
| `talk` | One talk, which joins the parts below |
| `journal` | The events, and what each means |
| `line`, `ear` | The conversation with the voice model, and the detector of your speech |
| `voice`, `models`, `hub` | The voice's process, the models at the revisions it uses, and how they are downloaded |
| `speech`, `scribe` | How the voice sounds, and what you say in writing |
| `floor` | When the agent may act |
| `agent`, `minutes` | Claude Code, and how much each of its agents knows of what was said |
| `asked`, `printout` | What it asks you, until that is over, and what can be counted in a test run's output |
| `desk`, `phrases` | The sheet that tells the voice how the work stands and what to say of it, and its words in both languages |
| `cues` | What words tell by themselves: a question, a mere "stop", a mere "okay" |
| `page`, `web/` | The page |
| `rehearse` | A talk without a person |

## Rehearse

A rehearsal holds a real talk in silence. macOS speaks your lines into files, they take the microphone's place, and the
voice's answers are recorded instead of played.

```sh
uv run --extra voice python rehearsal/run.py en.json /tmp/rehearsal
```

It lets the agent loose on a copy of [`rehearsal/shop`](rehearsal/shop), whose tests fail until its database is
migrated, asks for progress and rules the database out. The folder then holds the journal, the recording and a summary:
when each answer began, when the agent had read your words, and when the database changed.
[The record](../../benchmarks/results/2026-12-28-talk/README.md) has ten such talks.

`rehearsal/exam.py` examines the voice alone, on some sixty remarks in each language, at eight points of an agent's work
and over the voice: does it answer what it can, pass on what is for the agent, and get the words right? Run it after a
change to `phrases.py`, and before a new version of a model is taken on.

```sh
uv run --extra voice python rehearsal/exam.py en /tmp/exam
```

`uv run --extra test pytest` runs the tests, against stand-ins that speak the protocols of the voice model's server and
of Claude Code. Some of the tests hold random talks in simulated time and follow each word of yours to whoever acts;
`TALKS=2000 uv run --extra test pytest -k random` holds 2,000 of each kind. `python -m tests.replay JOURNAL` shows a
journal on the page as it happened.
