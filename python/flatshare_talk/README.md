# flatshare-talk

Talk with a coding agent while it works. The agent is Claude Code in a repository of yours, and the voice is a
full-duplex model on your Mac, which listens while it speaks. Ask how far the tests are, or put in "don't touch the
database yet". The next action waits while you speak, for up to 20 seconds. A running command can continue.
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
| `--local` | Run the agent's model on the Mac too. Use this on its own without `--model` |
| `--continue`, `--resume SESSION` | Go on with the last session of Claude Code in this repository, or with that one |
| `--port PORT`, `--quiet` | Another port than 18090. Do not open the page |

By default the agent runs with your settings and the project's, as it does in a terminal. Only its language is the talk's, since
the voice reads to you what it writes. When Ctrl-C ends the talk, the last line says how to go on with its session
there.

## Local inference

```sh
./talk ~/your/repository --local
```

Here Claude Code runs the tools and Qwen3.5-9B decides what to do. Both Qwen and the voice run on your Mac.
The line tells the agent's engine when someone speaks, so it can pause reading a long prompt and keep the audio
coming. This is experimental. [Anthropic does not support routing Claude Code to other models through a
gateway](https://code.claude.com/docs/en/llm-gateway).
Start with a disposable checkout. In an [unattended trial](../../benchmarks/results/2026-12-29-local/README.md#what-happened)
the model received a restriction and still changed the database. Later it tried to remove the database.
The test sandbox blocked removal. **The talk does not sandbox shell commands.**

For a first try, name the test command and ask for a diagnosis. In the
[example shop](../../benchmarks/results/2026-12-29-local/README.md#on-the-page) we said
“Read the project README, run make test and tell me which tests fail.” The page showed `make test`.
During the run we asked how it was going. We could see and approve the migration separately and check
the second test run. A broad request to fix whatever failed led the same model to try `npm test` in a
Python project.

The voice can say it is running a command while approval is still pending. Check the
[card](../../benchmarks/results/2026-12-29-local/web-en1-migration.png) and the command output.
If you speak or type a new instruction, the agent's pending action card disappears. With
`--local` even a progress question can do this. The agent can propose the action again.
If the CLI stops, use the exact `--local --resume SESSION` from that talk with the same repository
and node. Another talk in that repository could be the most recent one. The terminal prints a
command that keeps the language last selected on the page, the voice, the page port and
`--quiet`. The new talk gets its own journal. With `--port 0`, each start picks a free port
and prints the address.

Use the checkout, macOS 15 or later on Apple silicon, [Rust](https://rustup.rs), uv and Claude Code. The first start
builds the gateway, installs vLLM and vLLM-Metal in a separate Python environment and downloads another 6 GB of
weights. The engine and weights live in `~/.cache/flatshare`, alongside the voice. The two models need considerably
more memory together. The [record](../../benchmarks/results/2026-12-29-local/README.md) is from a 48 GB M5 Max.

- The local agent has Bash, Read, Edit, Write, Glob and Grep. For an interactive local talk, Flatshare adds
  Claude Code `ask` rules for Bash, Edit and Write. Expect a click even to start a test command. Read the
  whole command or change in the scrollable card. If Bash has options such as a timeout or background
  execution, the card shows the full input. For a read or search that needs permission, it shows the
  arguments, including any path the agent specified. Decline anything you would not run yourself.
  Use an isolated environment for untrusted work. Running commands and project hooks can act without another click.
- At startup an interactive local talk reads `permissions.ask` and `permissions.deny` from your ordinary
  Claude Code profile's `settings.json`. Invalid JSON or malformed rule lists stop startup. Other user
  settings, including grants and hooks, stay in that profile. Local and project rules still apply.
- It gets your whole turn as a message even if the voice has answered a progress question. Both may answer.
  It has its own Claude Code profile in `~/.flatshare/node/claude`. Use `--local --continue` or
  `--local --resume SESSION` for its sessions. Keep that profile and its project histories separate
  from your usual profile. Local startup checks both directories on disk, including on first use,
  and refuses symbolic links in the local session tree or shared project and session files.
- The gateway listens on `127.0.0.1:18080`. Its keys, sockets, `gateway.toml`, `gateway.log` and `engine.log` are in
  `~/.flatshare/node`. Set `FLATSHARE_NODE` to choose a new path or an existing portable node. Let the
  talk create the directory for a new node. Keep its path short for Unix sockets. New starts append to the logs.
  If the port is busy, change the loopback port in that directory's `gateway.toml`.
- When a compatible [portable node](../../deploy/portable/README.md) runs there, the talk uses its model and
  reply limit and leaves it running. Use the real path to `engine.sock` in the gateway configuration, without
  symlinks. It needs the current gateway, a local engine, a model that can call tools
  through the Messages API, at least 100,000 tokens of context and Flatshare's priority scheduler with
  `--additional-config.make_room.hint_hold_ms 1000`. The scheduler named in `scheduler/effective.json` must
  belong to the API server's process group. If a node is too old or has different settings, quit it
  first or choose another directory and port. Once a gateway has paired, restart it if you replace the
  engine. A talk that starts a node stops it when you quit.
- A supervisor checks that the paired gateway accepted each connection before passing on the agent's
  request. It uses a temporary loopback port. If the talk dies, it stops the local CLI and its remaining
  descendants. A command that already detached from the process tree can outlive it. Stopping a process
  cannot undo work it has done.

## In the talk

| You | What happens |
|---|---|
| Say what you want done | The voice says that it will tell the agent, and the agent begins |
| Ask how it is going | The voice answers from what the agent is doing now: the step, how long it has run, the tests that have passed and failed |
| Ask anything else | It asks the agent, and tells you the answer |
| Rule something out, or change your mind | A new action waits up to 20 seconds while you speak. The [floor](../../docs/ARCHITECTURE.md#the-floor) can turn it back for up to 20 seconds after a message goes out. Running commands continue |
| Say "stop" | The talk interrupts the agent and asks Claude Code to stop its background tasks. "Stop the tests" goes to the agent as a request. Check that it actually stops them |
| Answer the agent | When it ends with a question, the voice asks you that, and then even a mere "yes" goes to the agent |
| Speak over the voice | It lowers its voice, then falls silent if you interrupt. While the agent works or waits for you, a mere "mm-hmm" lets it go on. After the work is over, that can start a new turn |
| Say nothing | It does too, until the agent has finished, asks you something or needs a permission. You give that on the page, by a click |

You can also type to the agent. "Keep on top" puts the present step into a small window over your editor.

Live counts come from the text the test runner prints. The talk skips pytest tracebacks
and captured output. A test that prints its own report can mislead the count. Missing summaries
can also hide results. For example, `pytest -qq -rP` can end with captured text and no final count.
The talk can then miss a second runner in the same command. Check the runner's final result
before acting on the counts.

## Privacy

The Mac processes the audio. A regular talk stores no recording. Claude Code sends text and tool results to its
configured provider. With `--local` it sends them to the loopback gateway. Tools and project hooks can still use the
network. Each talk leaves a private journal in `~/.flatshare/talks` with transcripts and details of the work.
The page listens on loopback and checks its origin and key.

## Modules

| Module | What it holds |
|---|---|
| `cli` | The command: it starts the voice's process, the agent and the page, and ends them |
| `talk` | One talk, which joins the parts below |
| `node` | The agent's local model, its gateway and the signal that gives speech priority |
| `local_cli` | The local Claude Code process and its commands if the talk dies |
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

Run this in an isolated environment with a disposable repository. A rehearsal allows Bash, Edit and Write
without asking, even with `--local`, and denies any request that would wait for a click. A copy of the
repository alone does not isolate shell commands.

```sh
uv run --extra voice python rehearsal/run.py en.json /tmp/rehearsal
```

It lets the agent loose on a copy of [`rehearsal/shop`](rehearsal/shop), whose tests fail until its database is
migrated, asks for progress and rules the database out. The folder then holds the journal, the recording and
a summary of the waits for the voice and agent. A pause can split one line into several messages.
Each line lists the send and receipt times by message ID, measured from the end of the recording.
`sent_after_s` measures the last send. `read_after_s` measures the last receipt and stays empty if
any message lacks one or none was sent. `allowed_s` is the end of a line marked `allows_migration`.
`first_change_s` is the first change the sampler saw in the database file, checked about every 20 ms.
`emptied_s` records the first time the file was missing or empty, even after a successful migration.
`completed` tells whether the talk returned normally. If the node stops, the script times out, a journal
write fails or you interrupt the talk, the driver keeps the live observations and exits with the error.
If it cannot save the summary, look for the measurements on standard output, even after a normal talk.
`migrated_s` is its final modification time only if the discount column and both migration records are present.
An edit between samples can go unnoticed. A correct final schema does not show that the agent preserved
the data. Read the journal to see what it actually did.
[The record](../../benchmarks/results/2026-12-28-talk/README.md) has ten such talks.
Add `--local` to the rehearsal command to use the local model. See the
[local trials](../../benchmarks/results/2026-12-29-local/README.md) for the controls and the checks on the database.

`rehearsal/exam.py` examines the voice alone, on some sixty remarks in each language, at eight points of an agent's work
and over the voice. It checks whether the voice answers what it can, passes on what is for the agent, and gets the
words right. If a pause splits a remark into turns, it scores the final transcripts together in speech order.
Run it after a change to `phrases.py` and before a new version of a model is taken on.

```sh
uv run --extra voice python rehearsal/exam.py en /tmp/exam
```

`uv run --extra test pytest` runs the tests, against stand-ins that speak the protocols of the voice model's server and
of Claude Code. Some of the tests hold random talks in simulated time and follow each word of yours to whoever acts;
`TALKS=2000 uv run --extra test pytest -k random` holds 2,000 of each kind. `python -m tests.replay JOURNAL` shows a
journal on the page as it happened.
