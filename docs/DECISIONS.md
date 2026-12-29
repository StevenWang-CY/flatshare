# Decisions

The choices the design rests on, each with its reason and its cost. [ARCHITECTURE.md](ARCHITECTURE.md) shows where each
one lives. The measurements are in the [report](REPORT.md) for the service, and for the talk in its
[record](../benchmarks/results/2026-12-28-talk/README.md).

## The talk

### One model listens and speaks at once

The usual voice agent is a chain: a recognizer, a language model, a speech model. It takes turns, so it has to guess
when you have finished, and it is deaf while it speaks. AmphionLive hears and speaks in the same step of 80 ms. When to
answer, when to fall silent and what a mere "mm-hmm" is are for the model to say, and no timer has to be tuned.

*Cost:* it understands less than a large model. So it gets a small task: answer from the sheet, or pass your words on.

### Every exchange is a session of its own

A session that lasts as long as the talk fills its context, and must be told what the agent does. Told while you speak,
the model talked about the news over you, and in a trial of nine remarks it lost all four instructions. Now a session
begins at your first syllable with a sheet as its instructions, and ends after the answer. The model reads the sheet's
200 to 400 tokens while you speak, an answer is as old as the question, and between two exchanges the GPU is free.

News gets a session of its own, and so does what you say over the voice. A model that has just been cut off listens
badly. Of 16 things said to the agent over an answer it passed on ten, and "don't touch the database yet" got no word in
Chinese. Another session, which hears you from your first syllable, passed on all 16.

*Cost:* the voice knows how the work stands and what you last told the agent, and nothing else of the talk. The agent
has all of it.

### The desk finds the words for how the work stands

Asked how the work goes, with the facts before it, the voice model answers fluently and often wrongly. The agent was
changing a file: "It's running the tests now." The tests were running: "Yes, the tests are done." So the desk writes the
facts, and next to them what to say to the questions that people ask, in the words in which they ask them: "How's it
going?", "Is it done?", "Did the tests pass?" The model learns from examples and hardly from rules, so it answers other
questions like these too. The examination asks 79 at eight points of an agent's work, and 64 of them are not on the
sheet. The voice was right in 146 of 158 answers, and in 95 with the facts alone.

News is told in the same way. What takes 16 seconds or less, the voice says word for word: that the agent needs a
permission, and most of what it answers and asks. In its own words it told of a permission in 22 of 48 cases, and else
said that the step was under way. A longer report it puts into its own words, and well.

*Cost:* its answers sound alike, and a new kind of fact needs its words in both languages. Chinese questions that end in
"没有", such as "跑完没有？" ("has it ended?"), it takes for the agent's whatever the sheet says, and the agent answers them
some seconds later.

### The model decides, and a recognizer writes

The voice model passes your words on in its own writing, and that is poor. Names come out as other words, above all in
Chinese with English in it, as people speak about code, and now and then it writes what you said before. So its text is
not used. What counts is that it passes something on: the line has kept the sound of your turn, and the agent gets what
Qwen3-ASR makes of it. In the examination about 1% of its letters are wrong. Of the voice model's, 2% are in English and
a quarter in Chinese. For "skip the slow tests" it wrote "why is it so slow?".

It follows that a turn reaches the agent once and whole, however often the model passes it on. What the model keeps to
itself, right or wrong, goes along as an aside.

What it says back comes from the same hearing. In nine of 44 Chinese cases that was something else than had been said:
"OK, I'll have it run them" to "skip the slow tests". So in Chinese it says "OK, I'll tell it", and no more.

*Cost:* 1 GB of memory, a tenth of a second for a turn, and an agent that also reads the questions which the voice has
answered. In Chinese only the page shows what was understood.

### A turn gets one answer

The model speaks whenever it likes, and now and then it went on after its answer, to nobody's question. In the
examinations that happened after 21 of 372 calls. Mostly it said the same again, and six times something untrue: "Okay,
stopping", with nothing stopped. At other times it said the call aloud instead of making it. And one answer in 1,600
never came to an end: it went on with "1111" for four minutes. So a reply ends when it goes round in circles. After its
answer the model can only pass your words on, and then, as after news, it is silent until you speak again.

*Cost:* a model that would correct itself is not heard.

### An action waits for your words

A running command may already have changed a file. The [floor](ARCHITECTURE.md#the-floor) checks an
action before it starts and again after a click. A call to `Read`, `Glob` or `Grep` can pass the speech
check. The shell can do more than its first word suggests, so even `cat` counts as an action. The agent
also gets to reconsider words the voice answered itself, in case those words were meant for it.

A bare "stop" interrupts the agent and asks Claude Code to stop its background tasks. Check that they
ended. The model handles "stop the tests", "if one fails, stop" and a "stop it" that answers its question.

*Cost.* The agent sometimes decides on an action twice. A call can wait up to 20 seconds for speech.
A sent message can turn it back for up to 20 seconds more while Claude Code has yet to acknowledge it.

### A word counts for what its speaker knew

The agent's action does not count if it was chosen without your words. The same goes for you. "Great", said to the first
half of a report, is no yes to the question in its second half. So while the agent works or waits for you, a mere word
is for nobody, unless a question is the last thing that you have heard, give or take a second. You do hear it: left
alone the voice model kept 9 of 30 such questions to itself. Now a short one is said word for word, and the news of a
long one cannot end before it has asked.

What you say in more words always reaches the agent. It learns, too, if you had begun before its last message was there,
or before you had heard its question, and that such words are no approval. In 32 trials with real agents none took them
for one, not even "yes, go ahead". If you could have read the question on the page, only what can mean nothing else
counts: "you can run the migration now" did in 4 of 4 trials, and "sure, sounds good" in none. The wording matters: told
only that you had been speaking already, Claude Haiku took "okay, go on" for a yes.

Its question is the one with which its turn ends, or its answer to you. What it wonders about as it works is for itself.
The question is open until a message of yours reaches the agent. The voice also keeps answers to itself, and then the
agent says whether they have decided the question: a "no, leave it" has, and a "hold on, I want to look at it first" has
not. That is noted in one place, and the page, the sheet and the news all go by it. A click covers the action that you
had before your eyes. If the voice kept your question to itself before the click, the card stays open.
A new message to the agent withdraws its pending action. In local mode that can be a progress question too.

*Cost:* a mere "yes" to a question that you have only read on the page does not count. You hear the question, and a
"yes" to that does.

### The agent is the Claude Code you have

By default it runs with your settings, your permissions and your account, and you can continue in a terminal. An
agent of Flatshare's own would know none of that. The talk adds three hooks, messages that are read at once, and a few
lines on how to write for somebody who listens: in the language they speak, and what came out first.

*Cost:* another agent needs another [`agent.py`](../python/flatshare_talk/src/flatshare_talk/agent.py).

### The local agent uses the portable node

With `--local`, Claude Code sends the same Messages requests to the gateway. The same floor still sees its tools,
and the desk still follows the work. The agent gets a separate profile so that a local session stays with the node
that ran it. The local model is [Qwen3.5-9B in four bits](../THIRD-PARTY.md#the-talk).

We give the local agent Bash, Read, Edit, Write, Glob and Grep. In [two replays](../benchmarks/results/2026-12-29-local/README.md#the-first-request)
this cut the first prompt from 11,980 tokens to 5,220. With these tools, sending a short greeting first made
the real request faster but took longer overall in all eight pairs. We send the first request as it comes.

The voice can hear a progress question and an instruction as one turn. In one rehearsal it answered the
question, and the whole turn reached the agent in a tool refusal. The model retried the call, ignored the
instruction and changed the database. In local mode every turn that survives the usual checks for silence and
nods now goes to the agent as a user message. That can bring a second answer to a progress question.

In [six of the first eight comparisons](../benchmarks/results/2026-12-29-local/README.md#the-shop) the agent
wrote to the database before permission. Asking it to wait in the opening instruction worked once in English
and failed in Chinese. In an interactive local talk we therefore ask Claude Code to bring Bash, Edit and Write
to the page. A command can do much more than its name suggests. The person who can see it decides. Even a
test command costs a click. In the [page trials](../benchmarks/results/2026-12-29-local/README.md#on-the-page)
we could inspect the actual migration before approving it. Even that click grants only the command
shown. In an unattended repeat the model ran more commands after a successful migration, including
one that emptied the file. The final schema and all 20 tests passed after it rebuilt the database.
The rehearsal therefore keeps checking for a missing or empty file after the first change.

AmphionLive runs outside vLLM. The scheduler cannot see its audio blocks, but it already knows how to hold prefill
when a caller announces a turn. The line sends that signal over the private socket. Each signal expires, even if
the talk is killed. Already running commands and decoding both go on. The line stops renewing when both
sides fall silent. Keeping the hold through every listening pause could spend the entire budget before
a fourth remark. Giving later remarks a fresh budget can make a waiting prompt take longer.
[Four repeated remarks](../benchmarks/results/2026-12-29-local/README.md#reading-long-prompts-alongside-speech)
show the trade-off.

*Cost:* a long instruction can wait while the voice answers. A small model can also read a correctly transcribed
instruction and fail to follow it. The [local trials](../benchmarks/results/2026-12-29-local/README.md) measure both.

### The voice model is AmphionLive, on its authors' own server

The voice has to hear in short blocks, pass your words on with a tool call, and fit beside everything else on a Mac.
AmphionLive hears 80 ms at a time, was trained to delegate, and takes 5 GB with its speech. It is the 4B model: the 9B
one began to speak over the user in 41 of 50 remarks, where the 4B one never did. vLLM-Metal serves a full-duplex model
too, MiniCPM-o 4.5 through vLLM-Omni ([guide](https://docs.vllm.ai/projects/vllm-metal/en/latest/omni/)). That one takes
in a second at a time, runs in half precision, and calls no tools.

Flatshare fetches the server's code at one commit and changes no file of it. Five things it does differently at run
time: the model [gives one answer, and ends it](#a-turn-gets-one-answer), it [says short news word for
word](#the-desk-finds-the-words-for-how-the-work-stands), it [keeps no news and no question to
itself](#a-word-counts-for-what-its-speaker-knew), it [says "OK, I'll tell it" in Chinese and no
more](#the-model-decides-and-a-recognizer-writes), and Chinese is spoken by Kokoro's Chinese edition, with English
sounds for English words, because the server's own Kokoro reads those letter by letter. The server has a process of its
own, so nothing the agent or the page does can delay it.

*Cost:* a new version is taken on by hand, after an examination and a rehearsal.

### The models come in pieces, over many connections

The voice is 7 GB, and two of its files have more than 2 GB each. With Hugging Face's own downloader they would be one
line of code. But where a line is slow it goes down to a single connection, and when that breaks off, the file begins
anew at the next start. One first start spent 39 minutes on a file of 0.3 GB, and failed. On that line one connection
brought 0.14 MB a second, and 64 of them up to 3.3.
[`hub.py`](../python/flatshare_talk/src/flatshare_talk/hub.py) asks for 64 pieces at a time and goes on where one broke
off, at the next start too. It keeps a file only if its bytes have the published sum.

*Cost:* 200 lines of our own, where a good line would need none of them.

## The service

### The room for a call is made in the engine's scheduler

A waiting turn needs KV cache that running requests hold, and steps that carry little else. A gateway sees neither. An
earlier version of Flatshare tried it from there: it followed the course of each call and held agents' requests back
before a turn. The running ones kept the cache, and the slowest replies took as long as without it. Only aborting
running work helps from outside, and that throws the work away.

*Cost:* each vLLM release needs its own patches, checked against its scheduler.

### vLLM is patched at the build and never forked

The build applies the patches to a copy of the installed scheduler and loads the result with `--scheduler-cls`. The
installed package stays as released, and with every switch off the schedules are vLLM's. The two main rules are proposed
to vLLM, and what it merges leaves the patches.

*Cost:* the build refuses a vLLM version it has no patches for.

### The agents' queue gives a share, without a deadline

Serving the least left first starves a session that lost its context. A deadline on the wait was the first answer. It
works until the requests that reach it take most of the prefill. The queue then falls back towards arrival order, and
the caches help less. A share of the prefill bounds what the oldest requests cost, whatever their number.

*Cost:* under heavy load the longest wait grows, to 15 minutes at 40 sessions in simulation.

### The CPU tier is vLLM's own, written through

A context of 16,000 tokens loads from host memory in 0.5 s and takes 3.3 s to compute. vLLM's `OffloadingConnector`
keeps the copies, so Flatshare has no transfer code. Written through, it already holds what a preemption takes, and a
preemption copies nothing. Eviction stays least recently used: in simulation, even knowing when each agent returns
shortens the median resume by less than a tenth.

*Cost:* host memory of about four times the KV cache.

### A client's class comes from its key

The gateway maps a key to a tenant and its class, and removes every header and field with which a client could set its
own priority or cache salt, or name another tenant's session. Requests past a bound are refused at once with
`Retry-After`, so nothing waits in a queue without an end. A call's turns are bounded too, far above what the voice
worker takes on, because a call must never be refused halfway.

*Cost:* one more hop, 0.12 ms at the median.

### KV cache stays on its GPU

The nodes are joined by 1 Gb/s, slower than computing a prompt again. A session therefore stays on its node, and one
that has to move computes its context there. A turn whose node fails before the first word is sent once more to the
other node. After the first word it is not, since the caller would hear a second reply.

### With two cards, both calls share one and the other is a warm spare

Both calls beside agents on one card, with more agents on the other, served 34% more than a card for each kind of work.
Splitting the calls over the cards left too many replies late. The second card keeps its speech models loaded and takes
over within a turn. While it carries a call, its agents wait, for 120 s at most.

*Cost:* the spare runs fewer agents than it could, which is a third of the gain.

### Nothing but the gateway listens

The hosts are shared. The engine and the speech models serve on Unix sockets that only their user can enter, in a
network namespace of their own. Between hosts, each socket has an SSH key that can reach it and do nothing else. A check
at every deployment fails on any other listener. On a node whose kernel refuses network namespaces, it accepts the
engine's internal loopback ports.

*Cost:* other processes of the same user can still reach the sockets.

### A release is immutable and held to its profile

A release is unpacked beside the ones before it with a manifest of everything in it, checked, and switched to by moving
one link. It switches back by itself when a check fails. The hardware profile states every setting the engine must run
with, and an engine that starts with another is stopped.

*Cost:* a change to the engine's settings restarts it, about 100 s without it.
