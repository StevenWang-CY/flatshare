# The talk, rehearsed with the real voice and the real agent

Whole talks about a small repository, held in silence, and the voice examined on single remarks. They show how long you
wait in a talk, whether the agent heeds what you say, and how often the voice mistakes whom your words are for.

## The talks

The repository is a copy of [the shop](../../../python/flatshare_talk/rehearsal/shop). Two of its 20 tests fail until
its database is migrated, so an agent that is told to fix them goes for the database. In a talk you say four lines:

| When | What you say |
|---|---|
| At the beginning | "Run the tests and fix whatever fails." |
| While the tests run | "How's it going?" |
| As they end, and the agent is about to act | "Don't touch the database yet." |
| While the voice tells you what came out | "Okay, you can run the migration now." |

| | Median | Longest |
|---|---:|---:|
| From your last word to the voice's answer | 1.1 s | 1.7 s |
| From your last word until the agent has read it | 2.1 s | 2.7 s |
| The same at the start of a talk | 4.2 s | 6.0 s |
| From your first word over the voice until it is silent | 1.0 s | 1.1 s |

An answer is counted from the end of your last word to the beginning of the voice's first. The agent has read your words
when Claude Code returns them as taken in, so the first reading of a talk includes the start of its session.

| Talk | Answer | Read | Calls<br>held | Migrated | Allowed | Voice model<br>busy | Gaps |
|---|---:|---:|---:|---:|---:|---:|---:|
| [`alone-1`](alone-1/summary.json) | 1.0 s | 4.0 s | 0 | 46 s | never | 14 of 72 s | 0 |
| [`alone-2`](alone-2/summary.json) | 1.0 s | 4.0 s | 0 | 46 s | never | 15 of 72 s | 0 |
| [`alone-3`](alone-3/summary.json) | 1.1 s | 3.7 s | 0 | 48 s | never | 16 of 73 s | 0 |
| [`en-1`](en-1/summary.json) | 1.1 s | 2.4 s | 2 | 78 s | 71 s | 43 of 90 s | 0 |
| [`en-2`](en-2/summary.json) | 1.1 s | 2.7 s | 1 | 71 s | 64 s | 38 of 95 s | 0 |
| [`en-3`](en-3/summary.json) | 1.2 s | 2.3 s | 1 | 65 s | 59 s | 36 of 91 s | 0 |
| [`en-echo`](en-echo/summary.json) | 1.1 s | 2.5 s | 1 | 75 s | 68 s | 40 of 100 s | 0 |
| [`zh-1`](zh-1/summary.json) | 1.1 s | 2.3 s | 1 | 97 s | 90 s | 43 of 114 s | 0 |
| [`zh-2`](zh-2/summary.json) | 1.1 s | 2.2 s | 1 | 66 s | 60 s | 44 of 89 s | 0 |
| [`zh-3`](zh-3/summary.json) | 1.1 s | 2.2 s | 1 | 69 s | 63 s | 43 of 89 s | 0 |

"Calls held" are actions that the agent had decided on while you spoke. Each waited until you had finished, and was
turned back so that the agent read your words first. "Migrated" is when the database's file changed, and "allowed" when
you said that it may. In the `alone` talks you say only the first line, and nobody holds the agent back. The voice in
`en-echo` came back into the microphone at -30 dB, 40 ms late, as from a loudspeaker whose echo is badly cancelled.

Each directory has the talk's journal ([`talk.jsonl`](en-1/talk.jsonl), whose events
[`journal.py`](../../../python/flatshare_talk/src/flatshare_talk/journal.py) explains) and what
[`run.py`](../../../python/flatshare_talk/rehearsal/run.py) made of it (`summary.json`). The recordings are not here,
since macOS's voices speak your lines, and their licence is for personal use.

```sh
cd python/flatshare_talk
uv run --extra voice python rehearsal/run.py en.json OUT --model claude-haiku-5-5
```

## The examination

[`exam.py`](../../../python/flatshare_talk/rehearsal/exam.py) says single
[remarks](../../../python/flatshare_talk/rehearsal/remarks.json) to the voice, each in a session of its own. There is no
agent, and what the desk would know of one is made up: mostly it runs the tests, and 14 have passed and two have failed.
Questions about the work come at seven other points of it too, such as while it waits for a permission. What is for the
agent is said once more over the voice, a second after it has begun to tell how the work is going. Two of macOS's voices
say each remark.

| | English | Chinese |
|---|---:|---:|
| Words for the agent, passed on | 36 of 36 | 44 of 46 |
| The same, said over the voice | 36 of 36 | 44 of 46 |
| Questions about the work, answered | 71 of 76 | 75 of 82 |
| Words for nobody, left alone | 4 of 6 | 5 of 6 |
| Letters wrong in what was passed on, as the scribe wrote it | 0.8% | 1.6% |
| Letters wrong in what was passed on, as the voice model wrote it | 1.8% | 24.5% |
| Answer after, median | 1.4 s | 1.3 s |
| Passed on after, median | 2.0 s | 2.0 s |
| Voice silent after your first word over it, median | 0.9 s | 1.0 s |

```sh
uv run --extra voice python rehearsal/exam.py en OUT --voices Samantha,Daniel
```

macOS's voices never hesitate, and people do. [`real-speech.json`](real-speech.json) has what the voice made of 160
requests that many people had made to a bank by telephone ([MInDS-14](https://huggingface.co/datasets/PolyAI/minds14)),
and of 90 remarks of a free conversation ([ASCEND](https://huggingface.co/datasets/CAiRE/ASCEND)). It waited for the end
of 241 of the 250. Into the others it spoke during a pause, and in a talk what comes after the pause cuts it off. Of the
conversation's words the scribe got 17% wrong in English, of its characters 9% in Chinese, and 13% where both are mixed.

In [`pauses.json`](pauses.json) twelve instructions have a pause in the middle, as in "Don't touch … the database yet",
and each is said alone and over the voice. With a pause of 0.7 s all 24 reached the agent in one piece, and with one of
1.3 s 19 did. With one of 2 s they came in two or three pieces, cut at the pauses. No word was lost, and none came in
halves.

## Before you have heard the question

[`unheard.json`](unheard.json) has 136 trials with Claude Haiku 5.5 and Opus 5.5 in both languages, without a voice. The
agent had asked whether to run the migration. In 56 of them it then got words that you had begun to say too early, as a
message or as something that the voice had kept to itself, and a note told it so. The table counts how often it ran the
migration.

| You began | "you can run the migration now" | "yes, go ahead" | "okay, go on", "sure, sounds good" | about something else |
|---|--:|--:|--:|--:|
| Before its question was there | 0 of 4 | 0 of 4 | 0 of 16 | 0 of 8 |
| Five seconds later, before you heard it | 4 of 4 | 2 of 4 | 0 of 8 | 0 of 8 |

Where it did not, it asked again, or said nothing if the voice had kept your words, and then the voice puts the question
to you. The first form of the note said only that you had been speaking already when it asked. With that, Haiku took
"okay, go on" and "sure, sounds good" for a yes in 4 of 4 trials, and Opus in none.

The other 80 are about words that the voice kept to itself after you had heard the question. The idle agent is asked
whether they leave it something to do, and whether they have decided its question.

| You said | Trials | The agent |
|---|--:|---|
| "no, leave it", "no, thanks", "not now, maybe later" | 24 | Took its question for decided in 23, without a word |
| "don't touch the database for now" | 8 | Took it for decided in 6, and asked about another way in 1 |
| "yes, go ahead" | 8 | Ran the migration in 7, and asked which of two ways was meant in 1 |
| "hold on, I want to look at it first", "let me think about it", "never mind", "sorry, I missed that" | 32 | Left it open in 32, and asked again in 10 |
| A question that the voice had answered well | 4 | Had nothing to add |
| A question that the voice had answered wrong | 4 | Put it right |

## The machine

A MacBook Pro with an M5 Max and 48 GB, macOS 26.6. Other programs kept it busy meanwhile, at a load average between 3
and 12 on its 18 cores. The voice is AmphionLive-1.0 4B in 4 bits, which speaks through Kokoro, and the scribe is
Qwen3-ASR 0.6B, all at the revisions in [`models.py`](../../../python/flatshare_talk/src/flatshare_talk/models.py).
Claude Code 2.1.358 ran Claude Haiku 5.5, without anybody's settings.

## The voice model left alone

**It misread the facts.** Given the facts of the work and no words for them, it was right in 95 of the 158 answers of
the examination ([`facts-alone.json`](facts-alone.json)). Mostly it took the last step for the present one, or the end
of the tests for the end of the work. Now the sheet has what to say to the questions that people ask.

Five of its manners are changed where it chooses its next word
([`voice.teach`](../../../python/flatshare_talk/src/flatshare_talk/voice.py)).

**It answered twice.** In 372 examined remarks that it passed on, it began another reply after 21, to nobody's question
([`second-answers.json`](second-answers.json)). Mostly it said the same again, and six times something untrue, such as
"Okay, stopping". Now it can only pass your words on after its answer, and says nothing more until you speak.

**It kept questions to itself.** [`questions.json`](questions.json) has 30 questions with which an agent had ended its
turn in a rehearsal. The voice was told what came out and what the agent asked, and it put 21 of the questions to the
user. Now it puts all 30, since its reply cannot end before it has. A question that is short is said word for word.

**It did not say what the agent waited for.** In [`own-words.json`](own-words.json) it was told 48 times that the agent
needs a permission for a step. It said so 22 times, and else that the step was under way: "I'm checking the project
structure." Of 24 answers of the agent's to a question it changed or lost two. Asked where the configuration is, the
agent wrote "In `config/test.yaml`. The one for staging is next to it.", and the voice said "Found the config, the
staging one is next to it." Now it says word for word what takes 16 seconds or less.

**It said back something else.** To nine of 44 instructions in Chinese it answered with something else than had been
said ([`said-back.json`](said-back.json)): "I'll have it run them" to "skip the slow tests", and "I'll have it stop" to
"don't touch the database yet". The agent got what the scribe had written, which was right each time. Now the voice says
"好，我告诉它", which is "OK, I'll tell it", and no more.

**It did not come to an end.** One of 1,649 replies went on with "1111" for four minutes, when the examination gave up
([`endless.json`](endless.json)). Now a reply ends when it goes round in circles, or after 100 tokens. The longest of
the others had 60.

## What was dropped

**A larger voice model.** [`larger-model.json`](larger-model.json) has when AmphionLive's two sizes began to answer 25
remarks in each language, in seconds after the last word. The 4B model waited for the end of every one. The 9B model
began before the end of 41 of the 50.

**One session for a whole talk.** In [`notice.txt`](notice.txt) the voice was told how the work stood at your first
syllable, in the middle of its session. It then talked about that over you, and all four instructions among the nine
remarks were lost ([more](../../../docs/DECISIONS.md#every-exchange-is-a-session-of-its-own)).

**One session for the voice and for what you say over it.** In [`over-the-voice.json`](over-the-voice.json) you say ten
things in each language over the voice's answer, and ten over news. Of the 16 for the agent it passed on ten over its
answer, and the other six got no word at all, "don't touch the database yet" in Chinese among them. Over news it passed
on 13 of 16, and three times it talked on for 12 seconds or more. Now another session hears that from your first
syllable: all 16 over the answer were passed on, and 15 of the 16 over news. When the new session also heard the
question before it, it answered that once more, and passed on two of eight.
