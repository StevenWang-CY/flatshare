# Decisions

The choices the design rests on, each with its reason and its cost. [ARCHITECTURE.md](ARCHITECTURE.md) shows where each
one lives, and the [report](REPORT.md) has the measurements behind them.

## The room for a call is made in the engine's scheduler

A waiting turn needs KV cache that running requests hold, and steps that carry little else. A gateway sees neither. An
earlier version of Flatshare tried it from there: it followed the course of each call and held agents' requests back
before a turn. The running ones kept the cache, and the slowest replies took as long as without it. Only aborting
running work helps from outside, and that throws the work away.

*Cost:* each vLLM release needs its own patches, checked against its scheduler.

## vLLM is patched at the build and never forked

The build applies the patches to a copy of the installed scheduler and loads the result with `--scheduler-cls`. The
installed package stays as released, and with every switch off the schedules are vLLM's. The two main rules are proposed
to vLLM, and what it merges leaves the patches.

*Cost:* the build refuses a vLLM version it has no patches for.

## The agents' queue gives a share, without a deadline

Serving the least left first starves a session that lost its context. A deadline on the wait was the first answer. It
works until the requests that reach it take most of the prefill. The queue then falls back towards arrival order, and
the caches help less. A share of the prefill bounds what the oldest requests cost, whatever their number.

*Cost:* under heavy load the longest wait grows, to 15 minutes at 40 sessions in simulation.

## The CPU tier is vLLM's own, written through

A context of 16,000 tokens loads from host memory in 0.5 s and takes 3.3 s to compute. vLLM's `OffloadingConnector`
keeps the copies, so Flatshare has no transfer code. Written through, it already holds what a preemption takes, and a
preemption copies nothing. Eviction stays least recently used: in simulation, even knowing when each agent returns
shortens the median resume by less than a tenth.

*Cost:* host memory of about four times the KV cache.

## A client's class comes from its key

The gateway maps a key to a tenant and its class, and removes every header and field with which a client could set its
own priority or cache salt, or name another tenant's session. Requests past a bound are refused at once with
`Retry-After`, so nothing waits in a queue without an end. A call's turns are bounded too, far above what the voice
worker takes on, because a call must never be refused halfway.

*Cost:* one more hop, 0.12 ms at the median.

## KV cache stays on its GPU

The nodes are joined by 1 Gb/s, slower than computing a prompt again. A session therefore stays on its node, and one
that has to move computes its context there. A turn whose node fails before the first word is sent once more to the
other node. After the first word it is not, since the caller would hear a second reply.

## With two cards, both calls share one and the other is a warm spare

Both calls beside agents on one card, with more agents on the other, served 34% more than a card for each kind of work.
Splitting the calls over the cards left too many replies late. The second card keeps its speech models loaded and takes
over within a turn. While it carries a call, its agents wait, for 120 s at most.

*Cost:* the spare runs fewer agents than it could, which is a third of the gain.

## Nothing but the gateway listens

The hosts are shared. The engine and the speech models serve on Unix sockets that only their user can enter, in a
network namespace of their own. Between hosts, each socket has an SSH key that can reach it and do nothing else. A check
at every deployment fails on any other listener. On a node whose kernel refuses network namespaces, it accepts the
engine's internal loopback ports.

*Cost:* other processes of the same user can still reach the sockets.

## A release is immutable and held to its profile

A release is unpacked beside the ones before it with a manifest of everything in it, checked, and switched to by moving
one link. It switches back by itself when a check fails. The hardware profile states every setting the engine must run
with, and an engine that starts with another is stopped.

*Cost:* a change to the engine's settings restarts it, about 100 s without it.
