# flatshare-proto

The types that cross a process boundary, each defined once: the service classes, the session id, the headers and body
fields that the gateway reads, sets and removes, and the lifecycle events. [PROTOCOL.md](../../docs/PROTOCOL.md) gives
the contract.

`schema/` holds the JSON Schemas generated from them, which the Python packages' tests read. After changing a type run
`make schema`, or a test fails. `testdata/events.jsonl` pins the wire format of each event.
