# Expert worker bootstrap control

`basalt worker --listen IPv4:PORT --model PACK --resources JSON --host ID` accepts one coordinator connection.
`basalt worker-check --connect IPv4:PORT --model PACK --resources JSON --host ID` checks that connection and
closes it. Endpoints are numeric IPv4; a listener can use port zero and reports the assigned port as JSON.
The host ID selects the worker's intended share of the deterministic main-expert placement. The resource
snapshot is the same schema used by [expert placement](expert-placement.md).

This bootstrap checks identity and framing. It loads no expert weights, reserves no RAM/VRAM and emits
`runtime_ready: false`. It accepts no inference requests. The worker exits after Close, EOF, an error or a
deadline; it installs no persistent service. Run it on the intended private machine interconnect. Session
identity correlates a connection; it is not peer authentication or encryption.

Every frame starts with 40 bytes. Integers are unsigned little-endian; no compiler struct is sent directly.

| Byte offset | Size | Field |
| --- | ---: | --- |
| 0 | 8 | ASCII `BASALTX1` |
| 8 | 2 | Protocol version, 1 |
| 10 | 2 | Kind: Hello 1, Welcome 2, Ping 3, Pong 4, Close 5, Closed 6, Error 7 |
| 12 | 4 | Payload byte count, at most 2 MiB |
| 16 | 16 | Nonzero connection session identity |
| 32 | 8 | Execution ticket, at most 2^61 − 1 |

Hello and Welcome require ticket zero and a 148-byte identity payload. Ping/Pong require nonzero tickets;
Close/Closed require nonzero tickets and an empty payload. Error has a four-byte error code and can identify
the handshake's zero ticket. Unknown kinds, versions, invalid lengths and zero sessions are rejected before
payload allocation. A failed receive publishes no partial frame. Callers abandon the connection after any
frame or I/O error; a partial stream is never resynchronized.

The identity payload is four SHA-256 digests, a four-byte host ID, an eight-byte owned expert count and an
eight-byte raw owned expert byte count:

- The actual 64 KiB pack header.
- The actual metadata section, including geometry and clamp metadata.
- The adapter's actual layout identity followed by the canonical expert catalog. GLM hashes length-prefixed
  main and next-n layouts; the catalog hashes sorted set/layer/expert keys and blob sizes.
- The canonical sorted main-expert owner map, including destination host and GPU ordinal (`0xffffffff` is RAM).

The canonical catalog prefixes its entry count with uint64 and encodes each entry as three uint32 values
(set, layer, expert) and one uint64 size. Its first 32 bytes are the adapter's layout digest. The owner map
prefixes a uint64 entry count and encodes each entry as five uint32 values (set, layer, expert, host, GPU).
Thus paths and input list order do not affect identity. Actual metadata/layout changes are detected even if
the container header was not refreshed. This is not a full weight-payload hash verification or actual memory
admission; converted payload verification and runtime worker loading remain separate gates.

The client generates a fresh session, sends Hello and requires the same identity in Welcome. Subsequent
requests must have that session and strictly increasing tickets. The worker echoes Ping bytes as Pong and
acknowledges Close as Closed. Errors identify identity (1), session (2), sequence (3) or message (4) rejection.
No untrusted error string is logged from the network. A stale/foreign response or changed payload fails the
client. Neither endpoint reconnects or silently retries a rejected request.

The platform socket seam uses nonblocking I/O, readiness polling and absolute deadlines. A receive shares
one deadline across header and body; partial progress cannot extend it. Bootstrap operations have a fixed
30-second budget. `shutdown()` can interrupt pending I/O; its driver must join before close, move or buffer
reuse. Sockets are not inherited by children. Small messages use TCP_NODELAY. Linux writes suppress SIGPIPE
per call, and nonblocking connect checks SO_ERROR after readiness. The implementation includes Linux and
Winsock bodies; platform details remain outside the engine.

The native check exchanges 0, 1, 128 KiB, 1 MiB and 2 MiB payloads, recording complete round-trip times.
These are functional control checks, not inference or transport throughput benchmarks. Expert loading,
actual memory admission and the execution backend will extend this bootstrap before inference readiness.
