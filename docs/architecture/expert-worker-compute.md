# Bounded worker expert computation

An admitted [expert worker](expert-worker-control.md) accepts Execute (kind 10) and replies with Result
(kind 11). There is one operation per connection at a time. Every frame uses the bound session and a
strictly increasing ticket. Requests before Load, pipelined input during an operation, malformed data,
unowned experts and failed computation terminate the session and release its allocations.

The model adapter creates the executor before loading weights, so its fixed workspaces and CPU pool are
already present when live weight admission runs. The store publishes only admitted expert pointers and
their physical CPU/GPU locations. Model-specific format handling stays in the adapter's model directory.

Execute contains five little-endian uint32 values (layer, activation width, tokens, router picks, routed
row count), followed by `(expert ID, global row ID)` uint32 pairs and token-major IEEE FP32 activations.
There are at most eight tokens, eight picks per token and 64 routed rows. Only a worker's selected rows
are sent; global row `t * picks + k` identifies the original token/pick slot, including for sparse subsets.
Repeated rows or an expert selected twice by one token are refused. Activations must be finite. The
activation width is bounded by 16,384 and the expected result must fit the 2 MiB frame limit; the executor
also requires the model's actual width, routed-layer range, pick limit, expert IDs and admitted ownership.

Result starts with width/count (uint32), four uint64 host timings (total, prepare, submit, drain in µs),
and CPU/GPU row counts (uint32), a 48-byte prefix. Global row IDs and unweighted FP32 rows follow, in
request order. The receiver validates exact dimensions, count, row coverage/order and finite values before
publishing a result. The wire encodes fields explicitly; it sends neither native structs nor device pointers.

GLM uses its existing native CPU quantization/pool and grouped GPU kernels. CPU work overlaps GPU
submissions; each participating GPU has its own bounded workspace and copy stream. Results are published
after all CPU writers and GPU streams have drained. A failure on one GPU does not skip another GPU's
drain. Router weights and the final ordered reduction remain the coordinator's responsibility.

The worker's cards also compute rows of the experts in its RAM: each copies some of them into staging slots,
in launches of up to eight, while the CPU computes the others. How many of a token's RAM experts the CPU keeps
is a table made at start from the prices in `prefill/cpu_split.hpp`: the CPU's threads against the slowest
card's link, as the driver reports it, never timed. Between the same homes a token's split depends on its own
routes alone, so its rows are the same bits whatever else is in the request. Without a card, or with a
link the driver cannot name, the CPU computes every RAM expert. The slots are allocated by the first request
that needs them, inside the card's reserve, as the prompt path's workspaces are.

Which experts a text uses follows its subject, so the homes chosen at load fit no chat for long. While
generating, a worker counts the routes it computes, each layer apart and fading as its tokens pass, and lets a
RAM expert trade homes with a card expert of its layer once it is used clearly more, at most one trade a
request. The arriving expert's rows are computed on that card, from a slot of its own; behind the request, the
card expert's weights are copied to the RAM it leaves and the arrival moves from the slot into its home. The
next request for that layer waits until the trade is done. Trades stay inside one machine and between experts
of one size, so ownership, the placement report and every pool's size do not change. Prompt blocks are not
counted; they use the homes as they find them.

The CPU's and the cards' rows of one expert differ in their last bits, so with trades a request's rows depend
on the requests before it. The trades follow counts, never times: the same requests from the same start make
the same trades and return the same bits. `basalt worker --fixed-homes` keeps every expert where it was
loaded.

## Prompt blocks

A prompt block of up to 4,096 tokens runs on the cards alone, which return each token's weighted sum. A card's buffers grow
with the rows it runs and are kept for the next block. When a block's buffers do not fit beside a small reserve for the
kernels' scratch, the card runs it in 2, 4, 8 or more near-equal token ranges, one after another. The worker's log names
each new highest number of parts. A card without room for one token's rows fails the request, which ends the cluster.

A part has exactly the bits of a block of its own tokens. They can differ from the whole block's in the last bits, because
the kernels cut a product between processors where the row count puts it. So a prompt's output can depend on the free
memory of the worker cards, as it does on the block size.

## Requests and timing

A request is computed on the thread that received it. Beside it, one thread per connection looks at the socket every
few milliseconds without reading from it, to notice disconnect, pipelined input or the deadline, and sends due telemetry.
After an Execute the worker watches for the next request without sleeping for a few milliseconds, because a sleeping core
can take longer to wake than a token's rows take to compute; this keeps one core busy while a model generates, and none
while it is idle. Execute has a fixed 30-second operation budget.
Cancellation is cooperative; an already launched kernel finishes before its buffers or weights are released.
There is no reconnection, replay or partial result publication. Error code 5 identifies execution failure;
its detailed local error is not sent as an untrusted network string.

Diagnostic `worker-check --execute`, against a worker with `--fixed-homes`, loads assigned weights, selects owned experts from available CPU/GPU
pools in early/middle/late routed layers, and checks 1/2/4/8-token windows with identical input at every
position. Each row must match its one-token output bitwise. JSON records input/output hashes, row counts,
round-trip time and the executor's host stages. These timings are functional observations, not engine
throughput or separate CPU/GPU kernel timings. It closes and releases weights after the checks.

The [coordinator](expert-coordinator.md) connects this execution path to the existing serving loop.
Worker diagnostics retain `runtime_ready: false`; workers alone admit no full-model inference.
Real-model quality, full-length context acceptance and distributed throughput require their own evidence.
