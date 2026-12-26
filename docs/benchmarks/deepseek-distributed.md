# DeepSeek V4.1 Flash cluster benchmarks

The cluster used two Linux hosts connected by dedicated 25 GbE. Each host had two RTX 5060 Ti 16 GB GPUs set to 180 W per card. Host A had 64 GiB of installed RAM and host B had 96 GiB. The coordinator ran on host A. The model copies were on node-local NVMe except in the NAS test and the archived 128K run.

The tables report observed runs on these machines. The [current results](#current-results) use the published [DeepSeek 1214 UD-IQ1_M pack](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt). The [earlier results](#earlier-results-deepseek-1017) use UD-IQ1_M packs and older builds. The data file records the per-run timings, engine fingerprints, prompts or token-ID hashes, and expert pool budgets. [Benchmark data](deepseek-distributed.json)

## Current results

Revision `678aa793d` behind the HTTP API, with 4,096-token prompt blocks, three sessions, 131,080 context slots and vision on. No drafting. One run each, except the 11,000-token prompt:

| Test | Result |
| --- | --- |
| One chat: code, prose, health question | 27.5, 27.5, 27.9 tok/s |
| The same three chats at once | 15.4, 15.8, 16.1 tok/s |
| 11,000-token prompt, two runs | 704, 732 tok/s |
| 68,448-token prompt with three hidden codes | All three right, 866 tok/s, 79.5 s end to end |
| Follow-up to that prompt | 68,456 of 68,469 tokens reused, 0.6 s end to end |
| One request with two images | Both correct, 6.6 s end to end |
| Four such requests, three at once | All eight images correct, 15.2 to 20.4 s end to end |

Each chat generated 320 tokens at temperature 0. Each 11,000-token prompt was new and hid a code, and both codes were found. The least free memory during the 68,448-token prompt was 655 MiB on a worker GPU and 3,712 MiB on the coordinator GPU. No run reported a worker failure.

### Since the starting point

The engine alone, without the HTTP server, with 1,024-token blocks, two sessions, 32,768 context slots and no prompt reuse. Mean of two runs each, run in the order newest, oldest, oldest, newest:

| Test | `c179bd848`, starting point | `bd1c98fb5` | Change |
| --- | ---: | ---: | ---: |
| One chat, code | 17.7 tok/s | 26.3 tok/s | +49% |
| One chat, prose | 16.7 tok/s | 25.6 tok/s | +54% |
| One chat, health question | 14.7 tok/s | 27.3 tok/s | +85% |
| Two chats at once, code and prose, each | 11.0 tok/s | 20.0 tok/s | +81% |
| 16,384-token prompt | 312.0 tok/s | 551.4 tok/s | +77% |
| Time to first token of that prompt | 52.6 s | 29.8 s | -43% |
| Decode after 16,384 input tokens | 15.8 tok/s | 22.1 tok/s | +40% |

No run reported a worker failure, and each build repeated its own output exactly. The starting point's two prompt runs were 4% apart, at 305.5 and 318.5 tok/s; the newest build's were within 0.1%.

These builds came before the wider prompt blocks, and the chats and prompts differ from the ones above, so compare within a table only. Between the two builds came huge pages, a cheaper block protocol, RAM experts shared by the cards, experts that trade homes with use, and a worker thread that stays awake between layers. [How a worker shares and trades experts](../architecture/expert-worker-compute.md)

Decode speed depends on the subject, because each subject uses different experts. The share of expert rows computed on CPUs fell from 31% to 7% for code, 38% to 9% for prose and 49% to 7% for the health question. Host B's round trip per layer fell from 0.89 to 0.46 ms, 0.92 to 0.46 ms and 1.18 to 0.42 ms.

The two builds word most answers differently. They run some experts on different processors, and the CPU and the cards round differently. The KLD quality suite has not been run on this pack across the two hosts.

## Earlier results: DeepSeek 1017

UD-IQ1_M routed weights. Each long-prompt prefill median uses three distinct retrieval prompts with zero prompt reuse. Decode timings come from separate fixed-length output probes unless stated otherwise. The experiments used successive builds as the changes were developed.

| Model storage | Median 4,096-token prefill | Median time to first token | Fixed 64-token decode |
| --- | ---: | ---: | ---: |
| NAS | 102.46 tok/s | 40.04 s | 15.01 tok/s |
| Local NVMe | 190.76 tok/s | 21.53 s | 16.39 tok/s |

The storage comparison used the same binary and expert placement. All four responses matched token IDs. Measured Engram wait fell from 15–32 seconds to under 1 ms per retrieval.

| Deployment on NVMe | Median 16,384-token prefill | Median time to first token | Decode after 16,384 input tokens |
| --- | ---: | ---: | ---: |
| Original Basalt, host A | 322.97 tok/s | 50.94 s | 5.52 tok/s |
| Project Maya, host A | 357.76 tok/s | 45.80 s | 4.28 tok/s |
| Original Basalt, host B | 484.50 tok/s | 33.95 s | 9.78 tok/s |
| Project Maya, host B | 389.97 tok/s | 42.01 s | 4.41 tok/s |
| Distributed Basalt, initial placement | 287.81 tok/s | 56.98 s | 16.33 tok/s |
| Distributed Basalt, larger expert pools | 322.05 tok/s | 50.93 s | 17.02 tok/s |

The single-host runs used both GPUs and the same checkpoint bytes. All configurations answered the three retrievals correctly. The code probe used the same prompt and generated 64 tokens in each run. The original Basalt run on host A produced a different continuation. The later expert-pool trial uses the same four token-ID fixtures and changes RAM and VRAM placement together.

The archived cold 131,072-token retrieval returned the expected answer with no prefix reuse at 118.03 input tok/s, after 1,110.53 seconds of prefill. The cached follow-up exceeded the available budget by one token after accounting for eight reserved positions. In a separate DSpark trial at fixed placement, drafting moved code decode from 11.62 to 16.22 tok/s and moved 8K-prompt decode from 16.76 to 15.75 tok/s. The output token IDs matched in both pairs. The larger-pool four-client coding burst delivered 16.82 aggregate output tok/s with two decode slots and passed 24 of 24 hidden checks.

## Earlier results: DeepSeek 1214

UD-IQ1_M routed weights.

| Live API test | Result |
| --- | --- |
| 4,096-token cold retrieval | Correct answer, 227.5 input tok/s, 18.08 s to first text |
| 16,373-token cold retrieval | Correct answer, 321.1 input tok/s, 51.05 s to first text |
| Fixed 64-token decode | 17.0 output tok/s |
| Four simultaneous coding clients | Four completed, 16.82 aggregate output tok/s, 20 of 24 hidden checks passed |

The shortest-path completion omitted an import during the burst and reproduced the failure when run by itself. The benchmark uses the native API and a 32,768-slot serving configuration. The published 1214 pack's single-file format was checked before adapting its header for the tested engine. The original published file hash is in the data.

The vision build correctly identified two fresh images sent concurrently, one per decode slot, in 3.70 and 6.15 seconds end to end with zero cached prompt tokens. The text checks around the switch measured 225.3 and 221.5 input tok/s and 15.7 and 16.8 output tok/s, respectively. These are individual runs with different coordinator GPU expert budgets. The vision test set aside 3 GiB by reducing expert placement on that GPU.

[Distributed DeepSeek setup](../models/deepseek41.md#distributed-serving)
