# DeepSeek V4.1 Flash cluster benchmarks

The cluster used two Linux hosts connected by dedicated 25 GbE. Each host had two RTX 5060 Ti 16 GB GPUs set to 180 W per card. Host A had 64 GiB of installed RAM and host B had 96 GiB. The coordinator ran on host A. The checkpoint used UD-IQ1_M routed weights. The model copies were on node-local NVMe except in the NAS test and the archived 128K run.

The tables report observed runs on these machines. Each long-prompt prefill median uses three distinct retrieval prompts with zero prompt reuse. Decode timings come from separate fixed-length output probes unless stated otherwise. The data file records per-case timings, recorded engine fingerprints, token-ID fixture hashes and the resource snapshot for the largest expert pools. The 1017 experiments used successive builds as the changes were developed. [Benchmark data](deepseek-distributed.json)

## DeepSeek 1017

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

## DeepSeek 1214

| Live API test | Result |
| --- | --- |
| 4,096-token cold retrieval | Correct answer, 227.5 input tok/s, 18.08 s to first text |
| 16,373-token cold retrieval | Correct answer, 321.1 input tok/s, 51.05 s to first text |
| Fixed 64-token decode | 17.0 output tok/s |
| Four simultaneous coding clients | Four completed, 16.82 aggregate output tok/s, 20 of 24 hidden checks passed |

The shortest-path completion omitted an import during the burst and reproduced the failure when run by itself. The benchmark uses the native API and a 32,768-slot serving configuration. The published 1214 pack's single-file format was checked before adapting its header for the tested engine. The original published file hash is in the data.

The vision build correctly identified two fresh images sent concurrently, one per decode slot, in 3.70 and 6.15 seconds end to end with zero cached prompt tokens. The text checks around the switch measured 225.3 and 221.5 input tok/s and 15.7 and 16.8 output tok/s, respectively. These are individual runs with different coordinator GPU expert budgets. The vision test set aside 3 GiB by reducing expert placement on that GPU.

[Distributed DeepSeek setup](../models/deepseek41.md#distributed-serving)
