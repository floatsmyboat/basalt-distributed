# DeepSeek V4.1 Flash cluster benchmarks

The cluster used two Linux hosts connected by dedicated 25 GbE. Each host had two RTX 5060 Ti 16 GB GPUs set to 180 W per card. Host A had 64 GiB of installed RAM and host B had 96 GiB. The coordinator ran on host A. The model copies were on node-local NVMe except in the NAS test and the archived 128K run.

The tables report observed runs on these machines. The [current results](#current-results) use two DeepSeek 1214 packs: a community pack with UD-IQ2_XXS routed weights and the [published UD-IQ1_M pack](#the-published-ud-iq1_m-pack), which is smaller. The [earlier results](#earlier-results-deepseek-1017) use UD-IQ1_M packs and older builds. Compare results on the same pack only. The data file records the per-run timings, engine fingerprints, prompts or token-ID hashes, and expert pool budgets. [Benchmark data](deepseek-distributed.json)

## Current results

UD-IQ2_XXS pack, revision `bd1c98fb5`, mean of two runs, no drafting and no prompt reuse, 32,768 context slots:

| Test | Result |
| --- | ---: |
| One chat, code | 23.7 tok/s |
| One chat, prose | 22.7 tok/s |
| One chat, health question | 25.0 tok/s |
| Two chats at once, code and prose | 17.2 tok/s each |
| 16,384-token prompt | 488.7 tok/s, 33.6 s to first token |
| Decode after 16,384 input tokens | 18.4 tok/s |

Each chat generated 160 tokens at temperature 0. No run reported a worker failure.

The same revision behind the HTTP API, with vision on and 262,152 context slots, one run each:

| Live API test | Result |
| --- | --- |
| One chat: code, prose, health question | 22.3, 22.0, 23.9 tok/s |
| Two chats at once: code, prose | 16.5, 17.0 tok/s |
| 84,350-token cold retrieval | Correct answer, 558.0 input tok/s, 151.4 s end to end |
| Follow-up to that prompt | 84,352 of 84,369 tokens reused, 0.5 s end to end |
| Two fresh images at once | Both correct, 122 tokens each at 16.6 and 20.8 tok/s |

### Wider prompt blocks

`678aa793d` reads prompts in blocks of 1,024, 2,048 or 4,096 tokens. These are HTTP API runs on the UD-IQ2_XXS pack with vision on. Each 11,000-token prompt was new and hid a code. Every code was found, and no run reported a worker failure.

| Prompt block | 11,000-token prompt, alone | Beside a generating chat | That chat's longest pause | Least free memory on a worker GPU |
| --- | ---: | ---: | ---: | ---: |
| 1,024 | 576, 583 tok/s | 445 tok/s | 7.8 s | 1,050 MiB |
| 2,048 | 652, 670, 668 tok/s | 503 tok/s | 6.9 s | 858 MiB |
| 4,096 | 728, 731 tok/s | 554 tok/s | 6.2 s | 608 MiB |

Every speed is one run. The sizes ran one after another, each on a fresh start, not in alternation. Prompts that repeat one word or line put more rows on a few experts, and left 731 MiB free at 2,048 and 365 MiB at 4,096.

With 4,096-token blocks, three sessions and 131,080 context slots, one run each:

| Test | Result |
| --- | --- |
| 68,589-token prompt with three hidden codes | All three right, 852 tok/s, 81.6 s end to end |
| Follow-up to that prompt | 68,599 of 68,612 tokens reused, 0.9 s end to end |
| 68,646-token prompt cancelled at 40 s and sent again | 36,864 tokens reused, 81.1 s for both together |

At every block size, an 11,000-token prompt cancelled during its read and sent again went on from where it stopped (9,216 to 11,032 tokens reused), and a 5,500-token chat that had lost its slot came back from RAM in 0.3 s. At 2,048 and 4,096, one request with two images and four such requests at once were all answered correctly.

#### Worker GPUs short of memory

A worker GPU without room for a block runs it in parts. For this test another program took memory on all three worker GPUs until about 500 MiB was free on each, before the first prompt:

| Prompt, 4,096-token blocks | 500 MiB free | Normal memory, two starts |
| --- | ---: | ---: |
| 12,589 tokens of text | 645 tok/s | 704, 705 tok/s |
| 9,016 tokens, one word repeated | 567 tok/s | 708, 708 tok/s |
| 8,415 tokens, one line repeated | 455 tok/s | 685, 687 tok/s |

Blocks ran in up to 64 parts, with no worker failure. The two normal starts returned identical text and log probabilities. The short run found the code in the text prompt but worded the rest of that answer differently; its other two answers matched word for word. Its first-token log probabilities differed by 0.001 to 0.013. That is rounding: on two real layers, 0.5 to 0.8% of the values differed, by about 1e-8 of the output in all, and each part had exactly the bits of a separate block of its size.

The block sizes, the 68,000-token prompts and the images were measured before blocks could run in parts. With parts, 11,000-token prompts read at 728 and 720 tok/s with 4,096-token blocks. One-chat and two-chat decode speed and the [quality check](#quality) were not run again for this revision.

### The published UD-IQ1_M pack

The same chats, prompt and settings on the published 1214 pack, mean of two runs each, run in the order newest, oldest, oldest, newest:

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

### What each change added

Every session alternated builds on the UD-IQ2_XXS pack with the same prompts and expert placement. Compare rows within a session only.

| Prompt session, 16,384 tokens | Prefill | Time to first token | Fixed 64-token decode |
| --- | ---: | ---: | ---: |
| 1: `c179bd848`, starting point | 253.0 tok/s | 64.9 s | 13.1 tok/s |
| 1: `d60c32a11`, cheaper block protocol and huge pages | 323.3 tok/s | 50.8 s | 13.8 tok/s |
| 2: `d60c32a11` | 323.7 tok/s | 50.7 s | 13.8 tok/s |
| 2: `8f950ee94`, every registration on a huge page | 484.1 tok/s | 33.9 s | 13.7 tok/s |

| Decode session, tok/s | Code | Prose | Health | Two chats, each | After 16,384 tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3: `8f950ee94` | 16.4 | 14.6 | 12.6 | 9.7 | 13.7 |
| 3: `068174789`, cards share the RAM experts | 18.1 | 16.9 | 15.4 | 11.9 | 16.1 |
| 4: `068174789` | 18.0 | 16.9 | 15.4 | 12.0 | 16.1 |
| 4: `ffa00499d`, experts trade homes with use | 18.0 | 18.6 | 17.8 | 14.7 | 17.0 |
| 5: `068174789` | 17.9 | 16.8 | 15.4 | 11.9 | 15.9 |
| 5: `ffa00499d` | 17.9 | 18.4 | 17.8 | 14.7 | 17.0 |
| 5: `bd1c98fb5`, worker thread stays awake | 23.7 | 22.7 | 25.0 | 17.2 | 18.4 |

With A for the older build and B for the newer, sessions 1, 3 and 4 ran as ABBA, BAAB and BAAB. Session 2 ran BAB. Session 5 ran the newest build first and last, with one run of each older build between. The decode sessions changed 16,384-token prefill by at most 3%.

Decode speed depends on the subject, because each subject uses different experts. Between `8f950ee94` and `bd1c98fb5`, the share of expert rows computed on CPUs fell from 37% to 7% for code, 46% to 11% for prose and 56% to 7% for the health question. Host B's round trip per layer fell from 0.99 to 0.54 ms, 1.11 to 0.55 ms and 1.48 to 0.49 ms.

### Output

The prompt changes returned the same tokens and log probabilities as the starting point, and `bd1c98fb5` returned the same as `ffa00499d`. Sharing and trading experts change which processor computes an expert, and the CPU and the cards round differently, so `068174789` and `ffa00499d` each changed the wording of every test chat. The [quality check](#quality) found no measurable loss. A build repeats its own output when the same requests follow the same start. A chat can differ in wording from the same chat run alone. [How a worker shares and trades experts](../architecture/expert-worker-compute.md)

### Quality

Wikitext KLD on the UD-IQ2_XXS pack across both hosts: 100 chunks, 25,500 scored tokens a build, each forced one at a time through decode.

| Build | KLD | Change (95% interval) | Same top token | PPL |
| --- | ---: | ---: | ---: | ---: |
| `8f950ee94`, before sharing | 0.3301 | reference | 82.24% | 3.119 |
| `068174789`, cards share the RAM experts | 0.3297 | -0.0004 (-0.0018 to +0.0009) | 82.20% | 3.120 |
| `bd1c98fb5`, experts also trade homes | 0.3299 | -0.0002 (-0.0019 to +0.0015) | 82.29% | 3.124 |

Neither change moved KLD by a measurable amount. Changes are paired by chunk. The [reference](../precision/quality.md) is the BF16 DeepSeek 1017 model, so the scores compare builds and do not rate this 1214 pack. The test covers plain text in short chunks, not images or long chats.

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
