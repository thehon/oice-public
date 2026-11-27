# Replay benchmark

Fixture: `f1_nez_garnet`; 5 C replays with `--out -`.

Machine: `Linux 6.12.93 x86_64`; `gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0`; `4` logical CPUs.

| Engine | Best frames/s | Median frames/s | Median ns/frame |
| --- | ---: | ---: | ---: |
| C replay | 849,450 | 815,764 | 1,226 |
| Java oracle | — | 298 | — |

`sizeof(FiceGame)` is 76,256 bytes; `sizeof(FiceFrame)` is 4,480 bytes; the coverage baseline's maximum concurrent projectiles on one side is 4.

For F3, the C figure is a single-core replay ceiling; 2,048 parallel agents need memory capacity and aggregate throughput measurements on the target training machine.

## F3 environment benchmark

Measured with `python3 tools/env_bench.py --steps 1,000,000 --soak-matches 1000`.

| Measure | Value |
| --- | ---: |
| `sizeof(Env)` | 95,296 bytes |
| 2,048 `Env` storage | 195,166,208 bytes (186.1 MiB) |
| 2,048-env allocation RSS | 192,764 KiB (program reports 192580 KiB) |
| Single-core engine frames/s (`puf_step`) | 656,639 |
| Policy decisions/s (`action_repeat=4`) | 164,159 |
| 1,000-match ASan peak RSS | 14,372 KiB |

The 2,048-environment storage is below the 512 MiB review threshold. RSS is
the process peak from `/usr/bin/time`; repeat the command on this VM for a
within-10% comparison.

## F5 environment scaling

CPU half of the scale sweep (PHASE5.md Task 7): (256, 512, 1024, 2048, 4096, 8192) concurrent
`Env`s, single core, single thread, round-robin `puf_step`, a fixed
~1,000,000-step budget split evenly per point so wall-clock
stays roughly constant. Measured with
`python3 tools/env_bench.py --sweep-step-budget 1,000,000`.

| Concurrent envs | Working set (MiB) | Total steps/s | Steps/s per env |
| ---: | ---: | ---: | ---: |
| 256 | 23.5 | 431,693 | 1,686 |
| 512 | 47.0 | 477,478 | 933 |
| 1,024 | 93.9 | 414,839 | 405 |
| 2,048 | 187.9 | 363,636 | 178 |
| 4,096 | 375.8 | 324,589 | 79 |
| 8,192 | 751.6 | 338,600 | 41 |

Per-env throughput falls 98% from 256 to
8,192 envs; the sharpest single-step drop is between 512 and 1,024 envs (57% per-env throughput lost in that one step). This machine's cache is already
exceeded at the smallest count tested, which supports the memory-bandwidth
hypothesis (PHASE5.md Task 7) but does not identify a single working-set
threshold to design around. **This curve does not by itself set
`total_agents`** -- it is
single-threaded and does not model the real trainer's env/model-compute
overlap across `num_threads`. Task 0 already raised `total_agents` to 8192
from the GPU spike's own throughput measurement (Appendix D); the GPU half
of this sweep -- full SPS against `total_agents` on a rented box, run this
same sweep there for a direct comparison -- is what would actually revise
that number, alongside whatever VRAM allows.
