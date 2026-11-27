# Evaluation

F5's answer to "how good is this policy, without a GPU". Everything here
drives `puf_step` directly (`engine/tests/env_eval.c`, the same build pattern
as `env_measure.c`) rather than `./puffer eval`, which asserts a CUDA device
and cannot even be built on a box without `nvcc` (PHASE5.md D1).

## Running the ladder

```sh
make eval          # RandomPolicy vs all eight engine/BOTS.md rungs, ~60s
make eval-smoke    # 20 episodes vs rung 0 only; asserts the report schema. In make gate.
```

Or directly, for a specific policy/opponent/character:

```sh
python3 tools/eval.py --policy bot:2 --bots 0,3,5 --episodes 500 --seeds 1,2,3 --c1 NEZ --c2 ZEN
```

`--policy` is `random`, `bot:N` (play as one of the six fixed bots, e.g. for
a bot-vs-bot sanity check), or `checkpoint` plus `--weights PATH` (F6 Task 1:
`engine/fice_policy.c`, PufferLib's own CPU forward pass, masked-argmax --
never a second reimplementation, D2). A checkpoint's architecture travels
with it in a mandatory sidecar (`<weights>` with `.bin` replaced by `.json`,
or `<weights>.json`); a missing or disagreeing sidecar refuses to load with
a specific reason (F6 D7). `--bots` is a comma list of ids or `all`.

**`--seat {0,1}` (default 0, F7 Task 0)** picks which physical game index the
policy under test plays; the fixed bot always occupies the other one.
`win_rate`/`hp_differential`/`mean_score` are corrected so they always
describe the policy, whichever seat it's in -- confirmed by `--seat 0`
reproducing every committed `BOTS.md` number bit-for-bit, and by
`check_seat_symmetry` (`make eval-smoke`) asserting that a fixed bot's
measured win rate overlaps between seats (it does: 0.994 vs 0.992 against
rung 6 -- no seat-bias bug in `score0`/`hp_diff` attribution). **The other
five Task 3 behavioural metrics follow `--seat` too** (F7 Task 20):
`entropy_in_range`, `attacks_into_block`, `fireballs_per_round`,
`time_cornered` and `attacks_landed_per_round` are accumulated for
`policy_seat`, which `env_eval.c` sets from `--seat`. `mean_distance` and
`episode_length` are symmetric. Reports written before that fix -- the
seat-1 `attacks_landed_per_round` column in `engine/BOTS.md` -- still
describe the opponent at seat 1, and were not rewritten.
`entropy_in_range` is `issued_action_histogram_entropy`: the entropy of
the episode's issued-action histogram on close frames, taken from the env
log. It is not the policy's softmax entropy. `decision_policy_entropy` is
the mean masked-categorical entropy, in nats, of the evaluated seat at
decision frames (a checkpoint's masked softmax, uniform over the legal
mask for a random policy, a point mass for a bot). `decision_top_prob` is
the mean probability of that distribution's top action. Each episode
contributes its mean over decision frames; the cell then reports
mean/low/high/n across episodes, the same shape as the other stats.
`compare.py` prints both as recorded metrics and does not put them in the
Holm family. Cells written before the fields existed still load.
`--seat` is rejected together with `--opponent-weights`: milestone mode
already covers both orders by swapping which file is `--weights` and which
is `--opponent-weights` (`tools/eval_match.py`).

Reports land in `eval/reports/<UTC timestamp>-<label>-bot<N>.json`, gitignored
(regenerable, like `runs/`), plus a markdown twin for reading. The schema:

```json
{
  "schema": 1,
  "source": "ladder",
  "policy": {"kind": "random", "weights": null, "seeds": [1, 2, 3],
             "commit": "<git rev-parse HEAD>", "obs_spec": 2, "abi": 2},
  "opponent": {"bot": 3, "bots_md": 1, "char": "ZEN"},
  "setup": {"episodes": 498, "seeds": [1, 2, 3], "rounds": 3,
            "round_frames": 3600, "delay": 14, "action_repeat": 4,
            "char_p1": "ZEN", "char_p2": "ZEN"},
  "results": {
    "win_rate": {"value": 1.0, "low": 0.99, "high": 1.0, "n": 498},
    "loss_rate": {"value": 0.0, "low": 0.0, "high": 0.01, "n": 498},
    "draw_rate": {"value": 0.0, "low": 0.0, "high": 0.01, "n": 498},
    "mean_score": {"mean": 1.0, "low": 1.0, "high": 1.0, "n": 498},
    "hp_differential": {"mean": 152.3, "low": 145.1, "high": 159.5, "n": 498},
    "hp_differential_final": {"mean": 145.9, "low": 138.2, "high": 153.6, "n": 498},
    "episode_length": {...}, "entropy_in_range": {...},
    "attacks_into_block": {...}, "mean_distance": {...},
    "fireballs_per_round": {...}, "time_cornered": {...},
    "attacks_landed_per_round": {...}
  }
}
```

`setup`'s `rounds`/`round_frames`/`delay`/`action_repeat`/`char_p1`/`char_p2`
come from a `HEADER` line `engine/tests/env_eval.c` prints from its own
actual values, not a second copy of the same literals kept independently in
Python -- a CLI override in one used to silently stop matching the other
(F5 review M3).

Every result is `{value|mean, low, high, n}` -- there is no shape here that
can hold a bare number (D4). `win_rate`/`loss_rate`/`draw_rate` are three
actual Bernoulli proportions (summing to 1) and each gets its own valid
**Wilson score interval**: it behaves near 0 and 1, where a ladder's bottom
and top rungs live, and it is what D4 explicitly asks for. A single
`win_rate` averaged from score0 in `{0, 0.5, 1}` cannot even be handed a
Wilson interval correctly -- that average is not a Bernoulli proportion, and
it collapses "every episode drew" and "half won, half lost" into the same
number (F5 review M2). `mean_score` and everything else is a mean, not a
bounded proportion over independent trials in that sense, so each gets a
**normal-approximation interval** (`mean +/- 1.96 * stderr`) instead --
documented here so the difference is deliberate, not an inconsistency.
Below ~30 episodes per rung these intervals are wide; below 200, `tools/eval.py`
and `tools/eval_bridge.py` print a warning, keyed on the episode count
actually collected for that rung.

**`hp_differential` is the whole episode's margin, every round summed**
(F7 Task 2) -- `hp_differential_final` keeps the old number (the *final
round's* margin only) so a table written against the old name stays
readable. The two disagree whenever a match isn't a rout in every round:
`PHASE6.md` M2 already fixed which one decides `score0` (round wins, not
the last round's HP alone) but left this report quoting only the final
round's margin as if it summarised the match.

`attacks_into_block` is 0.0 both when nothing connected and when nothing was
blocked -- `0/0 -> 0.0` either way (e.g. `BOT_ATTACK` vs `BOT_BLOCK`: `THROW_A`
is unguardable, so it's always 0.0 despite landing constantly).
`attacks_landed_per_round` is the denominator, so a reader can tell the two
cases apart without re-running anything (F5 review S2).

**Rung 1 (`FICE_BOT_RANDOM`) in a mirror matchup is also this harness's own
regression test**, not just a ladder rung: seat-symmetry means a uniform-random
policy against the same distribution playing the other seat has a true
`mean_score` of exactly 0.5, known a priori, so `make eval-smoke` runs it
every time (`check_mirror` in `tools/eval.py`) and fails loudly if the
measured interval excludes 0.5. That is exactly how this harness caught M1:
resampling the policy every frame instead of once per decision biased one
seat, and the mirror rung measured 0.428 instead of 0.5, outside its own
interval.

## Milestone vs milestone

```sh
make eval-match A=path/to/a.bin B=path/to/b.bin [EPISODES=500]   # a real comparison
make eval-match-smoke                                            # two fabricated checkpoints; in make gate
```

F6 Task 3's answer to "is the new checkpoint better than the old one" -- the
thing `PLAN.md` assigned to `./puffer match`, which asserts a CUDA device
and cannot even be built here (same argument as F5 D1). `tools/eval_match.py`
drives `engine/tests/env_eval.c` with a checkpoint on *both* seats
(`--opponent-weights`, no built-in bot on player 1) and does three things
every invocation, not just when asked:

- **Runs A-vs-B and B-vs-A separately and reports both.** The F5 review's
  S5 is why: a policy always measured from one seat has never been checked
  from the other, and F5 already proved this harness can be seat-biased
  without anybody noticing. If they disagree -- A's score doesn't overlap
  its own value once seat is swapped -- the report's `agreement.overlap` is
  `false`. That is a finding, not noise to average away.
- **Checks A against itself first, unconditionally.** Same argument as
  rung 1's mirror self-test: a checkpoint's score against itself is known a
  priori (0.5, by the same seat-symmetry F1 Task 9 verified for the engine
  itself), so this is a free regression test that catches exactly the class
  of bug the F5 review's M1 was (an evaluated policy resampled every frame
  instead of once per decision). `self_check.passed` is `false` and the
  process exits 1 if it doesn't hold.
- **Embeds both checkpoints' sidecars** (`policy_a`/`policy_b`, read
  straight from `<weights>.json`) in the one report, so a reader six weeks
  from now doesn't have to go find the architecture each milestone was
  trained with.

`make eval-match-smoke` fabricates two tiny, deterministic checkpoints
(`tools/fabricate_checkpoint.py`, the same idea as `engine/tests/
test_policy.c`) and runs the real pipeline against them -- proving self-
check, both seat orders and the agreement calculation all work correctly
before any GPU-trained checkpoint exists to compare.

## The real-game baseline

```sh
make eval-bridge    # RandomPolicy vs MctsAi23i and MctsAiZoning, in the jar
```

`tools/eval_bridge.py` plays the bridge's `RandomPolicy` -- the same
distribution as `engine/fice_bot.c`'s `FICE_BOT_RANDOM`, deliberately, per
`engine/BOTS.md` rung 1 -- against both bundled Java MCTS agents, and writes
a report in the same shape. Per PHASE5.md Appendix C, **the point is not the
number**: RandomPolicy is the only thing that plays both the C bot ladder and
the real jar, so this is a consistency check on the bridge (do episode
length, HP differential and cornering rate look like the same game), not a
difficulty ranking, and it must not be read as one.

`--weights PATH|latest` (F6 Task 1 point 4) plays `CheckpointPolicy` instead
of `RandomPolicy` -- report filenames say which (`bridge-checkpoint-vs-*` or
`bridge-random-vs-*`), and `policy.kind`/`policy.weights` in the JSON always
do. This turns the same script into a real jar baseline for a trained
policy, not just the bridge consistency check; both uses share one report
shape.

`entropy_in_range`, `attacks_into_block`, `fireballs_per_round` and
`attacks_landed_per_round` are reported as `null`, not a fabricated `0.0`:
computing them from the jar would mean reimplementing `engine/fice_bot.c`'s
hit/guard-recovery/projectile tracking against pyftg's wire-level protocol
data a second time in Python, which the consistency check Appendix C
actually asks for does not need. `mean_distance` and `time_cornered` are
computed instead, from `get_non_delay_frame_data`, since Appendix C
specifically calls out cornering rate as one of the things to compare. The
report's own `"source": "ladder"` or `"source": "bridge"` field says which
shape a given report is (F5 review S7): the bridge shape's `opponent.bot` is
always `null` with a `jar_ai` name instead, and the three metrics above are
always `null` there too.

## Explicit bridge comparison and historical rescoring

```sh
make bridge-score-test
# .venv/bin/python tools/compare_bridge.py --a A.json --vs B.json --metric match_win_rate
# .venv/bin/python tools/rescore_bridge.py --log stdout.log --rows games.jsonl --output derived.json --self-index 0 --rounds 3
```

`make bridge-score-test` is in `make gate`. It runs the offline scoring,
collector, comparison, and rescoring tests. `tools/compare.py` is unchanged:
its ladder, panel, and historical defaults stay on `make compare-self-test`.

`tools/compare_bridge.py` compares two bridge reports on one named metric.
The names are `match_win_rate`, `match_loss_rate`, `match_draw_rate`,
`hp_ahead_rate`, `match_mean_score`, `final_round_mean_score`, and summed
`hp_differential`. Match metrics require the same version-2
`round_majority` scoring contract on both files. Rounds, frames, delay,
action repeat, characters, seat, opponent, and harness must match. Search,
timing, seeds, and checkpoint paths are printed when they differ. The
command prints the stored estimates, intervals, and sample sizes. It does
not compute a p-value and it does not say whether to ship. `match_win_rate`
is a Wilson proportion of round-majority wins, with draws counted as
non-wins. `match_mean_score` is a mean of 1 / 0.5 / 0 and is not that
proportion. Old reports are read only with the explicit name
`legacy_final_round_score`, which prints `results.win_rate`. Asking for
`win_rate` or `match_win_rate` does not select that field.

`tools/rescore_bridge.py` reads a historical stdout log and its JSONL.
Standalone signed integer lines are `(P1 HP, P2 HP, elapsed frames)`
triplets. Each game must match the JSONL summed HP, final HP, and episode
duration before it is scored. The output is a new derived JSON with source
paths, SHA256 hashes, parser version 1, the scoring contract, and the
validation counts. An output path that already exists, or that is one of
the inputs, is refused. The original logs and reports are not rewritten.

**Interrupted bridge runs restart into a fresh `--checkpoint-dir`** (Task
10.0d). Each `<opponent>.jsonl` has a sibling `<opponent>.manifest.json`
fingerprinting the checkpoint, opponent, scoring contract and settings. A
completed file with the same settings is reported without playing; asking
for more games than the file holds is refused, because the policy RNG
position of the earlier process was not saved. The partial rows stay on
disk for inspection but cannot be extended.

## The run manifest

```sh
make run-manifest-check    # every committed eval/runs/*.json still validates. In make gate.
```

F6 Task 4: `eval/runs/<run_id>.json`, written by `tools/run_manifest.py`,
not by hand -- and, unlike `eval/reports/`, **committed**: the whole point
is that a milestone six weeks from now can be compared to this one. `config`
is the trainer's own *resolved* values (parsed from `<log_dir>/<run_id>.ini`,
which `pufferl.cu` writes with every section and key it actually used --
`third_party/PufferLib/src/pufferl.cu:3273-3280`), never a diff against
`config/default.ini`: a diff stops meaning anything the moment the PufferLib
pin moves.

`checkpoints` is built by walking `--checkpoint-dir` for `*.bin`, pairing
each with its sidecar and a sha256 (`tools/run_manifest.py`'s
`checkpoints_from_dir`) so an entry can be checked against the actual file
later, not just trusted by path. Nothing on a GPU box writes a sidecar
(`pufferl.cu` emits `%016ld.bin` and nothing else), so `checkpoints_from_dir`
writes one itself when it's missing -- `write_sidecar`, from `--log-dir`'s
resolved `[policy]` section plus engine constants -- and refuses (the whole
command exits nonzero) rather than recording a path to a checkpoint that
still can't load (prfeedback.md M3/S5). `final` -- the dashboard's last numbers --
has no on-disk equivalent to parse (`puf_dashboard_print` only writes the
terminal), so it comes from `--final-json`, a small hand-written file
transcribed from the box's last screen; `RUNNING_ON_GPU.md`'s "## F6
training runs" section says when.

`tools/reconstruct_spike_manifests.py` produced the three committed
`eval/runs/fice-20260923-spike-0*.json`: a one-time reconstruction of the F5
trainer spike's three runs (`PHASE5.md` D3) from `FINDINGS.md`'s numbers and
the actual historical git revision, proving the schema can hold a real run
before a real run depends on it. It is not a tool anyone needs to run again.

## Exploitability (GPU only)

```sh
eval/exploit.sh --checkpoint PATH --budget STEPS
```

Freezes `PATH` as the historical policy and trains a fresh policy against it
for `STEPS` timesteps; the fresh policy's final `policy_0_score` is the
exploitability number at that budget. Needs `nvcc` and a CUDA device to even
build `./puffer` (D1) -- run it on a rented GPU box per `RUNNING_ON_GPU.md`,
never on the dev VM. Exploitability at different budgets must never be
compared; record the budget next to the number every time.

## Game-level bridge queue (14P.0d)

`tools/eval_bridge.py --per-game-seed` seeds game i from the cell seed, the index and the seat. Our policy, our search, and the opponent's policy and search each get that mix. A row then depends on the cell and the index, not on which process played the games before it. The fingerprint records `seeding: per_game`. Without the flag the stream is still one continuing RNG, and those fingerprints stay as they were. A per-game JSONL of games 0..j−1 can be extended from game j. Mixing a per-game row with a legacy row is refused. Rows carry `game_index`.

`tools/bridge_queue.py` turns a block manifest into (cell, index) tasks. Workers pull the longest tasks first. `--hosts a,b --host a` keeps a deterministic share of that list. Each worker owns a fixed slot: two cores, one port, and a hardlinked tree without BlackMamba. A lock task is pinned to both cores. A bot task runs the process on the first core and pins the JVM to the second, the same way `eval/research/14.2b/run.sh` does. The tree's FightingICE log directory is removed after every task. Each task's `eval_bridge` stdout and stderr are gzipped under `out/logs/`.

Each task writes a done-file, so a restarted runner skips finished games and replays a crashed one. A failure is tried once more and then reported. A cell is complete only when every index is present, and the JSONL is written in that order. `progress.json` is rewritten after every task with that cell's done, failed and running counts, an ETA from completed task wall times, and the current disk use. The disk check runs in the worker immediately before a task starts, and scheduling stops when disk use passes 85%.

One `eval_bridge` process plays a task, so a manifest `chunk` shares one JVM across that many games. The default chunk is 5 when the manifest omits it. On this CPU a 400-frame searched game-set took 11.38s in one process and 18.25s as six processes, so a restart costs 1.37s and a chunk of 5 spreads that cost across five games. The runner does not rent a machine.

`python tools/bridge_queue.py --smoke` does not play games. It checks the scheduler with formula rows: six indices as one worker, three workers, two hosts and a killed resume. The game check is `tools.test_bridge_queue`, which plays games 0–5 through `eval_bridge` three ways (one process, two chunks, six reversed processes) for `--search` and for `--opponent-search`, and requires the `round_results` to match. `eval/research/14P.0d/block-14.2b.json` is the 64-cell block in this schema. It is not a launch.

## Why self-play `perf` is not here

A self-play `perf` near 0.5 is not evidence of anything: with one policy
playing both seats, `policy_0_score + policy_1_score = 1` by construction, so
a policy that learned nothing and one that learned everything both score
0.5 (PHASE5.md D3, confirmed by the trainer spike -- three separate runs all
landed within 0.006 of 0.5). Progress against a *fixed* opponent, from this
ladder, is evidence. Progress against yourself is arithmetic. Nothing in
this directory reports a bare self-play `perf` as a result, and nothing
should be added that does.
