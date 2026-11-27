# Running on a rented GPU box

> **Status (2026-09-28).** This started as a one-hour spike. Training has
> lived on rented boxes since. The current path is **The pre-flight** below:
> `tools/vast.py --sweep <file>`. It rents, trains every arm, collects on
> the box, verifies `sha256sum -c` here, then destroys. The sections after
> it are the manual runbook it replaced. They are kept as the record, and
> as the fallback if the tool is broken.
>
> `sweeps/f7-box2.json` ran to completion on 2026-09-27: seven arms on
> `origin/run/<id>`, all verified. Don't re-run it. It would only re-check
> arms that are `already-collected`. Its pin is `a40442e`, which is where
> `--dry-run` last passed.
>
> The next sweep is a new file in `sweeps/`. What goes in it depends on
> `PHASE7.md` Task 43's verdicts. That sweep is also the first on-box run
> of four pieces of Task 42: the detached trainer launch, the
> leader-alive check, group signalling, and the deadline kill. Check its
> index `seconds` against the console `Uptime`.

**This is a one-hour spike, not a migration.** Development stays on the VM.

Two questions can only be answered on a machine with a CUDA device, and both
get more expensive the longer they sit:

1. **Does our environment work under PufferLib's real trainer?** It never has.
   The trainer loop has only ever been emulated by hand during F3 and F4 review
   — which is exactly how the action-mask bug survived as long as it did.
2. **Does `make gate` pass on a third toolchain?** The VM and the Mac have each
   turned up a real defect the other could not see. A third compiler is five
   minutes and has a good track record.

**It deliberately does not answer the Pascal question.** Rent Ampere or later
so the default bf16 path applies and `--float` never enters the picture. The
1050 Ti is a separate, cheaper test on hardware you already own — see
`DESKTOP.md`.

---

## What to rent

* **Ampere (sm_80) or later.** Puts you on PufferLib's default, best-tested
  precision path. No `--float`.
* **Choose on vCPU count, 8–16 — not on the card.** This environment is
  CPU-bound: the GPU runs a 256-wide MinGRU while the CPU steps a thousand
  copies of a fighting game. A big card buys nothing here.
* **CUDA 12.x or 13.** Either is fine on Ampere+; 13 only dropped Maxwell,
  Pascal and Volta.
* **~30 GB of disk.** The CUDA devel image is 5–7 GB; the repo plus PufferLib
  plus raylib plus the game is another 3.
* Vast.ai, RunPod or Lambda. Prefer **Vast.ai**: it is the only one that lets
  you filter on vCPU independently of the card, which is the spec that matters
  here. An RTX 3060 or 3090 with 16 vCPU is a better buy for us than a 4090
  with 4. Take on-demand rather than interruptible — the saving on a one-hour
  run is pennies and an eviction costs the whole setup. The spike is about a
dollar.

## The pre-flight

`tools/vast.py` reads `.env` in the repo root. The file holds `VAST_API_KEY`
and `GITHUB_PAT`, mode `600`, and is gitignored. The loader refuses a
group- or world-readable file before reading it, and it never prints a
value. Both names are removed from the provisioner's environment before it
starts a child, so `ssh`, `git`, and `make` do not inherit them. The file
stays in the working tree because the command reads it from the repo root
and the loader never sends the file. The mode check is what keeps the
values out of git and off the box.

The sweep key is `~/.config/oice/vast_ed25519`, mode 600, generated on this
machine and used for nothing else. It lives outside the repo because
`ssh -i` opens that path, and a private key inside the working tree would
travel with any copy of the tree, including the clone the box makes. `ssh`
and `scp` are passed `-i` and `IdentitiesOnly=yes`. The public half is
registered with Vast before any instance exists. A sweep removes a key it
registered. A dry-run that finds the key already on the account leaves it
there. The private half stays on this machine.

This command checks that the pin is an ancestor of `origin/main` and that
the pin and `HEAD` agree outside `sweeps/` and `*.md` (a dirty source file
is the same refusal), validates
`sweeps/f7-box2.json` (seven arms, one rental), attaches the sweep key
and confirms the account lists it, loads both credentials, and runs
`make gate`. It creates nothing. It takes as long as `make gate`, which is
minutes. The key check finishes before that run: a key this command created
is removed first, and a key already attached is left in place. In this tool,
a readiness check tests the operation it is a proxy for, or it is not a
readiness check.

```sh
python3 tools/vast.py --sweep sweeps/f7-box2.json --dry-run
```

Box day is that command, read, then the same command without `--dry-run`:

```sh
python3 tools/vast.py --sweep sweeps/f7-box2.json
```

The commands are a ladder. `--dry-run` creates nothing and costs a gate
run. Between that and a rental is the class of check that is free here and,
until it is in `make gate`, only runs on the box: `build_env.sh` skips a
`pufferl.cu` patch whose marker is already in this tree, so a broken hunk
stays green locally. `make patch-check` applies the three patches, in order,
to a pristine checkout of the PufferLib pin. That proves the patches apply.
It does not prove the trainer compiles: `pufferl.cu` is a CUDA translation
unit, and `build.sh --cpu` never reads it.
`--smoke` rents the cheapest acceptable offer, waits until `ssh true`
succeeds, runs the box check, prints the GPU and the CUDA version, and
destroys. No clone, no gate, no build, no arms. It costs pennies and about
three minutes, and it is the command to re-run after a change to the image,
the offer filter, or the box check.
`--smoke --build` is the next rung. It rents, clones, checks out the pin,
runs `make gate` and `./build.sh fice`, and destroys. No arms. About five
minutes and pennies, and it is the command to re-run after any change to
the three patches, before any sweep. The sweep is the box day.

```sh
python3 tools/vast.py --smoke
python3 tools/vast.py --sweep sweeps/f7-box2.json --smoke --build
```

`--smoke --build` then runs `./puffer eval` against the committed
`f7-shakedown` checkpoint, with `--vec.num_policies=1`, and checks the
file has the fields `agree.py` reads. That line is a schema check, not an
agreement number. It still does not train. The sweep is the first time a
trained arm is pushed from a detached HEAD and `verify_here` matches a
sha256. A capture crash is recorded on the arm's `capture` field and the
sweep continues; the checkpoint stays `collected`. Agreement measured
below 99% still stops the phase.

`--hours` defaults to 4 and must stay in (0, 8]. The seven arms share that
one instance: control, delay 14 a second time, delays 0, 8 and 20,
`hist_policy_percent = 0`, then the 1B run.

## The template

**Use Vast's base image, pinned** — `vastai/base-image:cuda-12.8.1-cudnn-devel-ubuntu24.04`.
That tag is from the vast-ai/base-image tag format: CUDA 12.8.1, cuDNN, devel,
Ubuntu 24.04, no date suffix and no `:latest`. A later tag is a deliberate
edit of `IMAGE` in `tools/vast.py`. `ssh_direct` maps a host port to the
container's port 22 and overrides the entrypoint, so the image has to be
the thing listening, and it has to install the account key. This image does
both. A bare `nvidia/cuda` devel image does neither, and installing
`openssh-server` from an onstart script would fail with no way in.
Launch mode SSH, not Jupyter.

* **`devel`, not `runtime`.** Runtime images ship no `nvcc` and no
  `libnccl-dev`, and `./build.sh fice` needs both. This is the single mistake
  that turns an hour into two.
* **24.04, not 22.04.** It matches the VM: Python 3.12 and `openjdk-21`
  straight from the default repos. 22.04 gives you Python 3.10, which pyftg
  tolerates (`Requires-Python: >=3.10`) but which is one more variable you are
  paying by the hour to debug.
* **Skip the PyTorch templates.** They are 10–20 GB, nothing here imports
  torch, and you would still have to install Java.

Matching the VM's distro does mean `make gate` runs on the same gcc, so it is
weaker evidence than the macOS run was. That is the right trade: the Mac
already gave us compiler and architecture diversity, and this box is here for
the trainer.

On a bare CUDA image, one apt line before anything else:

```sh
apt-get update && apt-get install -y \
    build-essential clang git curl unzip ca-certificates tmux \
    python3-venv python3-dev openjdk-21-jdk-headless \
    libgl1-mesa-dev libx11-dev libomp-dev libomp-18-dev ccache
```

**`ccache` is mandatory, not an optimisation.** `build.sh:444` hardcodes
`NVCC="ccache $CUDA_HOME/bin/nvcc"`. The very next line makes `CC` fall back to
plain clang when ccache is absent, but `NVCC` gets no such treatment and there
is no `NVCC` override, so a box without it dies immediately at
`./build.sh fice` with `ccache: command not found`.

This list is derived from every compile and link line in `build.sh`, not from
guesswork.
The CPU build (`build.sh:303-305`) needs the bundled raylib, `-lGL`, `-lm`,
`-lpthread` and `-fopenmp`; the CUDA build (`build.sh:524-526`) needs
`-lcudart -lnccl -lnvidia-ml -lcublas -lcusolver -lcurand`, `-lGL`, `-lm`,
`-lpthread` and `-lomp5`. Everything there is either in a CUDA devel image,
bundled in the repo, or in the line above.

`apt-get update` first is not optional — rented images ship stale package
indexes, and a "package unavailable" error here is almost always that and not
a missing package.

**`clang` is not optional either**, and its absence surfaces late. The engine
and the gate build with `cc`, but PufferLib's CPU build hardcodes
`${CC:-clang}` (`build.sh:311`), so `make gate` runs happily through the
engine tests, all 30 fixtures and `obs-golden` before dying at `env-build`
with `clang: command not found`. Ubuntu 24.04 ships clang 18, which is what
the VM has. Do not work around it with `CC=gcc`: `CLANG_OPT` carries
clang-specific warning and SIMD flags.

**OpenMP is clang's, not gcc's.** `-fopenmp` under clang links `libomp`
(gcc would link `libgomp`), and the CUDA build separately passes `-lomp5`.
`libomp-18-dev` provides both `/usr/lib/llvm-18/lib/libomp.so` and
`/usr/lib/x86_64-linux-gnu/libomp5.so`, so one package covers a failure at
`env-build` and a second, identical-looking one at `./build.sh fice` after the
nvcc compile. Match the number to your clang major version
(`clang --version`); on Ubuntu 24.04 it is 18.

**The OpenGL dev libraries are needed even headless.** PufferLib's CPU build
appends `-lGL` unconditionally on Linux (`build.sh:88`) because raylib is
linked in whether or not anything renders, so a CUDA image without
`libgl1-mesa-dev` fails at the link step with `cannot find -lGL` — again after
the whole engine test suite and every fixture have already passed.
`libx11-dev` is belt-and-braces: raylib 5.5's static archive has no undefined
GL or X11 symbols, so it loads both dynamically, but the package is small and
the VM has it.

Both of these surface at `env-build`, which `make gate` runs **last**. If you
are on a metered box, it is worth running `bash tools/build_env.sh` on its own
first: it is the step with the heaviest external dependencies, and finding a
missing toolchain in thirty seconds beats finding it after five minutes of
fixture replays.

`tmux` is not required but use it. Both an SSH session and a Jupyter terminal
will drop on a network blip, and the training run is the long step; inside
tmux you just reattach.

## Before you clone — check the box

`build.sh:525` links `-lcudart -lnccl -lnvidia-ml -lcublas -lcusolver -lcurand`
unconditionally, even for a single GPU. NCCL is the one that is sometimes
missing from an otherwise complete CUDA image, and you want to know that in the
first minute rather than at the link step.

```sh
nvidia-smi                     # device visible
nvcc --version                 # 12.x or 13.x; absent means you booted a runtime image
ldconfig -p | grep -E 'nccl|cublas|curand|cusolver'
java -version                  # 21, for the differential gate
python3 --version              # 3.12
```

Missing NCCL on a Debian/Ubuntu image is usually `libnccl2 libnccl-dev` from
the CUDA repo keyed to the image's Ubuntu base.

**Credentials:** cloning needs none. To push results from a box, use a
short-lived token or a deploy key you delete afterwards — a rented box is someone else's machine, and shell
history outlives your session.

---

## Step 1 · Clone and fetch

```sh
git clone https://github.com/thehon/oice-public.git oice
cd oice
make fetch          # game, resources, parsson; verifies sha256 and both commit pins
make venv           # pyftg, grpcio, protobuf
```

`make fetch` refuses to continue if the FightingICE source commit or the
PufferLib commit is not the pinned one, so a green fetch means you are on the
same code as the VM.

## Step 2 · Run the gate

```sh
make gate
```

Five minutes, and the cheapest evidence you will buy all day. It also does the
staging you need for step 3: `env-test` depends on `env-build`, which copies
the engine into `third_party/PufferLib/ocean/fice`, copies
`env/config/fice.ini` into `config/`, and downloads raylib.

Expect 30 fixtures, zero divergences, `OBS MATCH 10200 vectors`, and
`COVERAGE baseline satisfied`.

**If `obs-golden` fails, stop.** It compares `float32` bit patterns, so a
failure there is a real finding about our float handling on a third
architecture — report the element name it prints rather than working around it.

## Step 3 · Build the trainer

`tools/build_env.sh` ends with `./build.sh fice --cpu`, which produces the
*play/eval* binary. The trainer is a separate build:

```sh
cd third_party/PufferLib
./build.sh fice              # native CUDA train/eval binary -> ./puffer
```

* **No `--float`.** That flag is the Pascal escape hatch; on Ampere+ it takes
  you off the well-tested path for no reason.
* `-arch` defaults to `native` (`build.sh:446`), so the GPU must be visible at
  compile time. Set `NVCC_ARCH=sm_86` if you ever build somewhere else.
* The environment is **compiled into** the binary. There is no `--env` flag;
  config comes from `config/fice.ini` relative to the working directory, so run
  `./puffer` from the PufferLib root.

## Step 4 · The run

**Historical note, corrected by F6 Task 0**: this step originally described
`env/config/fice.ini` as committed being unable to train at all
(`num_policies = 2` / `hist_policy_percent = 0.2` set without
`hist_policy_hidden_size`/`hist_policy_num_layers`, tripping
`pufferl.cu:1935`'s assert) and told the F5 spike to work around it on the
command line rather than fix the committed file, since self-play was F6's
question, not F5's. **That question is now answered.** F6 Task 0 turned
self-play on and set `num_threads = 8` in the committed ini itself, so
those overrides are gone and would now actively conflict with it (passing
`--vec.num_policies=1` while `[selfplay] enabled = 1` trips a *different*
assert, `pufferl.cu:2992-2997`'s "selfplay requires vec.num_policies in
2..9"). The invocation below needs nothing on the command line; if it
does, that is a Task 0 regression, not a runbook workaround (PHASE6.md
Task 5 point 1). See "## F6 training runs" below for the real run.

## Step 5 · What to watch

In order of how much it would tell us:

1. **Does it start.** Half the value of this spike is finding out what aborts.
2. **Does `perf` move off 0.5 at all.** Not "does it learn" — two million steps
   proves nothing about learning. Just: is the reward signal connected to the
   optimiser.
3. **Steps per second, and which side is saturated.** F2 measured the engine at
   1.19M frames/s single-core; at `action_repeat = 4` across eight threads the
   agent-step rate should be in the low millions. An order of magnitude below
   that means something is serialising, and it is worth naming before F6 scales
   it up.
4. **VRAM from `nvidia-smi`.** Rollout buffers are roughly
   `horizon × total_agents × obs_size × 4` bytes — at 64 × 2048 × 210 that is
   ~110 MB per buffer, ~4 buffers. This is also the sizing check for whether
   4 GB on the 1050 Ti is comfortable.

**Be curious about the action mask.** This is the first run that will actually
consume PufferLib's mask buffer. It was rebound to the wrong pointer from F3
until the fix last week, and every check on it so far has been mine rather than
the trainer's.

## Step 6 · Get the artifacts off before you destroy the box

Section 4 below is how this is actually done. Recording `git rev-parse HEAD`
in a file beside the checkpoint is redundant: the artifacts come home as a
commit on `run/<run_id>`, and that commit's parent is the revision that
produced them. Do not keep a second copy of the hash in a sidecar file.

The box ladders each arm after that checkpoint is pushed. `tools/eval.py`
writes the cells into `eval/runs/<id>/ladder/` with that machine's
`setup.host` (`cpu`, `vcpu`, `compiler`) and the ladder binary's
`setup.binary_sha256`, then `--ladder-followup` commits them onto
`run/<id>`. The VM adopts a ladder whose cells name the same checkpoint
and cadence, and prints `adopted 20 cells from run/<id>`. The ladder is
most of an arm's wall clock (100M steps train in about ninety seconds;
twenty cells took 2.5 h on 12 cores), so a sweep or ladder job rents at
least 32 effective cores (`--min-cores`) and runs one job per cell and
seed; expect about forty minutes of ladder per arm. The deadline covers
training plus that ladder; `--reap` at the deadline is unchanged.

---

## Success means

- [ ] `make gate` green on the box; any failure reported with its message.
- [ ] `./build.sh fice` produced `./puffer` without `--float`.
- [ ] `./puffer train` ran a couple of million steps without aborting, with
      no command-line overrides (F6 Task 0 committed `[selfplay] enabled =
      1` / `num_policies = 2` / `hist_policy_percent = 0.2` together; the
      override this line used to require would now trip a *different*
      assert, `pufferl.cu:2992-2997` -- prfeedback.md S8).
- [ ] `perf` moved off 0.5, in either direction.
- [ ] A checkpoint and its commit hash are on your machine, not the box's.
- [ ] `FINDINGS.md` records: the `fice.ini` self-play abort, the throughput,
      the VRAM figure, and anything that surprised you.

Success is **not** a good agent. Two million steps of a fresh policy against
itself is noise. Success is "the environment survives contact with the real
trainer, and we know what it costs".

## If it fails

Record the exact message and stop — do not fix PufferLib on a rented box at
$0.50/hr. Most likely causes, in order:

* the `num_policies`/`hist_policy_percent` assert this step used to expect
  (fixed in the committed ini by F6 Task 0 -- if it still fires, that is a
  Task 0 regression, not something to work around here again);
* a missing NCCL or cuBLAS at link time (box problem, re-image);
* an assert inside `puf_init` or `puf_step` (**our** problem, and the most
  valuable possible outcome of this spike);
* `obs-golden` disagreeing (a float finding — bring the element name home).

## What this does not answer

Pascal fp32 on the Crookwell desktop. Different question, different hardware,
`DESKTOP.md` has the 20-minute test. Do that one when convenient; this one
tells you whether it is worth doing at all.

---

## F6 training runs

Everything above (renting, the template, the package list, building
`./puffer`) is unchanged and still applies -- this section starts where
that one stops: the actual F6 training run, now that Task 0 has turned
self-play on and Tasks 1-4 give it something to produce (`CheckpointPolicy`,
rungs 6/7, milestone-vs-milestone, the run manifest). Steps 1-3 above are
the same. Do everything in Task 0 (`make gate` green, config committed, no
overrides needed) **on the VM, before renting anything** -- box time should
be spent producing checkpoints, not discovering the ini is still broken.

### 1 · The invocation

```sh
cd third_party/PufferLib
./puffer train
```

No command-line overrides. If one is needed, that is a bug in the
committed `env/config/fice.ini`, not a runbook workaround (PHASE6.md Task 5
point 1) -- fix it on the VM and re-rent rather than papering over it here.

### 2 · The first 60 seconds

Three aborts are plausible, all at start-up, all live because `build.sh`
omits `-DNDEBUG`:

1. **The `hist_policy` assert** (`pufferl.cu:1935`, restated at
   `:2992-2997` for the selfplay path) -- `num_policies > 1` without
   `hist_policy_hidden_size`/`hist_policy_num_layers` set. Task 0 sets both
   implicitly (via `[policy] hidden_size`, auto-filled by `run_train` when
   `[selfplay] enabled = 1`); firing here means that fill-in broke, not
   that the ini needs a manual value again.
2. **A VRAM ceiling at the chosen `total_agents`.** The F5 spike measured
   1.3 GB at 2048 agents and 2.0 GB at 8192 (`sizeof(Env)` was 94,920 B
   then; it is larger now -- see the SPS/Params watch list below). Training
   at `num_agents = 2, total_agents = 8192` is 4,096 envs.
3. **Host RAM during the post-train bot-ladder evaluation.** This runs
   *after* training, at `env->num_agents = 1, total_agents = eval_bot_envs`
   (8192 by default) -- 8,192 envs, an estimated ~781 MB at
   `sizeof(Env) = 95,296` B (F6 Task 0 point 5), landing right when losing
   the run is most expensive. Set `selfplay.eval_bot_envs` down first if
   the box is memory-constrained; do not find this out from an OOM after
   the training epochs already finished.

### 3 · The watch list, in priority order

Each has a value the F5 spike (self-play, `num_policies = 1`, no
historical opponent) already measured, so each is a falsifiable check, not
a vibe. Self-play with a pool (F6) is a different run and is not expected
to reproduce these exactly, but a wild departure is a signal, not noise:

| metric | spike's value | what a bad number means |
| --- | ---: | --- |
| `entropy_in_range` | 3.162, 3.156 (two configs) | near `ln(42) = 3.738`: the mask is not reaching the policy -- stop (F6 D5). Near 0: collapsed to one action. |
| `episode_length` | 9003, 9011 of a 10,800 ceiling | most matches ran to time. Sitting at the ceiling: nobody landing anything. Collapsing: one side dying fast -- check `hp_differential`, not `perf`. |
| SPS | 630.6K at `total_agents = 8192`, `num_threads = 8` | an order of magnitude below and something is serialising -- worth naming before spending more of the budget below on it. |
| `Params` | 851.2K (210x256 encoder + 4x(3x256x256) MinGRU + 43x256 decoder) | a mismatch means `[policy] hidden_size`/`num_layers` drifted from what F4 Appendix D specified -- checkpoints from this run would not load against the committed sidecar format either. |

`perf`/`policy_0_score`/`policy_1_score` are **not** on this list. They sum
to 1 by construction in self-play and the spike's own three runs (0.494,
0.503, 0.499) proved that empirically (`PHASE5.md` D3, `eval/README.md` ##
"Why self-play `perf` is not here"). Once `[selfplay] eval_bot_games > 0`
actually runs the post-train ladder, `bot_eval mean_perf` /
`selfplay/bot_ladder_perf` is the first number in this run that *is*
evidence -- against rungs 5/6/7's random baselines (`engine/BOTS.md`),
not against 0.5.

### 4 · Before you destroy the box

D8 reversed the paragraph this section used to be. The old instruction was to
copy the files home and run `tools/run_manifest.py` **on the VM**, because a
six-flag command typed under the meter is how a hash gets written down wrong.
The way to de-risk a step that runs under time pressure is to have already run
it. `tools/box_collect.py` is that script, exercised on this VM against a
fabricated checkpoint before a box is rented, and on box day it runs **on the
box**. Transport is git, not `scp`: the box already has to hold a credential
for this private repo, a second channel is another thing to fail at the worst
moment, and the commit binds the artifacts to the revision that produced them.
That is why Step 6 no longer asks for `git rev-parse HEAD` in a file beside
the checkpoint.

What box day actually did, and what the next one does:

1. Launch under `script -f -c './puffer train …' logs/fice/<run_id>.console`
   (or the sweep driver's console file, which is the same contract).
   `puf_dashboard_print` writes only to the terminal. Without that file the
   headline numbers exist only in scrollback.
2. On the box, `tools/box_collect.py` reads the console, the `<run_id>.ini`
   and the kept checkpoint, writes `eval/runs/<run_id>.json` and
   `eval/runs/<run_id>/SHA256SUMS`, commits them on `run/<run_id>`, and pushes
   that branch. Never `main`. There is no `--final-json` and no screenshot.
3. On this VM, **before destroy**: `git fetch origin run/<run_id>`, and from a
   checkout of that branch at the **repo root** run
   `sha256sum -c eval/runs/<run_id>/SHA256SUMS`. The paths in that file are
   repo-root-relative. `cd eval/runs/<run_id> && sha256sum -c SHA256SUMS`
   checks the wrong thing. Then confirm `CheckpointPolicy` loads the final
   checkpoint. A mismatch found while the box still exists is a re-copy. A
   mismatch found after destroy is a re-run.
4. Destroy the instance and revoke the write credential.

Two failures on the first box day each cost a round trip on a metered
instance. A fresh image has no `user.name` / `user.email`, so `git commit`
inside `box_collect.py` dies after the training has already finished. And a
read-only token gets through `git clone` and dies at `git push`, which is the
moment the artifacts are supposed to leave. The credential has to be
contents **write** on this repo, short-lived, and deleted from the box when
the push is done. `tools/vast.py` sets the repo identity and refuses a token
that advertises classic scopes; that does not relax the rule that the Vast
API key never leaves this VM.

### 5 · The budget

In episodes, not steps -- 1B steps is 55,600 three-round matches, which is
not a lot of fighting-game experience for a fighting game.

| steps | wall clock (at 630.6K SPS) | ~episodes | ~rounds |
| ---: | ---: | ---: | ---: |
| 100M | 2.6 min | 5,600 | 16,700 |
| 1B | 26 min | 55,600 | 166,700 |
| 10B | 4.4 h | 555,600 | 1,666,700 |

The committed `[train] total_timesteps = 1_000_000_000` (F6 Task 0) is the
middle row: under half an hour and, per the spike, under a dollar. Expect
to need the 10B row before the ladder numbers mean much (PHASE6.md Task 5
point 5); that is still under five hours and a few dollars, and is a
`--train.total_timesteps` override on top of the otherwise-override-free
invocation in step 1, not a reason to edit the committed default.
