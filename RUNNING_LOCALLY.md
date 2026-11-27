# Running locally — macOS (Apple Silicon)

**Goal: watch a match on a MacBook Pro.** Nothing here is about training.

The VM has no display, so the last unticked line in `PHASE4.md`'s "Done means"
— *somebody has actually watched it* — can only be closed on a machine with a
screen. `DESKTOP.md` covers the Crookwell box; this file covers the laptop.

The bridge is the easy half of the repo to move: engine C, `ctypes`, and
`pyftg`. No PufferLib, no raylib, no CUDA. Four things are Linux-specific and
all four are small.

---

## What works and what does not

**Apple Silicon only.** The release bundles
`third_party/FightingICE7.1/lib/lwjgl/natives/macos/arm64` and nothing else for
macOS — there is no x64 build, so an Intel MBP would need LWJGL natives we do
not ship. Check with `uname -m`; it must say `arm64`.

The game itself is supported upstream. The release ships its own launcher, and
it is the specification for tasks 1 and 4:

```sh
$ cat third_party/FightingICE7.1/run-macos-arm64.sh
java -XstartOnFirstThread -cp FightingICE.jar:./lib/*:./lib/lwjgl/*:./lib/lwjgl/natives/macos/arm64/*:./lib/grpc/* Main --limithp 400 400 --grey-bg
```

Two differences from Linux, and the first one is not optional: **GLFW must own
the main thread on macOS**, so the JVM needs `-XstartOnFirstThread`. Without it
the windowed path fails outright rather than degrading.

| Target | On the Mac |
| --- | --- |
| `make fetch`, `make venv` | yes, after task 3 |
| `make -C engine test` | yes |
| `make obs-golden` | yes |
| `make -C engine diff` | yes (needs the JDK) |
| `make lib`, `make bridge-test` | yes, after task 2 |
| `make watch --window` | yes, after tasks 1 and 2 — this is the point |
| `make env-build`, `make env-test`, `make gate` | **no.** `make gate` pulls in `env-test`, which needs the Linux raylib tree under `third_party/PufferLib`. Leave training on Linux. |

---

## Prerequisites

```sh
brew install --cask temurin@21     # the VM runs OpenJDK 21; match it
brew install python@3.12 git
xcode-select --install             # Apple clang, make, nm
```

Then the usual `make fetch && make venv`.

---

## Task 1 · Make `tools/run_java.sh` platform-aware

`tools/run_java.sh:22` hardcodes the Linux natives directory:

```sh
cmd=(java -cp 'FightingICE.jar:./lib/*:./lib/lwjgl/*:./lib/lwjgl/natives/linux/amd64/*:../parsson-1.1.7.jar' Main)
```

This is the single launcher in the repo — `tools/fixture_gen.py:334` and
`bridge/watch.py:37` both shell out to it — so fixing it here fixes everything.

Select the natives directory from `uname -s` / `uname -m`, and add
`-XstartOnFirstThread` to the JVM arguments on Darwin. Keep the existing
argument handling and the `printf 'Running:'` echo; the echo is how you will
confirm the classpath is right the first time.

Fail loudly on an unrecognised platform — an empty natives glob produces a
`ClassNotFoundException` deep inside LWJGL, which is a miserable thing to
debug. `uname -m` reporting `x86_64` on a Mac means Rosetta or an Intel
machine; both should be a clear error, not a fallback.

**Check:** `tools/run_java.sh --rounds 1 --frames 120 --port 31415` prints a
classpath containing `macos/arm64` and the game reaches "Waiting to launch a
game". The same command still works unchanged on the VM.

## Task 2 · Make `libfice.so` link with Apple's linker

`engine/Makefile:24`:

```make
$(CC) -shared -Wl,--version-script=fice.exports -o $@ $(PIC_OBJ)
```

`--version-script` is a GNU ld / lld feature. Apple's `ld` rejects the option
outright, so `make lib` cannot work on macOS as written, and `make bridge-test`
and `make watch` depend on it.

Branch on `uname -s` in the Makefile. On Darwin either drop the export
restriction or — better, because the export list is part of the F4 contract —
translate `fice.exports` into the Darwin format and pass
`-Wl,-exported_symbols_list,<file>`. That format is one symbol per line with a
leading underscore, no `FICE_1 { global: … }` wrapper:

```
_fice_abi_version
_fice_action_index
…
```

Generate it from `fice.exports` in the Makefile rather than committing a second
list by hand — two hand-maintained export lists will diverge, and this repo has
already been bitten once this phase by a rule implemented twice.

**Keep the output named `libfice.so`.** macOS `dlopen` does not care about the
extension, `ctypes.CDLL` does not either, and renaming it to `.dylib` would
mean touching `bridge/fice.py:44`. One artefact name on both platforms.

Two smaller things in the same file:

* `engine/Makefile:94` checks for globals with `nm … | grep -E ' [bBdD] '`.
  Apple's `nm` uses the same letter codes but not necessarily the same spacing.
  Verify the check still *fails* when it should — add a deliberate global,
  confirm the test catches it, remove it — rather than assuming a silent pass
  means a clean library.
* `CFLAGS` carries `-Werror -Wshadow -Wconversion`. Apple clang will likely
  find warnings GCC did not. Those are real portability findings: fix the code,
  do not relax the flags.

**Check:** `make -C engine lib` produces `build/libfice.so`;
`nm -gU build/libfice.so` lists the frozen names and nothing else;
`make bridge-test` passes.

## Task 3 · `sha256sum` in `third_party/fetch.sh`

Lines 18 and 20 call `sha256sum`, which macOS does not ship. Resolve the tool
once at the top:

```sh
if command -v sha256sum >/dev/null; then sha() { sha256sum "$@"; }
else sha() { shasum -a 256 "$@"; }; fi
```

`shasum -a 256` accepts `-c` and `--status` with the same semantics, so the two
call sites need no other change. Do **not** weaken the check to a warning —
these are downloaded binaries and the checksum is the only thing standing
between us and a silently different game.

**Check:** `make fetch` prints `ok` on a clean checkout on both platforms, and
still fails if you corrupt a byte of `DareFightingICE-7.1.zip`.

## Task 4 · Prove the machine agrees, then watch

A different compiler on a different architecture is exactly the situation
`DESKTOP.md` wrote its rule for: prove the machine before trusting it. The
relevant subset of the gate runs on the Mac:

```sh
make -C engine test      # unit tests, ASan/UBSan under Apple clang
make -C engine diff      # Java-vs-C differential over every committed fixture
make obs-golden          # 10,200 observation vectors, float-exact
make bridge-test         # the production packer against the frozen vectors
```

`obs-golden` is the interesting one. It compares `float32` bit patterns, and
the observation encoder does floating-point division, so if arm64 and x86-64
ever disagree this is where it shows up. If it passes, the laptop and the VM
compute the same observations and a checkpoint is portable between them. If it
fails, **stop and report the element name it prints** — that is a genuine
finding about our float handling, not a Mac problem to work around.

Then:

```sh
.venv/bin/python -m bridge.watch --window --opponent MctsAi23i \
    --rounds 3 --round-frames 3600
```

**Check:** a window opens, three full rounds play out, and the process exits
cleanly. Record in `FINDINGS.md` that the desktop watch happened, on what
hardware, and what it looked like.

---

## Deliberately not fixed

These stay Linux-only because the Mac does not need them. Note them here so
nobody rediscovers them as bugs:

* `tools/build_env.sh:15` uses GNU `sed -i` with no backup argument; BSD `sed`
  requires `sed -i ''`. Only matters if you ever build the PufferLib env on a
  Mac, which you should not.
* `tools/bench.py:54` shells out to `nproc`. Training-side only.
* `tools/diff_all.sh:11` pipes `find -print0` into `sort -z`. BSD `sort` may or
  may not accept `-z` depending on the release — if `make -C engine diff` dies
  there, that is the reason, and `sort` can simply be dropped since `find`
  already walks in a stable order per directory.

---

## What you will see

Two open must-fixes from the F4 review are visible on screen, which is a
reason to watch rather than a reason to wait:

* **Must-fix 4** mirrors seat 0's key macros for the first 15 frames of every
  round, and for about 3% of decisions after that. If the agent walks out of
  the gate in the wrong direction at each round start, that is the bug.
* A random policy flails. That is the intended F4 result — the milestone is
  the plumbing, not the play.

## Quick start

```sh
brew install openjdk@21 python@3.12 llvm   # no sudo needed, unlike the temurin cask
tools/run_local.sh                         # fetch, venv and lib if missing, then watch 3 rounds
tools/run_local.sh --check                 # run the task 4 checks first
```

Extra flags go to `bridge.watch` (e.g. `--rounds 1 --opponent Random`). The
random agent is P1, on the left.

Notes from the first run (MacBook Pro, macOS 27):

* Xcode 14's ASan runtime cannot install interceptors on macOS 27, so
  `--check` runs `make -C engine test` with Homebrew clang and an explicit
  `-isysroot`. A newer Xcode should make that unnecessary.
* macOS ships bash 3.2, where `"${arr[@]}"` on an empty array is an unbound
  variable under `set -u`. `tools/diff_fixture.sh` uses the
  `${arr[@]+"${arr[@]}"}` form. BSD `sort -z` was fine.
* `bridge/watch.py` now waits for the game's readiness line instead of
  sleeping 2 s; see `FINDINGS.md`.

## Done means

- [x] `uname -m` is `arm64` and the JDK is 21.
- [ ] `make fetch` and `make venv` succeed unchanged on both platforms (Mac done; VM pending).
- [x] `make -C engine test`, `make -C engine diff`, `make obs-golden` and
      `make bridge-test` all pass on the Mac.
- [x] `make watch` opens a real window and plays three full rounds.
- [ ] The VM's `make gate` is still green — every change here is conditional,
      and none of them may alter the Linux path.
- [x] `FINDINGS.md` records the watch.
