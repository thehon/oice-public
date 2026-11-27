.PHONY: bc-materialize-test v2-ppo-test threat-probe-test row-replay-test fetch venv smoke determinism check engine test diff lint gate env-build env-test cc-env-test distil-share-test distil-path-test frozen-search-test archive-test guard-metrics-test hold-actions-test reset-test schedule-pool-test env-soak obs-golden bridge-test bridge-golden bridge-score-test probe-smoke watch eval eval-smoke eval-bridge eval-match eval-match-smoke run-manifest-check research-check compare-self-test panel-self-test vast-self-test sweep-self-test tournament-self-test gate-self-test patch-check wrapper-diff cxx-check train-link-check comp-smoke clean

fetch:
	bash third_party/fetch.sh

venv:
	bash tools/setup_venv.sh

smoke:
	rm -rf runs/smoke_a
	.venv/bin/python tools/fixture_gen.py --out runs/smoke_a --seed 1 --rounds 1 --frames 600

determinism:
	bash tools/determinism.sh

check:
	.venv/bin/python tools/check_fixture.py fixtures/smoke

engine:
	$(MAKE) -C engine all

env-build:
	bash tools/build_env.sh

# The trainer compiles the env and engine sources as C++ (nvcc, pufferl.cu).
# Parse that unity build with the host C++ compiler so the gate catches it.
cxx-check:
	bash tools/build_env.sh > /dev/null
	$(CXX) -std=c++17 -fsyntax-only -Wno-narrowing -Ithird_party/PufferLib/ocean/fice -Ithird_party/PufferLib/src -Ithird_party/PufferLib/raylib-5.5_linux_amd64/include engine/tests/cxx_check.cpp
	@echo "CXX CHECK ok: env/ocean/fice/fice.h parses as C++"

# Task 9.3i. Link the C teacher the way build.sh's nvcc line does. The
# env header is C++ here, so fice_obs.c and fice_wire.c do not satisfy
# fice_policy_train.o's C names; the shim does. No nvcc, no CUDA libs.
train-link-check:
	mkdir -p third_party/PufferLib/ocean/fice third_party/PufferLib/build
	cp env/ocean/fice/fice.h third_party/PufferLib/ocean/fice/
	cp engine/fice.h third_party/PufferLib/ocean/fice/fice_core.h
	cp engine/fice_*.c third_party/PufferLib/ocean/fice/
	cp engine/fice_guard.h third_party/PufferLib/ocean/fice/
	sed -i 's/#include "fice.h"/#include "fice_core.h"/' third_party/PufferLib/ocean/fice/fice_*.c
	policy_cflags="$$($(MAKE) -C engine -s --no-print-directory print-search-cflags)"; \
	$(CC) $$policy_cflags -D_POSIX_C_SOURCE=200809L -c \
		engine/fice_policy.c -o third_party/PufferLib/build/fice_policy_train.o
	$(CC) -std=c11 -O2 -D_POSIX_C_SOURCE=200809L -c \
		engine/fice_policy_train_shim.c -o third_party/PufferLib/build/fice_policy_train_shim.o
	$(CXX) -std=c++17 -Wno-narrowing \
		-Ithird_party/PufferLib/ocean/fice -Ithird_party/PufferLib/src \
		-Ithird_party/PufferLib/raylib-5.5_linux_amd64/include -Iengine \
		-c engine/tests/train_link_check.cpp -o third_party/PufferLib/build/train_link_check.o
	$(CXX) -o third_party/PufferLib/build/train_link_check \
		third_party/PufferLib/build/train_link_check.o \
		third_party/PufferLib/build/fice_policy_train.o \
		third_party/PufferLib/build/fice_policy_train_shim.o \
		-lm -lpthread
	third_party/PufferLib/build/train_link_check

obs-golden:
	python3 tools/obs_golden.py

bridge-test:
	$(MAKE) -C engine lib
	.venv/bin/python -m unittest bridge.test_fice

bridge-golden:
	$(MAKE) -C engine lib
	PYTHONPATH=. .venv/bin/python tools/bridge_golden.py

watch:
	.venv/bin/python -m bridge.watch

eval:
	python3 tools/eval.py --policy random --episodes 500 --seeds 1,2,3 --label random-ladder

eval-smoke:
	python3 tools/eval.py --policy random --bots 0 --episodes 20 --seeds 1 --label smoke --smoke-check

eval-bridge:
	PYTHONPATH=. .venv/bin/python tools/eval_bridge.py --games 30 --seed 1

# Task 9.4b. One game against each checksummed competition jar. Not in gate:
# a full round is minutes, and the jars are not in the tree.
comp-smoke:
	PYTHONPATH=. .venv/bin/python tools/comp_smoke.py

# F6 Task 3: milestone vs milestone, on CPU. A/B are checkpoint .bin paths;
# make eval-match A=path/to/a.bin B=path/to/b.bin [EPISODES=500].
eval-match:
	python3 tools/eval_match.py --a $(A) --b $(B) --episodes $(or $(EPISODES),500)

# Fabricates two tiny, deterministic checkpoints (tools/fabricate_checkpoint.py,
# same idea as engine/tests/test_policy.c) and runs the real eval_match.py
# pipeline against them: self-check, both seat orders, agreement. No GPU and
# no trained checkpoint needed to prove the harness itself works. In gate.
eval-match-smoke:
	python3 tools/fabricate_checkpoint.py runs/match_smoke/a.bin --hidden-size 16 --num-layers 2 --run-id smoke-a
	python3 tools/fabricate_checkpoint.py runs/match_smoke/b.bin --hidden-size 8 --num-layers 1 --run-id smoke-b
	python3 tools/eval_match.py --a runs/match_smoke/a.bin --b runs/match_smoke/b.bin \
		--episodes 20 --self-check-episodes 20 --seed 1 --label smoke

# F6 Task 4: every committed eval/runs/*.json manifest must still validate
# against tools/run_manifest.py's schema (D6 -- a manifest that stops
# validating did not happen either).
run-manifest-check:
	python3 tools/run_manifest.py --check-all

# F7 Task 19. A proposal missing hypothesis, predicts, or parent is rejected
# by name, and the five box-day records stay tied to the manifests on
# origin/run/<id>.
research-check:
	python3 tools/research.py --check

compare-self-test:
	python3 tools/compare.py --self-test

# Stage 10.0e/10.0f. Offline scoring, collector, comparison, and historical
# rescoring. Synthetic fixtures only; research logs are not inputs.
# The probe tests replay through engine/build/env_eval and libfice.so; build
# both here so a fresh clone (a rental box) passes before eval-smoke runs.
bridge-score-test:
	$(MAKE) -C engine lib
	PYTHONPATH=. .venv/bin/python -c "import sys; sys.path.insert(0,'tools'); import eval; eval.build_env_eval()"
	.venv/bin/python -m unittest tools.test_bridge_scoring tools.test_eval_bridge tools.test_compare_bridge tools.test_rescore_bridge tools.test_teacher_probe tools.test_teacher_probe_stats tools.test_research14_manifest tools.test_research14_transfer tools.test_research14_probe tools.test_research14_factor tools.test_research14_population tools.test_bridge_queue tools.test_buffer_profile tools.test_performance_bench tools.test_topology_screen tools.test_schedule_14p2a tools.test_eval_cell tools.test_score_162 tools.test_score_165 tools.test_score_167 tools.test_score_168 tools.test_cpu_load tools.test_placement_168 tools.test_dfb_context tools.test_score_169 tools.test_read_block tools.test_zero_block tools.test_v8_capture_check tools.test_score_1610 tools.test_prep_1610 tools.test_threat_probe tools.test_threat_score tools.test_score_1611 tools.test_run_1611 tools.test_prep_1612 tools.test_learner_rows tools.test_detect_172a tools.test_qualify_176a tools.test_read_scope tools.test_prep_171b tools.test_anchor tools.test_prep_177b tools.test_sota_score tools.test_bc_export tools.test_cc_parity tools.test_obs_v9 tools.test_v2_ppo tools.test_resmlp_cpu tools.test_resmlp_patch tools.test_league_v2 tools.test_prep_182d tools.test_bc_clone tools.test_psro_184 tools.test_parallel_games

# Task 10.2e. One bounded fixture run: raw rows, config, summary JSON and
# Markdown. Never the real corpus.
pressure-test:
	PYTHONPATH=. .venv/bin/python -m unittest tools.test_pressure

# Task 15.3a.5. The offline decision probe: manifest, extraction, branch labels and scoring, then the fixture driver
# into a fresh temporary directory (the driver refuses an existing one).
threat-probe-test:
	.venv/bin/python -m unittest tools.test_threat_probe tools.test_threat_score
	.venv/bin/python -c "import pathlib, tempfile; from tools import threat_score as t; d = tempfile.TemporaryDirectory(); t.fixture_run(pathlib.Path(d.name) / 'fixture'); assert (pathlib.Path(d.name) / 'fixture' / 'report.md').stat().st_size > 0"

probe-smoke:
	$(MAKE) -C engine lib
	@tmp=$$(mktemp -d); \
	PYTHONPATH=. .venv/bin/python tools/teacher_probe.py probe-run --fixture-smoke \
	  --label smoke --output-dir $$tmp; \
	test -s $$tmp/rows.jsonl && test -s $$tmp/summary.json && test -s $$tmp/summary.md; \
	rm -rf $$tmp

panel-self-test:
	python3 tools/panel.py --self-test

vast-self-test:
	python3 tools/vast.py --self-test

sweep-self-test:
	mkdir -p engine/build
	$(CC) -std=c11 -Wall -Wextra -Iengine engine/tests/test_population.c -o engine/build/test_population
	engine/build/test_population
	python3 tools/sweep.py --self-test

tournament-self-test:
	python3 tools/run_tournament.py --self-test

# F7 Task 3: eval/baseline.json scored against itself must pass clause 1
# (noise is not worse than noise) and fail clause 2 (noise is not better
# than noise). In gate.
gate-self-test:
	python3 tools/gate.py --self-test

# F7 Task 37. The local tree already contains the patch markers, so
# build_env.sh skips them. This applies every pufferl.cu patch to a pristine pin.
patch-check:
	bash tools/patch_check.sh

# F7 Task 13: the two env drivers (env_eval's external fice_bot_act vs the
# wrapper's internal one) must agree rung by rung, both seats, and the
# ladder's old "first games to finish" estimator must not agree with a
# complete-episode mean on rung 8 -- that disagreement is the box result.
wrapper-diff: env-build
	$(CC) -std=c11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Werror -Ithird_party/PufferLib/ocean/fice -Ithird_party/PufferLib/src -Ithird_party/PufferLib/raylib-5.5_linux_amd64/include engine/tests/wrapper_diff.c -Lthird_party/PufferLib/raylib-5.5_linux_amd64/lib -lraylib -lm -ldl -lpthread -o engine/build/wrapper_diff
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib ASAN_OPTIONS=detect_leaks=0 engine/build/wrapper_diff

# 18.3b. The BC materializer (engine/fice_bc_obs.h) rebuilds a cc seat's spec-9 rows from recorded keys and labels; the real cc
# env plays a random match and every row of both seats must match bit for bit.
bc-materialize-test: env-build
	$(CC) -std=c11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Ithird_party/PufferLib/ocean/fice -Ithird_party/PufferLib/src -Ithird_party/PufferLib/raylib-5.5_linux_amd64/include engine/tests/test_bc_materialize.c -Lthird_party/PufferLib/raylib-5.5_linux_amd64/lib -lraylib -lm -ldl -lpthread -o engine/build/test_bc_materialize
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib ASAN_OPTIONS=detect_leaks=0 engine/build/test_bc_materialize

# 18.1b. Native CommandCenter cadence in the training env (cadence_mode = cc): phases, is_decision, round reset, mixed seats.
cc-env-test: env-build
	$(CC) -std=c11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Ithird_party/PufferLib/ocean/fice -Ithird_party/PufferLib/src -Ithird_party/PufferLib/raylib-5.5_linux_amd64/include engine/tests/test_cc_env.c -Lthird_party/PufferLib/raylib-5.5_linux_amd64/lib -lraylib -lm -ldl -lpthread -o engine/build/test_cc_env
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib ASAN_OPTIONS=detect_leaks=0 engine/build/test_cc_env

# 18.2b. The masked advantage normalization's host replay against a double reference, and the minibatch count. No CUDA.
v2-ppo-test:
	mkdir -p engine/build
	$(CC) -std=c11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Werror engine/tests/test_v2_ppo.c -lm -o engine/build/test_v2_ppo
	ASAN_OPTIONS=detect_leaks=0 engine/build/test_v2_ppo

env-test: env-build cc-env-test bc-materialize-test
	$(CC) -std=c11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Ithird_party/PufferLib/ocean/fice -Ithird_party/PufferLib/src -Ithird_party/PufferLib/raylib-5.5_linux_amd64/include -Iengine engine/tests/test_distil.c engine/fice_policy.c -Lthird_party/PufferLib/raylib-5.5_linux_amd64/lib -lraylib -lm -ldl -lpthread -o engine/build/test_distil
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib ASAN_OPTIONS=detect_leaks=0 engine/build/test_distil
	$(CC) -std=c11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Ithird_party/PufferLib/ocean/fice -Ithird_party/PufferLib/src -Ithird_party/PufferLib/raylib-5.5_linux_amd64/include engine/tests/env_smoke.c -Lthird_party/PufferLib/raylib-5.5_linux_amd64/lib -lraylib -lm -ldl -lpthread -o engine/build/env_smoke
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib ASAN_OPTIONS=detect_leaks=0 engine/build/env_smoke
	$(CC) -std=c11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Ithird_party/PufferLib/ocean/fice -Ithird_party/PufferLib/src -Ithird_party/PufferLib/raylib-5.5_linux_amd64/include engine/tests/test_style_reward.c -Lthird_party/PufferLib/raylib-5.5_linux_amd64/lib -lraylib -lm -ldl -lpthread -o engine/build/test_style_reward
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib ASAN_OPTIONS=detect_leaks=0 engine/build/test_style_reward
	# Separate from engine/build/env_eval, which the eval smoke owns.
	$(CC) -std=c11 -O2 -D_POSIX_C_SOURCE=200809L -DFICE_WIRE_SEPARATE -Wall -Wextra -Ithird_party/PufferLib/ocean/fice -Ithird_party/PufferLib/src -Ithird_party/PufferLib/raylib-5.5_linux_amd64/include -Iengine engine/tests/env_eval.c engine/fice_policy.c engine/fice_wire.c -Lthird_party/PufferLib/raylib-5.5_linux_amd64/lib -lraylib -lm -ldl -lpthread -o engine/build/env_eval_selftest
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib engine/build/env_eval_selftest --round-reset-self-test
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib engine/build/env_eval_selftest --search-hist-self-test
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib engine/build/env_eval_selftest --search-lead-self-test
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib engine/build/env_eval_selftest --search-extend-parallel-self-test
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib engine/build/env_eval_selftest --guard-wrapper-self-test
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib engine/build/env_eval_selftest --hold-self-test
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib engine/build/env_eval_selftest --search-guard-self-test
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib engine/build/env_eval_selftest --search-deadline-self-test
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib engine/build/env_eval_selftest --search-dfb-self-test
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib engine/build/env_eval_selftest --read-block-self-test
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib engine/build/env_eval_selftest --search-parity-v7-self-test
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib engine/build/env_eval_selftest --search-parity-v8-self-test
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib engine/build/env_eval_selftest --search-thread-self-test
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib engine/build/env_eval_selftest --search-robust-self-test
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib engine/build/env_eval_selftest --probe-self-test
	python3 tools/java_round_fixture.py

# Task 9.3m. Search flags and FICE_POLICY_FAST, the teacher the trainer links.
# Thirty-two threads share one weight cursor, then eight threads search.
distil-share-test: env-build
	mkdir -p engine/build
	policy_cflags="$$($(MAKE) -C engine -s --no-print-directory print-search-cflags)"; \
	$(CC) $$policy_cflags -fopenmp \
		-Ithird_party/PufferLib/ocean/fice -Ithird_party/PufferLib/src \
		-Ithird_party/PufferLib/raylib-5.5_linux_amd64/include -Iengine \
		engine/tests/test_distil_share.c engine/fice_policy.c \
		-Lthird_party/PufferLib/raylib-5.5_linux_amd64/lib -lraylib -lm -ldl -lpthread -fopenmp \
		-o engine/build/test_distil_share
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib engine/build/test_distil_share

# Task 12.1. Off-trace at -O2, then the search tests at the .so's flags.
frozen-search-test: env-build
	mkdir -p engine/build
	$(CC) -std=c11 -O2 -D_POSIX_C_SOURCE=200809L \
		-Ithird_party/PufferLib/ocean/fice -Ithird_party/PufferLib/src \
		-Ithird_party/PufferLib/raylib-5.5_linux_amd64/include \
		engine/tests/test_frozen_off.c \
		-Lthird_party/PufferLib/raylib-5.5_linux_amd64/lib -lraylib -lm -ldl -lpthread \
		-o engine/build/test_frozen_off
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib engine/build/test_frozen_off
	$(MAKE) -C engine lib
	policy_cflags="$$($(MAKE) -C engine -s --no-print-directory print-search-cflags)"; \
	$(CC) $$policy_cflags -D_POSIX_C_SOURCE=200809L \
		-Ithird_party/PufferLib/ocean/fice -Ithird_party/PufferLib/src \
		-Ithird_party/PufferLib/raylib-5.5_linux_amd64/include -Iengine \
		engine/tests/test_frozen_search.c engine/fice_policy.c \
		-Lthird_party/PufferLib/raylib-5.5_linux_amd64/lib -lraylib -lm -ldl -lpthread \
		-o engine/build/test_frozen_search
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib engine/build/test_frozen_search

# 14.3b. Env half of the tactical reset: loader, replay, forced rows, reward and
# terminal rule, state identity across burn-in lengths, log split. Plus the table
# writer and the fidelity scorer. The trainer half is CUDA and runs on the box
# (engine/tests/forced_rows_box.sh); there is no nvcc on this machine.
# Task 16.1b. The hold actions: the scripted engine checks of the ticket's acceptance 3, the padding tool
# and the 42-to-46 loader against the C policy. (The env-level and search checks are in env-test, the agent's
# in bridge-test.)
hold-actions-test: engine
	$(MAKE) -C engine build/test_hold_scripted build/libfice.so
	engine/build/test_hold_scripted third_party/FightingICE7.1/data/characters
	PYTHONPATH=. .venv/bin/python -m unittest tools.test_pad_actions

# Task 16.0a. Contact range measured on the engine (both facings), the
# first-active-frame pin, and the guard detector's synthetic and replay tests.
guard-metrics-test: engine
	$(MAKE) -C engine build/contact_range build/fice_replay
	engine/build/contact_range --check third_party/FightingICE7.1/data/characters > /dev/null
	PYTHONPATH=. .venv/bin/python -m unittest tools.test_guard_metrics
	$(MAKE) -C engine build/guard_scripted build/test_guard build/hold_resolve
	PYTHONPATH=. .venv/bin/python -m unittest tools.test_hold_resolve
	PYTHONPATH=. .venv/bin/python -c "import sys; sys.path.insert(0,'tools'); import eval; eval.build_env_eval()"
	PYTHONPATH=. .venv/bin/python -m unittest tools.test_guard_wrapper

reset-test: env-build
	mkdir -p engine/build
	bash engine/tests/forced_rows_box.sh dry > engine/build/forced_rows_box.dry
	python3 -c "import pathlib; t=pathlib.Path('engine/build/forced_rows_box.dry').read_text(); need=('kernels: ./build.sh fice','kernels: ./puffer forced-self-test','identical: git -C third_party/PufferLib checkout -- src/pufferl.cu src/algo.cu build.sh','identical: FICE_NO_RESET_PATCH=1 bash tools/build_env.sh','identical: checkpoints/fice/ident_<tag>/*.bin','smoke: --train.total_timesteps=200278016','smoke: --env.reset_share=0.3 --env.reset_burnin=32'); missing=[n for n in need if n not in t]; assert not missing, missing"
	$(CC) -std=c11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra \
		-Ithird_party/PufferLib/ocean/fice -Ithird_party/PufferLib/src \
		-Ithird_party/PufferLib/raylib-5.5_linux_amd64/include engine/tests/test_reset.c \
		-Lthird_party/PufferLib/raylib-5.5_linux_amd64/lib -lraylib -lm -ldl -lpthread \
		-o engine/build/test_reset
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib ASAN_OPTIONS=detect_leaks=0 \
		engine/build/test_reset
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib ASAN_OPTIONS=detect_leaks=0 \
		engine/build/test_reset --prefix-closes
	policy_cflags="$$($(MAKE) -C engine -s --no-print-directory print-search-cflags)"; \
	$(CC) -std=c11 -O2 -D_POSIX_C_SOURCE=200809L -Wall -Wextra \
		-Ithird_party/PufferLib/ocean/fice -Ithird_party/PufferLib/src \
		-Ithird_party/PufferLib/raylib-5.5_linux_amd64/include -Iengine \
		-c engine/tests/fice_archive.c -o engine/build/fice_archive.o && \
	$(CC) $$policy_cflags \
		-Ithird_party/PufferLib/ocean/fice -Ithird_party/PufferLib/src -Iengine \
		-c engine/fice_policy.c -o engine/build/fice_archive_policy.o && \
	$(CC) engine/build/fice_archive.o engine/build/fice_archive_policy.o \
		-Lthird_party/PufferLib/raylib-5.5_linux_amd64/lib -lraylib -lm -ldl -lpthread \
		-o engine/build/fice_archive
	$(CC) -std=c11 -O2 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Wno-unused-function \
		-Ithird_party/PufferLib/ocean/fice -Ithird_party/PufferLib/src \
		-Ithird_party/PufferLib/raylib-5.5_linux_amd64/include -Iengine \
		engine/tests/test_reset_search.c engine/fice_policy.c \
		-Lthird_party/PufferLib/raylib-5.5_linux_amd64/lib -lraylib -lm -ldl -lpthread \
		-o engine/build/test_reset_search
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib engine/build/test_reset_search
	PYTHONPATH=. python3 -m unittest tools.test_reset_tools tools.test_reset_canary

# Task 12.6a. Tag polarity, refusal, and prefix replay. The 5,000-entry
# manifest is a separate build, not part of gate.
archive-test: env-build
	mkdir -p engine/build
	policy_cflags="$$($(MAKE) -C engine -s --no-print-directory print-search-cflags)"; \
	$(CC) -std=c11 -O2 -D_POSIX_C_SOURCE=200809L -Wall -Wextra \
		-Ithird_party/PufferLib/ocean/fice -Ithird_party/PufferLib/src \
		-Ithird_party/PufferLib/raylib-5.5_linux_amd64/include -Iengine \
		-c engine/tests/fice_archive.c -o engine/build/fice_archive.o && \
	$(CC) $$policy_cflags \
		-Ithird_party/PufferLib/ocean/fice -Ithird_party/PufferLib/src -Iengine \
		-c engine/fice_policy.c -o engine/build/fice_archive_policy.o && \
	$(CC) engine/build/fice_archive.o engine/build/fice_archive_policy.o \
		-Lthird_party/PufferLib/raylib-5.5_linux_amd64/lib -lraylib -lm -ldl -lpthread \
		-o engine/build/fice_archive
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib \
		PYTHONPATH=. python3 -m unittest tools.test_position_archive

# Task 9.3n. Training-path search versus a direct bonus on the same states.
distil-path-test: env-build
	mkdir -p engine/build
	policy_cflags="$$($(MAKE) -C engine -s --no-print-directory print-search-cflags)"; \
	$(CC) $$policy_cflags \
		-Ithird_party/PufferLib/ocean/fice -Ithird_party/PufferLib/src \
		-Ithird_party/PufferLib/raylib-5.5_linux_amd64/include -Iengine \
		engine/tests/test_distil_path.c engine/fice_policy.c \
		-Lthird_party/PufferLib/raylib-5.5_linux_amd64/lib -lraylib -lm -ldl -lpthread \
		-o engine/build/test_distil_path
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib engine/build/test_distil_path

env-soak: env-build
	$(CC) -std=c11 -O2 -Wall -Wextra -Ithird_party/PufferLib/ocean/fice -Ithird_party/PufferLib/src -Ithird_party/PufferLib/raylib-5.5_linux_amd64/include engine/tests/env_smoke.c -Lthird_party/PufferLib/raylib-5.5_linux_amd64/lib -lraylib -lm -ldl -lpthread -o engine/build/env_smoke
	LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib engine/build/env_smoke --soak

# Task 16.1d. The trainer's env (puf_init from the s47 kwargs) captures both seats' rows and actions
# (FICE_ROWS); env_eval replays the capture and compares every row bit for bit, v3, v4 and v7, in the
# capture's own env and in the evaluator's defaults. The GPU box takes the same capture from the trainer.
row-replay-test: env-build
	$(CC) -std=c11 -O2 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Ithird_party/PufferLib/ocean/fice -Ithird_party/PufferLib/src -Ithird_party/PufferLib/raylib-5.5_linux_amd64/include engine/tests/row_capture.c -Lthird_party/PufferLib/raylib-5.5_linux_amd64/lib -lraylib -lm -ldl -lpthread -o engine/build/row_capture
	$(CC) -std=c11 -O2 -D_POSIX_C_SOURCE=200809L -DFICE_WIRE_SEPARATE -Wall -Wextra -Ithird_party/PufferLib/ocean/fice -Ithird_party/PufferLib/src -Ithird_party/PufferLib/raylib-5.5_linux_amd64/include -Iengine engine/tests/env_eval.c engine/fice_policy.c engine/fice_wire.c -Lthird_party/PufferLib/raylib-5.5_linux_amd64/lib -lraylib -lm -ldl -lpthread -o engine/build/env_eval_replay
	PYTHONPATH=. .venv/bin/python -m unittest tools.test_row_replay

test:
	$(MAKE) -C engine test

lint:
	$(MAKE) -C engine lint

diff:
	$(MAKE) -C engine diff

# Task 8.10c. One recorded Java round, replayed through env_eval and
# libfice.so with a tiny checkpoint: the two copies agree and every catch-up
# decision finds its record. No checkpoint needed, so it is in the gate.
diag-810c:
	$(MAKE) -C engine lib
	PYTHONPATH=. .venv/bin/python -c "import sys; sys.path.insert(0,'tools'); import eval; eval.build_env_eval()"
	PYTHONPATH=. .venv/bin/python tools/diag_810c.py lookup --binary engine/build/env_eval eval/research/8.10c/gate

# The same round against the bridge's own actions. Needs the record's
# checkpoint (the absolute path inside it), so it is not in the gate. The
# 8.10c records predate the catch-up fix, so they fail here by design until
# re-recorded (eval/research/8.10c/gate-fixed/seat0-seed1 is).
diag-810c-parity:
	$(MAKE) -C engine lib
	PYTHONPATH=. .venv/bin/python -c "import sys; sys.path.insert(0,'tools'); import eval; eval.build_env_eval()"
	PYTHONPATH=. .venv/bin/python tools/diag_810c.py parity --binary engine/build/env_eval $(or $(GAMES),eval/research/8.10c/gate-fixed/seat0-seed1)

# Task 8.10d. One recorded round, twinned against env_eval. Needs the
# s19 checkpoints named in the record, so it is not in the gate. A
# divergence fails the target at the first frame.
twin-810d:
	$(MAKE) -C engine lib
	PYTHONPATH=. .venv/bin/python -c "import sys; sys.path.insert(0,'tools'); import eval; eval.build_env_eval()"
	PYTHONPATH=. .venv/bin/python tools/twin_810d.py $(or $(GAMES),eval/research/8.10d/short/seat0-seed1)

# 14P.2b. The frame pool under ThreadSanitizer. No CUDA.
schedule-pool-test:
	mkdir -p engine/build
	$(CC) -std=c11 -O1 -g -fsanitize=thread -fno-sanitize-recover=all -Wall -Wextra -Werror -pthread -Iengine engine/tests/test_frame_pool.c -o engine/build/test_frame_pool
	engine/build/test_frame_pool
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -pthread -fopenmp -Iengine engine/tests/bench_frame_pool.c -o engine/build/bench_frame_pool
	engine/build/bench_frame_pool
	PYTHONPATH=. python3 -m unittest tools.test_schedule_14p2c

gate: lint engine test diff obs-golden patch-check v2-ppo-test env-test distil-share-test distil-path-test frozen-search-test archive-test guard-metrics-test hold-actions-test row-replay-test reset-test schedule-pool-test cxx-check train-link-check wrapper-diff bridge-test bridge-golden bridge-score-test pressure-test probe-smoke threat-probe-test eval-smoke eval-match-smoke run-manifest-check research-check compare-self-test panel-self-test vast-self-test sweep-self-test tournament-self-test gate-self-test diag-810c
	python3 tools/coverage.py fixtures/*/

clean:
	rm -rf runs/
