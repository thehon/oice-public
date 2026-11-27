CC ?= cc
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror -Wshadow -Wconversion
BUILD ?= build
SRC := fice_data.c fice_command.c fice_action.c fice_bot.c fice_engine.c fice_log.c fice_obs.c fice_wire.c
OBJ := $(SRC:%.c=$(BUILD)/%.o)
PIC_OBJ := $(SRC:%.c=$(BUILD)/pic_%.o)
# fice_policy.c wraps third_party/PufferLib/src/puffercpu.c (F6 Task 1) and
# is deliberately excluded from SRC/OBJ/libfice.a: puffercpu.c's unused
# continuous-action helpers carry function-local static state that would
# trip the "no mutable globals in libfice.a" check in `test` below, and its
# own warnings under this file's stricter -Werror/-Wshadow/-Wconversion are
# not ours to fix. Built with a relaxed flag set.
#
# Task 7.0e. ENV_EVAL_CFLAGS is the same string as tools/eval.py
# ENV_EVAL_CFLAGS. Reassociation is what vectorises linear(); -ffast-math
# is not used because it adds -ffinite-math-only. libfice.so stays on
# BRIDGE_POLICY_CFLAGS so the bridge golden stays bit-exact.
ENV_EVAL_CFLAGS := -O3 -march=native -ffp-contract=fast -fassociative-math -fno-signed-zeros -fno-trapping-math -fno-math-errno
POLICY_CFLAGS := -std=c11 $(ENV_EVAL_CFLAGS) -Wall -Wextra
BRIDGE_POLICY_CFLAGS := -std=c11 -O2 -Wall -Wextra
# Task 8.10b2. Search only. Not -march=native: the .so is loaded on another
# machine. Reassociation matches ENV_EVAL_CFLAGS. x86-64-v3 is AVX2 and FMA.
# The search policy's fice_dot clone adds AVX-512 when the CPU has it.
SEARCH_CFLAGS := -std=c11 -O3 -march=x86-64-v3 -ffp-contract=fast -fassociative-math -fno-signed-zeros -fno-trapping-math -fno-math-errno -Wall -Wextra

# Task 9.3l. build.sh and train-link-check compile the teacher with these
# flags plus FICE_POLICY_FAST. The string lives here so it is not copied.
.PHONY: print-search-cflags
print-search-cflags:
	@printf '%s\n' '$(SEARCH_CFLAGS) -DFICE_POLICY_FAST'
POLICY_PIC_OBJ := $(BUILD)/pic_fice_policy.o

.PHONY: all test clean diff lint gate lib
all: $(BUILD)/libfice.a $(BUILD)/fice_replay $(BUILD)/fice_sizes

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: %.c fice.h | $(BUILD)
	$(CC) $(CFLAGS) -I. -c $< -o $@

$(BUILD)/pic_%.o: %.c fice.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -I. -c $< -o $@

$(BUILD)/pic_fice_policy.o: fice_policy.c fice_policy.h fice.h | $(BUILD)
	$(CC) $(BRIDGE_POLICY_CFLAGS) -fPIC -I. -c $< -o $@

$(BUILD)/libfice.a: $(OBJ)
	ar rcs $@ $^

# Task 8.10b. The .so's search is the env unity build plus fice_wire and
# fice_policy. The individual engine objects would duplicate the unity build.
OCEAN_FICE := ../third_party/PufferLib/ocean/fice
RAYLIB_INC := ../third_party/PufferLib/raylib-5.5_linux_amd64/include

$(OCEAN_FICE)/fice_core.h: fice.h fice_guard.h fice_wire.c $(SRC) ../env/ocean/fice/fice.h buffer_profile.h
	mkdir -p $(OCEAN_FICE)
	cp ../env/ocean/fice/fice.h $(OCEAN_FICE)/fice.h
	cp buffer_profile.h $(OCEAN_FICE)/buffer_profile.h
	cp fice.h $(OCEAN_FICE)/fice_core.h
	cp fice_guard.h $(OCEAN_FICE)/fice_guard.h
	cp $(SRC) fice_wire.c $(OCEAN_FICE)/
	sed -i 's/#include "fice.h"/#include "fice_core.h"/' $(OCEAN_FICE)/fice_*.c

$(BUILD)/pic_fice_policy_fast.o: fice_policy.c fice_policy.h fice.h | $(BUILD)
	$(CC) $(SEARCH_CFLAGS) -fPIC -DFICE_POLICY_FAST -I. -c $< -o $@

$(BUILD)/pic_fice_search_tu.o: fice_search.c fice_search_impl.h fice_teacher_diag.h fice_distil_impl.h fice_probe_impl.h fice_probe.h fice_policy.h $(OCEAN_FICE)/fice_core.h | $(BUILD)
	$(CC) $(SEARCH_CFLAGS) -fPIC -D_POSIX_C_SOURCE=200809L -DFICE_WIRE_SEPARATE \
	  -I$(OCEAN_FICE) -I../third_party/PufferLib/src -I$(RAYLIB_INC) -I. \
	  -c fice_search.c -o $@

# One search. Everything in this object except the five fice_search_*
# entry points becomes local. The exported simulator is the -O2 unity
# build below; the plain policy is pic_fice_policy.o. The search keeps
# its own fast engine and fast policy.
$(BUILD)/pic_fice_search.o: $(BUILD)/pic_fice_search_tu.o $(BUILD)/pic_fice_policy_fast.o | $(BUILD)
	$(CC) -r -nostdlib -o $(BUILD)/pic_fice_search.reloc.o $(BUILD)/pic_fice_search_tu.o $(BUILD)/pic_fice_policy_fast.o
	nm --defined-only $(BUILD)/pic_fice_search.reloc.o | awk '$$2 ~ /[A-Z]/ {print $$3}' | \
	  grep -vx -e fice_search_create -e fice_search_observe -e fice_search_decide \
	    -e fice_search_round_reset -e fice_search_free -e fice_search_policy_rng \
	    -e fice_search_honest_misses -e fice_search_set_match -e fice_search_set_opponent_model \
	    -e fice_search_set_opponent_models \
	    -e fice_search_set_opponent_posterior -e fice_search_get_opponent_posterior \
	    -e fice_search_set_threat -e fice_search_threat_fired -e fice_search_threat_none \
	    -e fice_search_threat_actions \
	    -e fice_search_set_lead -e fice_search_set_extend -e fice_search_set_guard -e fice_search_guard_stats -e fice_search_set_deadline -e fice_search_set_frame_start -e fice_search_set_timing -e fice_search_timing -e fice_search_deadline_stats -e fice_search_deadline_counts -e fice_search_set_dfb -e fice_search_dfb_stats -e fice_search_note_hold -e fice_search_work \
	    -e fice_search_set_lead_inline -e fice_search_begin -e fice_search_collect \
	    -e fice_search_set_robust -e fice_search_robust_stats \
	    -e fice_search_lead_stats -e fice_search_diag_enable -e fice_search_diag_get \
	    -e fice_search_factor_diag_enable -e fice_search_factor_diag_get \
	    -e fice_search_create_shared -e fice_search_set_clock -e fice_search_set_episode \
	    -e fice_search_set_policy_rng -e fice_search_set_read_scope \
	    -e fice_search_prepare -e fice_search_last_kind -e fice_search_last_ms \
	    -e fice_search_private_bytes \
	    -e fice_probe_create -e fice_probe_free -e fice_probe_round_start \
	    -e fice_probe_set_match -e fice_probe_step_keys -e fice_probe_set_action \
	    -e fice_probe_observe -e fice_probe_truth_obs -e fice_probe_set_context -e fice_probe_run -e fice_probe_run_list -e fice_probe_run_branches \
	  > $(BUILD)/pic_fice_search.syms
	objcopy --localize-symbols=$(BUILD)/pic_fice_search.syms $(BUILD)/pic_fice_search.reloc.o $@

# Task 8.10b2. Exported fice_step and the rest of the simulator. -O2, same
# flags as the search TU before this task, so the bridge golden stays
# bit-exact. Not SEARCH_CFLAGS: reassociation changed a signed zero.
$(BUILD)/pic_fice_so_engine.o: fice_so_engine.c $(OCEAN_FICE)/fice_core.h | $(BUILD)
	$(CC) $(BRIDGE_POLICY_CFLAGS) -fPIC -D_POSIX_C_SOURCE=200809L -DFICE_WIRE_SEPARATE \
	  -I$(OCEAN_FICE) -I../third_party/PufferLib/src -I$(RAYLIB_INC) -I. \
	  -c fice_so_engine.c -o $@

# env_eval keeps its own engine at ENV_EVAL_CFLAGS. This copy's engine and
# policy are local; the entry points stay global.
$(BUILD)/pic_fice_search_eval.o: $(BUILD)/pic_fice_search_tu.o $(BUILD)/pic_fice_policy_fast.o | $(BUILD)
	$(CC) -r -nostdlib -o $(BUILD)/pic_fice_search_eval.reloc.o $(BUILD)/pic_fice_search_tu.o $(BUILD)/pic_fice_policy_fast.o
	nm --defined-only $(BUILD)/pic_fice_search_eval.reloc.o | awk '$$2 ~ /[A-Z]/ {print $$3}' | \
	  grep -vx -e search_choose -e search_workers_release -e honest_clear -e honest_release \
	    -e honest_at_get -e honest_note_frame -e honest_note_actions -e honest_note_hold -e honest_ready \
	    -e search_lead_begin -e search_lead_collect -e search_lead_cancel \
	    -e search_live_bookkeeping -e search_choose_diag \
	    -e fice_search_create -e fice_search_observe -e fice_search_decide \
	    -e fice_search_round_reset -e fice_search_free -e fice_search_policy_rng \
	    -e fice_search_honest_misses -e fice_search_set_match -e fice_search_set_opponent_model \
	    -e fice_search_set_opponent_models \
	    -e fice_search_set_opponent_posterior -e fice_search_get_opponent_posterior \
	    -e search_profile_print \
	    -e fice_search_set_threat -e fice_search_threat_fired -e fice_search_threat_none \
	    -e fice_search_threat_actions -e search_threat_print \
	    -e fice_search_set_lead -e fice_search_set_extend -e fice_search_set_guard -e fice_search_guard_stats -e fice_search_set_deadline -e fice_search_set_frame_start -e fice_search_set_timing -e fice_search_timing -e fice_search_deadline_stats -e fice_search_deadline_counts -e fice_search_set_dfb -e fice_search_dfb_stats -e fice_search_note_hold -e fice_extend_common -e fice_search_work \
	    -e fice_search_set_robust -e fice_search_robust_stats -e fice_search_begin \
	    -e fice_search_set_clock -e fice_search_set_policy_rng -e fice_search_set_read_scope -e fice_search_last_kind \
	    -e fice_search_diag_enable -e fice_search_diag_get \
	    -e fice_search_factor_diag_enable -e fice_search_factor_diag_get \
	  > $(BUILD)/pic_fice_search_eval.syms
	objcopy --localize-symbols=$(BUILD)/pic_fice_search_eval.syms $(BUILD)/pic_fice_search_eval.reloc.o $@

ifeq ($(shell uname -s),Darwin)
# Apple ld has no version scripts; derive its export list from fice.exports so there is one source of truth.
$(BUILD)/fice.exports.darwin: fice.exports | $(BUILD)
	sed -n 's/^[[:space:]]*\(fice_[A-Za-z0-9_]*\);[[:space:]]*$$/_\1/p' $< > $@

$(BUILD)/libfice.so: $(BUILD)/pic_fice_search.o $(BUILD)/pic_fice_so_engine.o $(BUILD)/pic_fice_wire.o $(POLICY_PIC_OBJ) $(BUILD)/fice.exports.darwin | $(BUILD)
	$(CC) -shared -Wl,-exported_symbols_list,$(BUILD)/fice.exports.darwin -o $@ $(BUILD)/pic_fice_search.o $(BUILD)/pic_fice_so_engine.o $(BUILD)/pic_fice_wire.o $(POLICY_PIC_OBJ) -lpthread -lm
else
$(BUILD)/libfice.so: $(BUILD)/pic_fice_search.o $(BUILD)/pic_fice_so_engine.o $(BUILD)/pic_fice_wire.o $(POLICY_PIC_OBJ) fice.exports | $(BUILD)
	$(CC) -shared -Wl,--version-script=fice.exports -o $@ $(BUILD)/pic_fice_search.o $(BUILD)/pic_fice_so_engine.o $(BUILD)/pic_fice_wire.o $(POLICY_PIC_OBJ) -lpthread -lm
endif

lib: $(BUILD)/libfice.so
	@# Task 8.10a. The bridge .so must export the simulator entry points and
	@# keep engine internals hidden. Darwin nm has no -D; fall back to -gU.
	@syms=$$(nm -D --defined-only $(BUILD)/libfice.so 2>/dev/null | awk '{print $$NF}' | sed 's/^_//; s/@@.*//'); \
	if [ -z "$$syms" ]; then syms=$$(nm -gU $(BUILD)/libfice.so | awk '{print $$NF}' | sed 's/^_//; s/@@.*//'); fi; \
	for s in fice_config_default fice_load_char fice_init fice_step fice_delayed_view \
		fice_state_from_frame fice_state_from_wire fice_obs_project \
		fice_proj_new fice_proj_free fice_proj_load fice_proj_obs fice_proj_guard \
		fice_mask_macros_from_wire_cost fice_obs_fill_v6_wire fice_obs_fill_v7_wire fice_read_size fice_read_reset fice_read_update_wire fice_read_fill fice_read_gaps fice_read_update_raw fice_action_keys4 fice_cc_keys fice_snap_size fice_snap_reset_buf fice_obs_fill_v9_wire fice_policy_hold_actions fice_policy_cadence_cc fice_policy_use_live_control fice_policy_last_value \
		fice_search_create fice_search_observe \
		fice_search_decide fice_search_round_reset fice_search_free fice_search_policy_rng \
		fice_search_honest_misses fice_search_set_match fice_search_set_lead \
		fice_search_set_extend fice_search_set_guard fice_search_guard_stats fice_search_set_deadline fice_search_set_frame_start fice_search_set_timing fice_search_timing fice_search_deadline_stats fice_search_deadline_counts fice_search_set_dfb fice_search_dfb_stats fice_search_note_hold fice_search_work \
		fice_search_set_lead_inline \
		fice_search_begin fice_search_collect fice_search_lead_stats \
		fice_search_diag_enable fice_search_diag_get \
		fice_search_create_shared fice_search_set_clock fice_search_set_episode \
		fice_search_set_policy_rng fice_search_set_read_scope \
		fice_search_prepare fice_search_last_kind fice_search_last_ms \
		fice_search_private_bytes \
		fice_probe_create fice_probe_free fice_probe_round_start \
		fice_probe_set_match fice_probe_step_keys fice_probe_set_action \
		fice_probe_observe fice_probe_truth_obs fice_probe_set_context fice_probe_run fice_probe_run_list fice_probe_run_branches \
		fice_policy_store_probs fice_policy_state_size fice_policy_state_save \
		fice_policy_state_load; do \
	  printf '%s\n' "$$syms" | grep -qx "$$s" || { echo "libfice.so does not export $$s"; exit 1; }; \
	done; \
	for s in fice_start_round fice_command_table fice_wire_from_frame fice_obs_project_wire; do \
	  if printf '%s\n' "$$syms" | grep -qx "$$s"; then echo "libfice.so exports $$s"; exit 1; fi; \
	done
	@# prfeedback.md S9: "no mutable globals in libfice.a" (test, below)
	@# does not see libfice.so, which is what the bridge actually loads and
	@# which does link fice_policy.c/puffercpu.c. Same check, allowlisted:
	@# toolchain-emitted symbols present in any shared object, plus
	@# 14.3b: fice_reset_lock and fice_reset_shared are the trainer's one shared reset
	@# table (env/ocean/fice/fice.h). The bridge never loads a table; they stay NULL.
	@# 16.1d: fice_rows_* are the trainer's FICE_ROWS capture state; off (state 1) unless the variable is set.
	@# puffercpu.c's _randn/_gaussian_sample statics (has_spare/spare --
	@# dead state, this project has no continuous action head, POLICY_CFLAGS'
	@# own comment above explains why fixing puffercpu.c itself is out of
	@# scope). GNU nm spells them has_spare.N and spare.N; Apple clang
	@# spells them __randn.has_spare and __randn.spare. Task 8.10b2:
	@# __cpu_model and __cpu_features2 are GCC's target_clones resolver,
	@# not project state. Anything else here is a real regression.
	@test -z "$$(nm $(BUILD)/libfice.so 2>/dev/null | grep -E ' [bBCdD] ' | grep -v 'fice_forecast_' | grep -vE \
		'_DYNAMIC$$|_GLOBAL_OFFSET_TABLE_$$|__TMC_END__$$|__dso_handle$$|__do_global_dtors_aux_fini_array_entry$$|__frame_dummy_init_array_entry$$|completed\.[0-9]+$$|has_spare\.[0-9]+$$|spare\.[0-9]+$$|_*randn\.has_spare$$|_*randn\.spare$$|__cpu_model$$|__cpu_features2$$|fice_reset_lock$$|fice_reset_shared$$|fice_rows_(out|owner|left|state)$$' || true)"

$(BUILD)/fice_replay: tests/fice_replay.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -I. $< $(BUILD)/libfice.a -o $@

# Task 18.3b. The BC observation materializer: a recorded game's key streams and labels in, spec-9 rows out.
$(BUILD)/bc_materialize: tests/bc_materialize.c fice_bc_obs.h $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/guard_scripted: tests/guard_scripted.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/hold_resolve: tests/hold_resolve.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/test_hold_scripted: tests/test_hold_scripted.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/contact_range: tests/contact_range.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/fice_rebuild_dump: tests/fice_rebuild_dump.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/fice_sizes: tests/fice_sizes.c fice.h | $(BUILD)
	$(CC) $(CFLAGS) -I. $< -o $@

$(BUILD)/test_empty: tests/empty.c | $(BUILD)
	$(CC) $(CFLAGS) $< -o $@

$(BUILD)/test_empty_asan: tests/empty.c | $(BUILD)
	$(CC) $(CFLAGS) -fsanitize=address,undefined -fno-sanitize-recover=all -g $< -o $@

$(BUILD)/test_data: tests/test_data.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/test_data_asan: tests/test_data.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -fsanitize=address,undefined -fno-sanitize-recover=all -g -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/test_command: tests/test_command.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/test_action: tests/test_action.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/test_action_asan: tests/test_action.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -fsanitize=address,undefined -fno-sanitize-recover=all -g -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/test_obs_priv: tests/test_obs_priv.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/test_obs_priv_asan: tests/test_obs_priv.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -fsanitize=address,undefined -fno-sanitize-recover=all -g -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/test_gas: tests/test_gas.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/test_gas_asan: tests/test_gas.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -fsanitize=address,undefined -fno-sanitize-recover=all -g -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/test_obs: tests/test_obs.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/test_obs_asan: tests/test_obs.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -fsanitize=address,undefined -fno-sanitize-recover=all -g -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/test_wire: tests/test_wire.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/test_bots: tests/test_bots.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/obs_dump: tests/obs_dump.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -I. $< $(BUILD)/libfice.a -lm -o $@

$(BUILD)/test_command_asan: tests/test_command.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -fsanitize=address,undefined -fno-sanitize-recover=all -g -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/test_guard: tests/test_guard.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/test_guard_asan: tests/test_guard.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -fsanitize=address,undefined -fno-sanitize-recover=all -g -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/test_step: tests/test_step.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/test_step_asan: tests/test_step.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -fsanitize=address,undefined -fno-sanitize-recover=all -g -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/test_state: tests/test_state.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/test_state_asan: tests/test_state.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -fsanitize=address,undefined -fno-sanitize-recover=all -g -I. $< $(BUILD)/libfice.a -o $@

$(BUILD)/test_match_asan: tests/test_match.c $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(CFLAGS) -fsanitize=address,undefined -fno-sanitize-recover=all -g -I. $< $(BUILD)/libfice.a -o $@

# fice_policy.c is compiled here, not via libfice.a -- see the POLICY_CFLAGS
# comment above -- so both variants list it as an extra source alongside
# the test file.
$(BUILD)/test_policy: tests/test_policy.c fice_policy.c fice_policy.h $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(POLICY_CFLAGS) -I. tests/test_policy.c fice_policy.c $(BUILD)/libfice.a -lm -o $@

# 18.2c2. The resmlp CPU forward, its sidecar rules and its state contract; also the CLI tools/test_resmlp_cpu.py drives.
$(BUILD)/test_resmlp: tests/test_resmlp.c fice_policy.c fice_policy.h $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(POLICY_CFLAGS) -I. tests/test_resmlp.c fice_policy.c $(BUILD)/libfice.a -lm -o $@

$(BUILD)/test_resmlp_asan: tests/test_resmlp.c fice_policy.c fice_policy.h $(BUILD)/libfice.a | $(BUILD)
	$(CC) -std=c11 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -I. \
		tests/test_resmlp.c fice_policy.c $(BUILD)/libfice.a -lm -o $@

$(BUILD)/test_policy_asan: tests/test_policy.c fice_policy.c fice_policy.h $(BUILD)/libfice.a | $(BUILD)
	$(CC) $(POLICY_CFLAGS) -fsanitize=address,undefined -fno-sanitize-recover=all -g -I. \
		tests/test_policy.c fice_policy.c $(BUILD)/libfice.a -lm -o $@

test: lint all $(BUILD)/test_empty $(BUILD)/test_empty_asan $(BUILD)/test_data $(BUILD)/test_data_asan $(BUILD)/test_command $(BUILD)/test_command_asan $(BUILD)/test_action $(BUILD)/test_action_asan $(BUILD)/test_gas $(BUILD)/test_gas_asan $(BUILD)/test_obs $(BUILD)/test_obs_asan $(BUILD)/test_obs_priv $(BUILD)/test_obs_priv_asan $(BUILD)/test_wire $(BUILD)/test_bots $(BUILD)/test_step $(BUILD)/test_step_asan $(BUILD)/test_guard $(BUILD)/test_guard_asan $(BUILD)/test_state $(BUILD)/test_state_asan $(BUILD)/test_match_asan $(BUILD)/test_policy $(BUILD)/test_policy_asan $(BUILD)/test_resmlp $(BUILD)/test_resmlp_asan
	$(BUILD)/test_empty
	ASAN_OPTIONS=detect_leaks=0 $(BUILD)/test_empty_asan
	$(BUILD)/test_data ../third_party/FightingICE7.1/data/characters
	ASAN_OPTIONS=detect_leaks=0 $(BUILD)/test_data_asan ../third_party/FightingICE7.1/data/characters
	$(BUILD)/test_command
	ASAN_OPTIONS=detect_leaks=0 $(BUILD)/test_command_asan
	$(BUILD)/test_action ../third_party/FightingICE7.1/data/characters
	ASAN_OPTIONS=detect_leaks=0 $(BUILD)/test_action_asan ../third_party/FightingICE7.1/data/characters
	$(BUILD)/test_gas
	ASAN_OPTIONS=detect_leaks=0 $(BUILD)/test_gas_asan
	$(BUILD)/test_obs
	$(BUILD)/test_obs_priv ../third_party/FightingICE7.1/data/characters
	ASAN_OPTIONS=detect_leaks=0 $(BUILD)/test_obs_priv_asan ../third_party/FightingICE7.1/data/characters
	ASAN_OPTIONS=detect_leaks=0 $(BUILD)/test_obs_asan
	$(BUILD)/test_wire ../third_party/FightingICE7.1/data/characters
	$(BUILD)/test_bots ../third_party/FightingICE7.1/data/characters
	$(BUILD)/test_step ../third_party/FightingICE7.1/data/characters
	$(BUILD)/test_guard ../third_party/FightingICE7.1/data/characters
	ASAN_OPTIONS=detect_leaks=0 $(BUILD)/test_guard_asan ../third_party/FightingICE7.1/data/characters
	ASAN_OPTIONS=detect_leaks=0 $(BUILD)/test_step_asan ../third_party/FightingICE7.1/data/characters
	$(BUILD)/test_state ../third_party/FightingICE7.1/data/characters
	ASAN_OPTIONS=detect_leaks=0 $(BUILD)/test_state_asan ../third_party/FightingICE7.1/data/characters
	ASAN_OPTIONS=detect_leaks=0 $(BUILD)/test_match_asan ../third_party/FightingICE7.1/data/characters
	$(BUILD)/test_policy
	ASAN_OPTIONS=detect_leaks=0 $(BUILD)/test_policy_asan
	$(BUILD)/test_resmlp
	ASAN_OPTIONS=detect_leaks=0 $(BUILD)/test_resmlp_asan
	@test -z "$$(nm $(BUILD)/libfice.a | grep -E ' [bBCdD] ' | grep -v 'fice_forecast_' || true)"
	@test -z "$$(grep -nE '\b(time|clock|gettimeofday|rand|srand|random)[[:space:]]*\(' *.c || true)"

lint:
	@awk 'length($$0) > 120 { printf "%s:%d: line is %d columns (maximum 120)\\n", FILENAME, FNR, length($$0); bad = 1 } END { exit bad }' *.[ch] tests/*.[ch]

diff: all
	cd .. && tools/diff_all.sh

gate: lint all test diff

clean:
	rm -rf $(BUILD)
