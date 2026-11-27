"""The FightingICE adapter. Decisions use delayed frames only."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import time

from pyftg import AIInterface, Key

from .fice import Engine, _attack_values, _integer
from .policy import Policy

LATE_NS = 16_670_000  # one 60 Hz frame, as eval_bridge's latency block counts it


ROOT = Path(__file__).resolve().parents[1]
CHARS_DIR = ROOT / "third_party/FightingICE7.1/data/characters"
_BITS = (("A", 1), ("B", 2), ("C", 4), ("U", 8), ("D", 16), ("L", 32), ("R", 64))


def _merge_threat_actions(left: str, right: str) -> str:
    """`NAME count` pairs from the C summary, summed across matches."""
    counts: dict[str, int] = {}
    order: list[str] = []
    for text in (left, right):
        parts = text.split()
        for i in range(0, len(parts) - 1, 2):
            name, count = parts[i], int(parts[i + 1])
            if name not in counts:
                order.append(name)
            counts[name] = counts.get(name, 0) + count
    return " ".join(f"{name} {counts[name]}" for name in order)


def _compact_attack(attack) -> dict:
    """The attack fields Engine.pack writes. empty_flag stays explicit."""
    if attack is None or bool(getattr(attack, "empty_flag", True)):
        return {"empty": True}
    left, right, top, bottom, speed_x, speed_y, active, current_frame, hit_damage, attack_type = _attack_values(attack)
    return {
        "empty": False,
        "left": left, "right": right, "top": top, "bottom": bottom,
        "speed_x": speed_x, "speed_y": speed_y, "active": active,
        "current_frame": current_frame, "hit_damage": hit_damage,
        "attack_type": attack_type,
    }


def compact_delayed(frame) -> dict:
    """Delayed frame reduced to the fields the wire packer reads.

    Task 8.10c. The full pyftg dict repeats graphic sizes and setting
    hitboxes the search never sees. Pack's inputs are the delayed frame
    the checks compare.
    """
    if frame is None:
        return {"empty": True, "current_frame_number": -1, "characters": []}
    number = int(getattr(frame, "current_frame_number", -1))
    if bool(getattr(frame, "empty_flag", True)):
        return {"empty": True, "current_frame_number": number, "characters": []}
    characters = []
    for fighter in getattr(frame, "character_data", ()) or ():
        projectiles = []
        for projectile in list(getattr(fighter, "projectile_attack", ()))[:3]:
            projectiles.append(_compact_attack(projectile))
        characters.append({
            "hp": int(fighter.hp),
            "energy": int(fighter.energy),
            "left": int(fighter.left),
            "right": int(fighter.right),
            "top": int(fighter.top),
            "bottom": int(fighter.bottom),
            "speed_x": int(fighter.speed_x),
            "speed_y": int(fighter.speed_y),
            "remaining_frame": int(fighter.remaining_frame),
            "hit_count": int(fighter.hit_count),
            "state": _integer(fighter.state),
            "action": _integer(fighter.action),
            "front": bool(fighter.front),
            "control": bool(fighter.control),
            "hit_confirm": bool(fighter.hit_confirm),
            "attack": _compact_attack(fighter.attack_data),
            "projectiles": projectiles,
        })
    return {"empty": False, "current_frame_number": number, "characters": characters}


_POSTERIOR_MODES = {"off": 0, "log": 1, "use": 2, 0: 0, 1: 1, 2: 2}


def _posterior_mode(value) -> int:
    """Task 12.10d. None or off is 0. log is 1, use is 2."""
    if value is None:
        return 0
    if value in _POSTERIOR_MODES:
        return _POSTERIOR_MODES[value]
    raise ValueError(f"search_opponent_posterior must be off, log, or use, not {value!r}")


def _positive_limit(value, name: str):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, not {value!r}")
    return int(value)


def per_game_seed(cell_seed: int, game_index: int, seat: int) -> int:
    """Mix the cell seed, the game index and the seat. The result is never 0."""
    x = int(cell_seed) & 0xFFFFFFFF
    x = (x * 1664525 + (int(game_index) & 0xFFFFFFFF) + 1) & 0xFFFFFFFF
    x = (x * 1664525 + (int(seat) & 0xFFFFFFFF) + 1) & 0xFFFFFFFF
    return int(x or 1)


def _policy_rng_value(policy) -> int | None:
    rng = getattr(policy, "_rng", None)
    if rng is None:
        return None
    return int(rng.value)


class PufferAgent(AIInterface):
    def __init__(self, policy: Policy, engine: Engine | None = None, round_frames: int = 3600,
                 action_repeat: int = 4, record: str | None = None, policy_cadence: str = "frame",
                 search: str | None = None, honest: int = 1, search_threads: int = 1,
                 search_seed: int = 1, search_lead: int = 0, name: str = "PufferAgent",
                 record_diag: bool = False, rounds: int = 3, opponent: dict | None = None,
                 record_max_frames: int | None = None, record_max_games: int | None = None,
                 delay: int = 14,                  search_opponent_weights: str | None = None,
                 search_opponent_models: list[tuple[str, float]] | None = None,
                 search_opponent_posterior: str | int | None = None,
                 search_threat: int = 0, search_extend: tuple[int, int] | None = None,
                 search_guard: int = 0, search_crn: int = 0,
                 guard_wrapper: str | None = None, guard_margin: int = 0,
                 guard_log: str | None = None, decision_log: str | None = None,
                 search_deadline_ms: float = 0.0, timing_log: str | None = None,
                 search_dfb_table: str | None = None,
                 robust_override: bool = False,
                 robust_budget: str = "equal", per_game_seed: bool = False,
                 cell_seed: int = 1, game_index_base: int = 0, read_scope: str = "match",
                 cadence_mode: str | None = None):
        if read_scope not in ("match", "round"):
            raise ValueError(f"read_scope must be match or round, not {read_scope!r}")
        # 17.4b1. match (today's behaviour): the v8 tracker is made at initialize and runs on across rounds. round: it is
        # made again at every round_end, like the env's, and the search shadow's is reset by search_round_reset.
        self._read_scope = read_scope
        if policy_cadence not in ("decision", "frame"):
            raise ValueError(f"policy_cadence must be decision or frame, not {policy_cadence!r}")
        self.policy, self.engine = policy, engine or Engine()
        # Task 18.1c. cadence_mode "cc" is the native CommandCenter queue (engine/fice.h cadence_cc): the agent acts
        # whenever its key queue is empty and sends the queued keys one per frame, with no neutral padding. None reads
        # the policy's sidecar (CheckpointPolicy.cadence_mode); "repeat" is the old 4-frame clock, unchanged.
        mode = cadence_mode if cadence_mode is not None else getattr(policy, "cadence_mode", "repeat")
        if mode not in ("repeat", "cc"):
            raise ValueError(f"cadence_mode must be repeat or cc, not {mode!r}")
        self._cc = mode == "cc"
        self._cc_keys = [0, 0, 0]
        self._cc_pos = 0
        self._cc_len = 0
        # The live control flag Java passed to the last get_information (AIInterface.java:50-56).
        self._is_control = False
        self.round_frames, self.action_repeat = round_frames, action_repeat
        self.rounds = int(rounds)
        self.policy_cadence = policy_cadence
        self._record_path = Path(record) if record else None
        self._delayed = None; self._player = True; self._call = 0
        self._keys = [0, 0, 0]; self._current = 0; self._tick = 0
        self._macro = 0
        self._ctrl = {"valid": False, "action": 0, "key": 0, "phase": 0}
        self._hist_keys = []
        self._hist_macros = []
        self._macros9 = []
        self._super_cost = 150; self._records = []; self._latency_ns = []
        self.reset_count = 0
        self._search = None
        self._search_spec = None
        self._honest = int(honest)
        self._search_threads = int(search_threads)
        self._search_seed = int(search_seed)
        self._per_game_seed = bool(per_game_seed)
        self._cell_seed = int(cell_seed)
        self._game_index_base = int(game_index_base)
        if self._game_index_base < 0:
            raise ValueError("game_index_base must be >= 0")
        self._search_lead = int(search_lead)
        if search_extend is not None and search is None:
            raise ValueError("search_extend requires search")
        if search_extend is not None and (len(search_extend) != 2
                                           or search_extend[0] < 1 or search_extend[1] < 1):
            raise ValueError(f"search_extend must be STEP,CAP, not {search_extend!r}")
        self._search_extend = None if search_extend is None else (int(search_extend[0]), int(search_extend[1]))
        self._guard_stats = {"decisions": 0, "candidates": 0, "chosen": 0, "gap_sum": 0, "gap_n": 0}
        # Task 16.5. The guard candidate and common random numbers, both off by default.
        if search_guard not in (0, 1) or search_crn not in (0, 1):
            raise ValueError("search_guard and search_crn are 0 or 1")
        if (search_guard or search_crn) and search is None:
            raise ValueError("search_guard and search_crn require search")
        self._search_guard = int(search_guard)
        self._search_crn = int(search_crn)
        # Task 16.8. The anytime deadline (ms, 0 off) and the per-decision timing log (off by default).
        if isinstance(search_deadline_ms, bool) or not (0.0 <= float(search_deadline_ms) <= 1000.0):
            raise ValueError("search_deadline_ms is 0 to 1000")
        if search_deadline_ms and search is None:
            raise ValueError("search_deadline_ms requires search")
        if timing_log and search is None:
            raise ValueError("timing_log requires search")
        self._dl_ms = float(search_deadline_ms)
        # Task 16.9. A file of 96 whitespace-separated probabilities; off when omitted.
        self._dfb_table = None
        self._dfb_stats = {"checked": 0, "fired": 0}
        self._dfb_path = search_dfb_table
        if search_dfb_table:
            if search is None:
                raise ValueError("search_dfb_table requires search")
            values = [float(x) for x in Path(search_dfb_table).read_text().split()]
            if len(values) != 96 or not all(0.0 <= x <= 1.0 for x in values):
                raise ValueError("the DFB table is 96 probabilities in 0..1")
            self._dfb_table = values
        self._timing_log = Path(timing_log) if timing_log else None
        self._timing_rows = []
        self._tm_begin = None
        self._tm_pending = None
        self._deadline_stats = {"decisions": 0, "cut": 0, "none": 0, "rounds": 0}
        if self._timing_log is not None:
            self._timing_log.parent.mkdir(parents=True, exist_ok=True)
        self._search_work = {"frames": 0, "forwards": 0, "extended": 0, "decisions": 0,
                             "endpoint_sum": 0, "fallbacks": 0, "wall_ms": 0.0}
        self._lead_stats = {"collects": 0, "waits": 0, "fallbacks": 0,
                            "wait_ms_sum": 0.0, "wait_ms_max": 0.0}
        self._search_opponent_weights = (
            None if search_opponent_weights is None else str(search_opponent_weights))
        self._search_opponent_models = (
            None if search_opponent_models is None else
            [(str(path), float(weight)) for path, weight in search_opponent_models])
        if self._search_opponent_weights is not None and search is None:
            raise ValueError("search_opponent_weights requires search")
        if self._search_opponent_models is not None and search is None:
            raise ValueError("search_opponent_models requires search")
        if self._search_opponent_weights is not None and self._search_opponent_models is not None:
            raise ValueError("search_opponent_models is exclusive with search_opponent_weights")
        if self._search_opponent_models is not None:
            if not (1 <= len(self._search_opponent_models) <= 4):
                raise ValueError("search_opponent_models needs 1 to 4 members")
            for path, weight in self._search_opponent_models:
                if not (weight > 0.0):
                    raise ValueError(f"search_opponent_models weight must be positive, not {weight}")
                if path != "self" and not path:
                    raise ValueError("search_opponent_models path is empty")
        self._robust_override = bool(robust_override)
        self._robust_budget = str(robust_budget)
        if self._robust_budget not in ("equal", "full"):
            raise ValueError("robust_budget must be equal or full")
        if self._robust_override and search is None:
            raise ValueError("robust_override requires search")
        if self._robust_override and self._search_opponent_models is None:
            raise ValueError("robust_override requires search_opponent_models")
        # Task 16.0b. Off by default. G1 and G2 hold a key on every frame of a
        # decision and that key is the key of record (the search, the key
        # history, the observation's controller block and the records see it).
        if guard_wrapper not in (None, "G0", "G1", "G2"):
            raise ValueError(f"guard_wrapper must be G0, G1 or G2, not {guard_wrapper!r}")
        if isinstance(guard_margin, bool) or not isinstance(guard_margin, int) \
                or not (0 <= guard_margin <= 400):
            raise ValueError(f"guard_margin must be an integer in 0..400, not {guard_margin!r}")
        if guard_wrapper in (None, "G0") and guard_margin != 0:
            raise ValueError("guard_margin requires G1 or G2")
        # G0 is the wrapper off with the mismatch log on, the baseline the
        # other arms are read against. It sends the policy's own keys.
        self._guard_logging = guard_wrapper is not None
        self._guard_mode = {None: 0, "G0": 0, "G1": 1, "G2": 2}[guard_wrapper]
        self._guard_name = guard_wrapper
        self._guard_margin = int(guard_margin)
        self._hold = None
        self._guard_rows = []
        self._frame_actions = {}
        self._frame_control = {}
        self._guard_log = Path(guard_log) if guard_log else None
        if self._guard_logging and self._guard_log is None:
            raise ValueError("guard_wrapper requires guard_log (the mismatch log)")
        if not self._guard_logging and self._guard_log is not None:
            raise ValueError("guard_log requires guard_wrapper")
        if self._guard_log is not None:
            self._guard_log.parent.mkdir(parents=True, exist_ok=True)
        # Task 16.7. One JSONL line per decision: what the guard rule offered and what was chosen. It reads
        # state and writes a file; it never changes an action, a seed or a mask the policy or search sees.
        self._decision_log = Path(decision_log) if decision_log else None
        self._decision_rows = []
        if self._decision_log is not None:
            self._decision_log.parent.mkdir(parents=True, exist_ok=True)
        self._search_threat = int(search_threat)
        if self._search_threat < 0:
            raise ValueError("search_threat must be >= 0")
        if self._search_threat > 0 and search is None:
            raise ValueError("search_threat requires search")
        if search is not None and self._search_threat > int(honest) - 1:
            raise ValueError(
                f"search_threat {self._search_threat} needs honest P with Q <= P - 1")
        self._search_opponent_posterior = _posterior_mode(search_opponent_posterior)
        if self._search_opponent_posterior and search is None:
            raise ValueError("search_opponent_posterior requires search")
        if self._search_opponent_posterior and self._search_opponent_models is None:
            raise ValueError("search_opponent_posterior requires search_opponent_models")
        if self._search_opponent_posterior and len(self._search_opponent_models) < 2:
            raise ValueError("search_opponent_posterior needs at least 2 members")
        self._last_round_posterior = None
        self._threat_fired = 0
        self._threat_none = 0
        self._threat_actions = ""
        if self._search_lead < 0 or self._search_lead >= self.action_repeat:
            raise ValueError(
                f"search_lead must be in 0..{self.action_repeat - 1}, not {search_lead}")
        self._match_seed = int(search_seed)
        self._record_diag = bool(record_diag)
        self._opponent = dict(opponent) if opponent else None
        self._record_max_frames = _positive_limit(record_max_frames, "record_max_frames")
        self._record_max_games = _positive_limit(record_max_games, "record_max_games")
        if isinstance(delay, bool) or not isinstance(delay, int) or delay < 0:
            raise ValueError(f"delay must be an integer >= 0, not {delay!r}")
        self._delay = int(delay)
        self._round_index = 0
        self._interrupted = False
        self._c1 = "ZEN"
        self._c2 = "ZEN"
        self._name = name
        if search is not None:
            parts = [int(part) for part in str(search).split(",")]
            if len(parts) != 3 or any(part < 0 for part in parts):
                raise ValueError(f"search must be K,N,H, not {search!r}")
            if self._honest < 1:
                raise ValueError("honest must be >= 1 when search is set")
            if getattr(policy, "weights_path", None) is None:
                raise RuntimeError("search requires a checkpoint policy")
            self._search_spec = tuple(parts)
        # Task 8.6b / 9.1d. Spec 5 reads the projected tail. Search on v5
        # is refused, as in env_eval.
        spec = getattr(policy, "obs_spec", None)
        if spec is not None and spec not in (2, 3, 4, 5, 6, 7, 8, 9):
            raise RuntimeError(
                f"bridge: policy obs_spec {spec} is not 2, 3, 4, 5, 6, 7, 8 or 9")
        if spec == 9 and search is not None:
            raise RuntimeError("search is refused for an observation spec 9 policy; search on v9 is a later task (18.5b)")
        if spec in (5, 6) and search is not None:
            raise RuntimeError(
                "search is refused for an observation spec 5 policy; "
                "search on v5 is a later task")
        self._obs_spec = spec
        # Task 16.10a. The spec-8 tracker is game-scoped (made in initialize, kept across rounds).
        self._read = None
        # Task 18.2a. Spec 9: the delayed-snapshot tracker (round-scoped) and whether the policy reads live control.
        self._snap = self.engine.snap_new() if spec == 9 else None
        self._live_control = bool(getattr(policy, "use_live_control", False))
        self._read_gaps = 0       # frames the tracker never saw (real time), summed over the games played
        self._read_games = 0
        self._holds = bool(getattr(policy, "hold_actions", False))
        if self._cc and (search is not None or guard_wrapper is not None or self._holds):
            raise ValueError("cadence_mode cc is refused with search, the guard wrapper and hold actions")
        # Last 30 + 14 emitted keys. _hist_keys stays capped at 12.
        self._proj_keys = []

    def _recording_capped(self) -> bool:
        """Stop appending once the explicit frame cap is reached. Issued keys stay."""
        if self._interrupted:
            return True
        if self._record_max_frames is None:
            return False
        frames = sum(1 for row in self._records if not row.get("round_end"))
        if frames >= self._record_max_frames:
            self._interrupted = True
            return True
        return False

    def _reset_controller(self):
        """Round-local recurrent state and controller. Leaves _call, _records,
        _latency_ns, and the policy's sampling RNG alone."""
        self.policy.reset()
        self._keys = [0, 0, 0]
        self._cc_keys = [0, 0, 0]  # mirrors fice.h: cc_keys, cc_pos, cc_len are cleared with the round
        self._cc_pos = 0
        self._cc_len = 0
        self._current = 0
        self._macro = 0
        self._ctrl = {"valid": False, "action": 0, "key": 0, "phase": 0}
        self._hist_keys = []
        self._hist_macros = []
        self._macros9 = []
        self._proj_keys = []
        self._hold = None
        self._tick = 0
        self._delayed = None
        if self._snap is not None:
            self.engine.snap_reset(self._snap)   # 18.2a: the snapshot tracker is round-scoped, like the env's

    def name(self): return self._name
    def is_blind(self): return True

    def initialize(self, game_data, player_number):
        self._player = bool(player_number)
        names = list(getattr(game_data, "character_names", ()))
        index = 0 if self._player else 1
        if index < len(names): self._super_cost = self.engine.super_cost(CHARS_DIR, str(names[index]).upper())
        if len(names) >= 2 and (self._obs_spec in (5, 6) or self._guard_mode):
            self.engine.proj_load(CHARS_DIR, str(names[0]).upper(), str(names[1]).upper())
        hps = list(getattr(game_data, "max_hps", ()))
        if index < len(hps) and hps[index] != 400: print("warning: observation HP scale remains fixed at 400")
        # pyftg calls initialize() once per match. A round is the recurrent
        # episode boundary, so round_end() resets the same controller state
        # this does. Training episodes are one round, and the ladder resets
        # at each nonterminal round too. self.reset_count counts initialize
        # calls only (prfeedback.md S11): it is the observed match count,
        # not the per-round policy.reset() count.
        self.reset_count += 1
        if self._obs_spec == 8:
            self._read = self.engine.read_new()
        if self._per_game_seed:
            seat = 0 if self._player else 1
            index = self._game_index_base + self.reset_count - 1
            seeded = per_game_seed(self._cell_seed, index, seat)
            reseed = getattr(self.policy, "reseed", None)
            if reseed is not None:
                reseed(seeded)
            self._search_seed = seeded
        if self._record_max_games is not None and self.reset_count > self._record_max_games:
            self._interrupted = True
        print(f"PufferAgent.initialize: reset #{self.reset_count} this process")
        self._reset_controller()
        self._open_search(names)

    def get_information(self, frame_data, is_control):
        # AIInterface.java:50-56 passes the live isControl with the delayed frame. The delayed frame_data is
        # all a decision may read of the game; this flag is the one live value, kept for a policy that sees it
        # (sidecar use_live_control) and for the parity log. get_non_delay_frame_data stays ignored below.
        self._is_control = bool(is_control)
        self._delayed = frame_data

    def get_non_delay_frame_data(self, frame_data):
        del frame_data

    def get_screen_data(self, screen_data): del screen_data
    def get_audio_data(self, audio_data): del audio_data

    def processing(self):
        started = time.perf_counter_ns()
        frame = self._delayed
        empty = frame is None or bool(getattr(frame, "empty_flag", True))
        decision = (self._cc_pos >= self._cc_len) if self._cc else (self._tick % self.action_repeat == 0)
        if self._guard_logging and not empty:
            seat_now = 0 if self._player else 1
            self._frame_actions[int(frame.current_frame_number)] = _integer(
                frame.character_data[seat_now].action)
            self._frame_control[int(frame.current_frame_number)] = bool(
                frame.character_data[seat_now].control)
        # Training observed every frame and kept one draw per decision.
        # decision cadence is the old bridge: act on the decision tick and
        # leave the recurrent state alone on the other three.
        seat = 0 if self._player else 1
        obs = None
        index = None
        own_key = self._current
        policy_rng = None
        wire_b64 = None
        mask_bits = None
        if decision or self.policy_cadence == "frame" or self._search is not None or self._obs_spec in (8, 9):
            wire = self.engine.pack(frame, self.round_frames)
            if self._obs_spec == 8 and self._read is not None:
                self.engine.read_update(self._read, wire, seat)
            # The context is the previous emission. This frame's key is
            # recorded below, after the policy has already read obs.
            ctrl = self.engine.ctrl(
                self._ctrl["action"], self._ctrl["key"], self._ctrl["phase"],
                self.action_repeat, self._ctrl["valid"])
            # The history is the previous emissions. This frame's key is
            # pushed below, after the policy has already read obs.
            pending = self.engine.pending(self._hist_keys, self._hist_macros)
            live = 1.0 if (self._live_control and self._is_control) else 0.0
            obs = self.engine.obs(wire, seat, ctrl, pending, self._super_cost,
                                   spec=self._obs_spec, own_keys=self._proj_keys, delay=self._delay, read=self._read,
                                   macros=self._macros9, snap=self._snap, live_control=live,
                                   queue_rem=max(0, self._cc_len - self._cc_pos) if self._cc else 0)
            # Task 16.1b. The 46-wide mask. Holds are legal only for a policy that has
            # them (the C net also masks them if it does not).
            mask = self.engine.mask_macros(wire, seat, self._super_cost, self._holds or bool(self._search_guard))
            if self._record_diag:
                # Wire on every diag frame, including a capture with search off,
                # so a later replay can rebuild the observation. The observation
                # vector itself stays null.
                wire_b64 = base64.b64encode(wire).decode("ascii")
                if decision:
                    mask_bits = "".join("1" if int(bit) else "0" for bit in mask)
            if self._search is not None:
                # Observe every frame. Decide only on a decision frame, then
                # turn that action into keys the same way as the plain path.
                # The rng read is the value decide will consume. decide advances it.
                if self._record_diag:
                    policy_rng = self.engine.search_policy_rng(self._search)
                self.engine.search_observe(self._search, wire, self._current, ctrl)
                # Frame t-L. L = 0 is today's decide, which stays synchronous.
                if (self._search_lead > 0 and not decision
                        and self._tick % self.action_repeat
                        == (self.action_repeat - self._search_lead) % self.action_repeat):
                    if self._dl_ms:
                        self.engine.search_set_frame_start(self._search, started)
                    t_b0 = time.perf_counter_ns() if self._timing_log is not None else 0
                    self.engine.search_begin(self._search)
                    if self._timing_log is not None:
                        self._tm_begin = {"pre_ns": t_b0 - started, "call_ns": time.perf_counter_ns() - t_b0}
                if decision:
                    if self._dl_ms:
                        self.engine.search_set_frame_start(self._search, started)
                    t_d0 = time.perf_counter_ns() if self._timing_log is not None else 0
                    index = self.engine.search_decide(self._search, mask)
                    if self._timing_log is not None and not empty:
                        self._note_timing(frame, seat, started, t_d0)
                    if self._decision_log is not None and not empty:
                        t_note = time.perf_counter_ns()
                        self._note_decision(wire, seat, mask, index)
                        self._decision_rows[-1]["ns"] = time.perf_counter_ns() - t_note
            elif decision:
                if self._record_diag:
                    policy_rng = _policy_rng_value(self.policy)
                index = self.policy.act(obs, mask)
            else:
                if self._record_diag:
                    policy_rng = _policy_rng_value(self.policy)
                self.policy.observe(obs, mask)
            if decision and self._cc:
                self._macro = index
                front = self.engine.empty_front(seat) if empty else bool(frame.character_data[seat].front)
                queued = self.engine.cc_keys(index, front)
                self._cc_keys = queued + [0] * (3 - len(queued))
                self._cc_len = len(queued)
                self._cc_pos = 0
                self._hold = None
            elif decision:
                self._macro = index
                front = self.engine.empty_front(seat) if empty else bool(frame.character_data[seat].front)
                keys = self.engine.keys4(index, front)
                self._keys = keys[:3]
                # A hold action sends its key on the fourth slot too; every other action's
                # fourth slot is neutral. The 16.0b wrapper may replace either below.
                self._hold = keys[3] if index >= 42 else None
                if self._guard_logging and not empty:
                    info, held = 0, 0
                    if self._guard_mode:
                        info, held = self.engine.guard_decide(
                            wire, seat, self._proj_keys, self._guard_mode, self._guard_margin,
                            int(index), self._delay)
                    if info & 8:
                        self._hold = held
                        self._keys = [held, held, held]
                    if self._guard_mode and self._search is not None:
                        self.engine.search_note_hold(self._search, self._hold is not None, held)
                    guard_row = {"call": self._call, "tick": self._tick,
                                 "round_index": self._round_index, "intended": int(index),
                                 "info": int(info), "override": bool(info & 8),
                                 "hold": self._hold}
                    self._guard_rows.append(guard_row)
        if self._cc:
            slot = self._cc_pos
            self._current = self._cc_keys[slot]
            self._cc_pos += 1
        else:
            slot = self._tick % self.action_repeat
            self._current = self._keys[slot] if slot < 3 else (self._hold or 0)
        seen = dict(self._ctrl)
        seen["action_repeat"] = self.action_repeat
        self._ctrl = {"valid": True, "action": self._macro, "key": self._current, "phase": slot}
        self._hist_keys.append(self._current)
        if len(self._hist_keys) > 12:
            del self._hist_keys[0]
        self._proj_keys.append(self._current)
        if len(self._proj_keys) > 30 + 14:
            del self._proj_keys[0]
        if decision:
            self._hist_macros.append(self._macro)
            if len(self._hist_macros) > 3:
                del self._hist_macros[0]
            self._macros9.append(self._macro)
            if len(self._macros9) > 5:
                del self._macros9[0]
        if self._record_path and not self._recording_capped():
            row = {"call": self._call, "tick": self._tick, "key": self._current,
                   "action": index if decision else None, "ctrl": seen,
                   "round_index": self._round_index,
                   "observation": None if self._record_diag else (list(obs) if decision else None),
                   "delayed": compact_delayed(frame) if self._record_diag
                   else (None if frame is None else frame.to_dict())}
            if self._record_diag:
                row["decision"] = decision
                row["is_control"] = self._is_control
                row["own_key"] = own_key
                row["wire"] = wire_b64
                row["policy_rng"] = policy_rng
                row["mask"] = mask_bits
                row["delayed_frame"] = None if frame is None else int(getattr(frame, "current_frame_number", -1))
                row["empty"] = empty
            self._records.append(row)
        self._call += 1; self._tick += 1
        done = time.perf_counter_ns()
        self._latency_ns.append(done - started)
        if self._tm_pending is not None:
            row, t_d1 = self._tm_pending
            row["total_ns"] = done - started
            row["post_ns"] = done - t_d1
            row["late"] = int(row["total_ns"] > LATE_NS)
            self._timing_rows.append(row)
            self._tm_pending = None

    def input(self):
        return Key(**{name: bool(self._current & bit) for name, bit in _BITS})

    GUARD_RESOLVE_FRAMES = 6

    def _note_decision(self, wire, seat, mask, index) -> None:
        """Task 16.7. The guard macros' legality (a hold mask, whatever the arm uses) and, for a guard
        search, whether the candidate was offered and chosen on this decision."""
        legal = mask if (self._holds or self._search_guard) else self.engine.mask_macros(
            wire, seat, self._super_cost, True)
        offered = chosen = 0
        if self._search_guard or self._search_crn:
            got = self.engine.search_guard_stats(self._search)
            for key, value in got.items():
                self._guard_stats[key] += value
            offered, chosen = int(got["candidates"]), int(got["chosen"])
        self._decision_rows.append({
            "game": self._game_index_base + self.reset_count - 1, "round": self._round_index,
            "tick": self._tick, "fn": int(self._delayed.current_frame_number), "action": int(index), "legal_back": int(bool(legal[42])),
            "legal_down_back": int(bool(legal[43])), "offered": offered, "chosen": chosen})

    def _note_timing(self, frame, seat, started, t_d0) -> None:
        """Task 16.8. One timing row per searched decision: where the frame's time went, the C buckets of the
        search that produced the action, and the state the agent saw (the delayed frame). The row is closed
        at the end of this processing call with the total."""
        t_d1 = time.perf_counter_ns()
        fighters = frame.character_data
        me, opp = fighters[seat], fighters[1 - seat]
        projectiles = sum(1 for f in fighters for p in (getattr(f, "projectile_attack", ()) or ())
                          if p is not None and not p.empty_flag)
        row = {
            "game": self._game_index_base + self.reset_count - 1, "round": self._round_index,
            "tick": self._tick, "fn": int(frame.current_frame_number),
            "pre_ns": t_d0 - started, "decide_ns": t_d1 - t_d0, "begin": self._tm_begin,
            "buckets": self.engine.search_timing(self._search),
            "state": {"me": _integer(me.state), "opp": _integer(opp.state),
                      "distance": abs(int(me.x) - int(opp.x)) if hasattr(me, "x") else None,
                      "projectiles": projectiles, "energy": [int(me.energy), int(opp.energy)],
                      "frames_left": int(self.round_frames) - int(frame.current_frame_number)},
        }
        self._tm_begin = None
        if self._dl_ms:
            got = self.engine.search_deadline_stats(self._search)
            for key, value in got.items():
                self._deadline_stats[key] += value
            row["deadline"] = got
        self._tm_pending = (row, t_d1)

    def _flush_timing_rows(self) -> None:
        if self._timing_log is None or not self._timing_rows:
            return
        import gzip
        with gzip.open(self._timing_log, "at", encoding="utf-8") as handle:
            for row in self._timing_rows:
                handle.write(json.dumps(row) + "\n")
        self._timing_rows = []

    def _flush_decision_rows(self) -> None:
        if self._decision_log is None or not self._decision_rows:
            return
        with self._decision_log.open("a", encoding="utf-8") as handle:
            for row in self._decision_rows:
                handle.write(json.dumps(row) + "\n")
        self._decision_rows = []

    def _flush_guard_rows(self) -> None:
        """Task 16.0b. One mismatch-log line per wrapped decision this round:
        what the policy or search wanted, whether the wrapper overrode it, the
        key held, and our fighter's engine action on the next frames, read from
        the delayed frames the agent received (the true frame, 14 later)."""
        if not self._guard_logging or self._guard_log is None:
            return
        with self._guard_log.open("a", encoding="utf-8") as handle:
            for row in self._guard_rows:
                tick = row["tick"]
                resolved = [self._frame_actions.get(tick + 1 + j)
                            for j in range(self.GUARD_RESOLVE_FRAMES)]
                handle.write(json.dumps({
                    "game": self.reset_count, "round": row["round_index"], "tick": tick,
                    "intended": row["intended"], "info": row["info"],
                    "override": row["override"], "hold": row["hold"], "resolved": resolved,
                    # our fighter's control on that frame, from the delayed frame
                    # that shows it (None when the round ended before it was seen)
                    "control": (None if tick not in self._frame_control
                                else int(self._frame_control[tick])),
                }) + "\n")
        self._guard_rows = []
        self._frame_actions = {}
        self._frame_control = {}

    def round_end(self, round_result):
        del round_result
        self._flush_guard_rows()
        self._flush_decision_rows()
        self._flush_timing_rows()
        self._last_round_posterior = None
        if self._search is not None and self._search_opponent_posterior:
            got = self.engine.search_get_opponent_posterior(self._search)
            n = len(self._search_opponent_models or ())
            self._last_round_posterior = {
                "search_opponent_posterior_events": got["search_opponent_posterior_events"],
                "search_opponent_posterior_skip": got["search_opponent_posterior_skip"],
                "search_opponent_posterior_w": got["search_opponent_posterior_w"][:n],
            }
        if self._record_diag and self._record_path is not None and not self._interrupted:
            row = {
                "round_end": True, "call": self._call, "round_index": self._round_index,
            }
            if self._last_round_posterior:
                row.update(self._last_round_posterior)
            self._records.append(row)
        self._round_index += 1
        if self._search is not None:
            self.engine.search_round_reset(self._search)
        if self._read_scope == "round" and self._obs_spec == 8:
            self._read = self.engine.read_new()
        self._reset_controller()

    def game_end(self):
        if self._read is not None:
            self._read_gaps += self.engine.read_gaps(self._read)
            self._read_games += 1
            self._read = None
        self._flush_decision_rows()
        self._flush_timing_rows()
        self._take_search_stats()
        self._flush()

    def _take_search_stats(self) -> None:
        if self._search is None:
            return
        work = self.engine.search_work(self._search)
        lead = self.engine.search_lead_stats(self._search)
        for key, value in work.items():
            self._search_work[key] += value
        if self._search_guard or self._search_crn:
            for key, value in self.engine.search_guard_stats(self._search).items():
                self._guard_stats[key] += value
        if self._dl_ms:
            for key, value in self.engine.search_deadline_stats(self._search).items():
                self._deadline_stats[key] += value
        if self._dfb_table is not None:
            for key, value in self.engine.search_dfb_stats(self._search).items():
                self._dfb_stats[key] += value
        for key in ("collects", "waits", "fallbacks", "wait_ms_sum"):
            self._lead_stats[key] += lead[key]
        self._lead_stats["wait_ms_max"] = max(self._lead_stats["wait_ms_max"], lead["wait_ms_max"])
    def close(self):
        self._release_search()
        self._flush()

    def _open_search(self, names: list) -> None:
        if self._search_spec is None:
            return
        self._release_search()
        c1 = str(names[0]).upper() if len(names) > 0 else "ZEN"
        c2 = str(names[1]).upper() if len(names) > 1 else "ZEN"
        seat = 0 if self._player else 1
        k, n, h = self._search_spec
        # The search object is rebuilt per match. One seed for every match
        # replays the same match in lockstep against a deterministic
        # opponent (as M1 for the policy rng), so match n draws from
        # search_seed + n - 1. The first match keeps search_seed.
        self._c1, self._c2 = c1, c2
        if self._per_game_seed:
            self._match_seed = self._search_seed
        else:
            self._match_seed = self._search_seed + max(self.reset_count, 1) - 1
        self._search = self.engine.search_create(
            self.policy.weights_path, str(CHARS_DIR), c1, c2, seat,
            k, n, h, self._honest, self._search_threads, self._match_seed)
        if self._search_threat > 0:
            self.engine.search_set_threat(self._search, self._search_threat)
        if self._search_opponent_models is not None:
            self.engine.search_set_opponent_models(self._search, self._search_opponent_models)
        elif self._search_opponent_weights is not None:
            self.engine.search_set_opponent_model(self._search, self._search_opponent_weights)
        if self._search_opponent_posterior:
            self.engine.search_set_opponent_posterior(self._search, self._search_opponent_posterior)
        if self._robust_override:
            self.engine.search_set_robust(
                self._search, 1, 1 if self._robust_budget == "full" else 0, 0.0)
        self.engine.search_set_match(self._search, self.rounds, self.round_frames)
        if self._read_scope == "round":
            self.engine.search_set_read_scope(self._search, True)
        self.engine.search_set_lead(self._search, self._search_lead)
        if self._search_extend is not None:
            self.engine.search_set_extend(self._search, self._search_extend[0], self._search_extend[1])
        if self._search_guard or self._search_crn:
            self.engine.search_set_guard(self._search, self._search_guard, self._search_crn)
        if self._dfb_table is not None:
            self.engine.search_set_dfb(self._search, self._dfb_table)
        if self._dl_ms:
            self.engine.search_set_deadline(self._search, self._dl_ms)
        if self._timing_log is not None:
            self.engine.search_set_timing(self._search, 1)

    def robust_report(self) -> dict | None:
        """Game totals for the JSONL. Absent unless robust_override is on."""
        if not self._robust_override or self._search is None:
            return None
        stats = self.engine.search_robust_stats(self._search)
        return {
            "decisions": stats["decisions"],
            "overrides": stats["overrides"],
            "abstain_no_gain": stats["abstain_no_gain"],
            "abstain_incomplete": stats["abstain_incomplete"],
            "a0_outside_top3": stats["a0_outside_top3"],
            "rollouts": stats["rollouts"],
        }

    def _take_threat(self) -> None:
        """Fold the live search's counters in, then the next match starts at zero."""
        if self._search is None or self._search_threat <= 0:
            return
        self._threat_fired += self.engine.search_threat_fired(self._search)
        self._threat_none += self.engine.search_threat_none(self._search)
        self._threat_actions = _merge_threat_actions(
            self._threat_actions, self.engine.search_threat_actions(self._search))

    def threat_totals(self) -> dict:
        fired, none, actions = self._threat_fired, self._threat_none, self._threat_actions
        if self._search is not None and self._search_threat > 0:
            fired += self.engine.search_threat_fired(self._search)
            none += self.engine.search_threat_none(self._search)
            actions = _merge_threat_actions(actions, self.engine.search_threat_actions(self._search))
        return {"threat_fired": fired, "threat_none": none, "threat_actions": actions}

    def _release_search(self) -> None:
        if self._search is None:
            return
        self._take_threat()
        self.engine.search_free(self._search)
        self._search = None

    def _flush(self):
        if self._record_path is None: return
        self._record_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"policy_cadence": self.policy_cadence, "action_repeat": self.action_repeat,
                   "calls": self._records}
        if self._guard_logging:
            payload["guard"] = {"wrapper": self._guard_name, "margin": self._guard_margin,
                                "decisions": self._guard_rows}
        if self._record_diag:
            payload["diag"] = {
                "search_seed": self._match_seed,
                "seat": 0 if self._player else 1,
                "search": list(self._search_spec) if self._search_spec else None,
                "honest": self._honest,
                "threads": self._search_threads,
                "weights": getattr(self.policy, "weights_path", None),
                "c1": self._c1,
                "c2": self._c2,
                "round_frames": self.round_frames,
                "search_lead": self._search_lead,
                **({"search_extend": list(self._search_extend)} if self._search_extend else {}),
                **({"search_guard": self._search_guard, "search_crn": self._search_crn}
                   if self._search_guard or self._search_crn else {}),
                **({"search_deadline_ms": self._dl_ms} if self._dl_ms else {}),
                **({"search_dfb_table": self._dfb_path} if self._dfb_table is not None else {}),
                "search_opponent_weights": self._search_opponent_weights,
                "search_opponent_models": self._search_opponent_models,
                **({"search_opponent_posterior": self._search_opponent_posterior,
                    "search_opponent_posterior_eps": 0.05}
                   if self._search_opponent_posterior else {}),
                **({"search_threat": self._search_threat} if self._search_threat > 0 else {}),
                "super_cost": self._super_cost,
                "delay": self._delay,
                "opponent": self._opponent,
                "privileged": False,
                "interrupted": self._interrupted,
            }
        else:
            payload["latency_ns"] = self._latency_ns
        self._record_path.write_text(json.dumps(payload), encoding="utf-8")
