"""The sole ctypes boundary between pyftg objects and libfice."""
from __future__ import annotations

import ctypes
from pathlib import Path
import struct
from typing import Any


ABI_VERSION = 2
OBS_SIZE = 784
NUM_ISSUABLE = 42
# Task 16.1b. The action head: the 42 motion-backed actions and four holds.
NUM_HOLDS = 4
NUM_MACROS = NUM_ISSUABLE + NUM_HOLDS
HEADER = struct.Struct("<Bii")
ATTACK = struct.Struct("<10i")
FIGHTER = struct.Struct("<12i4B10i")
PROJECTILE = struct.Struct("<B10i")
FIGHTER_SIZE = FIGHTER.size + 3 * PROJECTILE.size
WIRE_SIZE = HEADER.size + 2 * FIGHTER_SIZE


class FiceCtrl(ctypes.Structure):
    """Matches FiceCtrl in engine/fice.h, including the padding the C ABI inserts."""

    _fields_ = [
        ("action", ctypes.c_int),
        ("key", ctypes.c_uint8),
        ("_pad_key", ctypes.c_char * 3),
        ("phase", ctypes.c_int),
        ("action_repeat", ctypes.c_int),
        ("valid", ctypes.c_bool),
        ("_pad_valid", ctypes.c_char * 3),
    ]


assert ctypes.sizeof(FiceCtrl) == 20


class FicePending(ctypes.Structure):
    """Matches FicePending in engine/fice.h. No padding: 12 key bytes then ints."""

    _fields_ = [
        ("keys", ctypes.c_uint8 * 12),
        ("n_keys", ctypes.c_int32),
        ("macros", ctypes.c_int32 * 3),
        ("n_macros", ctypes.c_int32),
    ]


assert ctypes.sizeof(FicePending) == 32


class FiceTeacherDiagCore(ctypes.Structure):
    """Matches FiceTeacherDiagCore in engine/fice_teacher_diag.h."""

    _fields_ = [
        ("version", ctypes.c_int),
        ("size", ctypes.c_int),
        ("k", ctypes.c_int),
        ("n", ctypes.c_int),
        ("starts", ctypes.c_int),
        ("horizon", ctypes.c_int),
        ("seed", ctypes.c_uint),
        ("initial_memory", ctypes.c_int),
        ("informative", ctypes.c_int),
        ("chosen_action", ctypes.c_int),
        ("chosen_index", ctypes.c_int),
        ("particles", ctypes.c_int),
        ("lead", ctypes.c_int),
        ("has_bonus", ctypes.c_int),
        ("qbar", ctypes.c_float),
        ("q_scale", ctypes.c_float),
    ]


assert ctypes.sizeof(FiceTeacherDiagCore) == 64


SEARCH_DIAG_MAX_K = 8
SEARCH_DIAG_MAX_N = 32


class FiceSearchDiag(ctypes.Structure):
    """Matches FiceSearchDiag in engine/fice_search_impl.h. Task 10.2b."""

    _fields_ = [
        ("core", FiceTeacherDiagCore),
        ("candidate", ctypes.c_int * SEARCH_DIAG_MAX_K),
        ("prior", ctypes.c_float * SEARCH_DIAG_MAX_K),
        ("q", ctypes.c_float * SEARCH_DIAG_MAX_K),
        ("returns", (ctypes.c_float * SEARCH_DIAG_MAX_N) * SEARCH_DIAG_MAX_K),
        ("start", (ctypes.c_int * SEARCH_DIAG_MAX_N) * SEARCH_DIAG_MAX_K),
        ("bonus", ctypes.c_float * NUM_MACROS),
        ("member", ctypes.c_int * SEARCH_DIAG_MAX_N),
        ("posterior", ctypes.c_float * 4),
        ("plain_action", ctypes.c_int),  # 15.3a.2b: the actor's sampled plain action, -1 if none
    ]


class FiceDistilDiag(ctypes.Structure):
    """Matches FiceDistilDiag in engine/fice_distil_impl.h. Task 10.2a."""

    _fields_ = [
        ("core", FiceTeacherDiagCore),
        ("candidate", ctypes.c_int * 3),
        ("prior", ctypes.c_float * 3),
        ("q", ctypes.c_float * 3),
        ("returns", (ctypes.c_float * 4) * 3),
        ("bonus", ctypes.c_float * NUM_MACROS),
    ]


# The C records are all 4-byte members. A mismatch here means the structures
# above drifted from the engine headers.
assert ctypes.sizeof(FiceSearchDiag) == 2540  # +16: the bonus row is 46 wide (16.1b); +4: plain_action (15.3a.2b)


FACTOR_MAX_K = 42
FACTOR_MAX_N = 4


class FiceSearchFactorDiag(ctypes.Structure):
    """Matches FiceSearchFactorDiag in engine/fice_search_impl.h. Task 14.1b."""

    _fields_ = [
        ("version", ctypes.c_int),
        ("k", ctypes.c_int),
        ("n", ctypes.c_int),
        ("horizon", ctypes.c_int),
        ("chosen_action", ctypes.c_int),
        ("chosen_index", ctypes.c_int),
        ("ms", ctypes.c_double),
        ("candidate", ctypes.c_int * FACTOR_MAX_K),
        ("prior", ctypes.c_float * FACTOR_MAX_K),
        ("q", ctypes.c_float * FACTOR_MAX_K),
        ("returns", (ctypes.c_float * FACTOR_MAX_N) * FACTOR_MAX_K),
    ]


assert ctypes.sizeof(FiceSearchFactorDiag) == 1208
assert ctypes.sizeof(FiceDistilDiag) == 332  # +16: the bonus row is 46 wide (16.1b)


PROBE_STATE_TRUE = 1
PROBE_STATE_HONEST = 2
PROBE_OPP_LIVE = 0
PROBE_OPP_FROZEN = 1
PROBE_OPP_SCRIPTED = 2
PROBE_K_MAX = 16
PROBE_N_MAX = 32


class FiceProbeDiag(ctypes.Structure):
    """Matches FiceProbeDiag in engine/fice_distil_impl.h. Task 10.2c."""

    _fields_ = [
        ("core", FiceTeacherDiagCore),
        ("state_mode", ctypes.c_int),
        ("opponent_mode", ctypes.c_int),
        ("crn", ctypes.c_int),
        ("candidate", ctypes.c_int * PROBE_K_MAX),
        ("prior", ctypes.c_float * PROBE_K_MAX),
        ("q", ctypes.c_float * PROBE_K_MAX),
        ("returns", (ctypes.c_float * PROBE_N_MAX) * PROBE_K_MAX),
        ("start", (ctypes.c_int * PROBE_N_MAX) * PROBE_K_MAX),
        ("bonus", ctypes.c_float * NUM_MACROS),
    ]


assert ctypes.sizeof(FiceProbeDiag) == 4548  # +16: the bonus row is 46 wide (16.1b)

PROBE_BRANCH_VERSION = 1
BRANCH_NO_LOSS = -1
BRANCH_LOSER_OWN, BRANCH_LOSER_OPP = 1, 2
BRANCH_END_HORIZON, BRANCH_END_ROUND, BRANCH_END_GAME = 0, 1, 2


class FiceProbeBranchDiag(ctypes.Structure):
    """Matches FiceProbeBranchDiag in engine/fice_distil_impl.h. Task 15.3a.3. `base` is the FiceProbeDiag
    fice_probe_run_list returns; the arrays are the damage timing to the first round boundary or the horizon."""

    _fields_ = [
        ("version", ctypes.c_int),
        ("size", ctypes.c_int),
        ("base", FiceProbeDiag),
        ("first_loss_frame", (ctypes.c_int * PROBE_N_MAX) * PROBE_K_MAX),
        ("loser", (ctypes.c_int * PROBE_N_MAX) * PROBE_K_MAX),
        ("end_kind", (ctypes.c_int * PROBE_N_MAX) * PROBE_K_MAX),
        ("frames", (ctypes.c_int * PROBE_N_MAX) * PROBE_K_MAX),
        ("own_loss", (ctypes.c_int * PROBE_N_MAX) * PROBE_K_MAX),
        ("opp_loss", (ctypes.c_int * PROBE_N_MAX) * PROBE_K_MAX),
        ("net", (ctypes.c_float * PROBE_N_MAX) * PROBE_K_MAX),
    ]


assert ctypes.sizeof(FiceProbeBranchDiag) == 8 + 4548 + 7 * PROBE_K_MAX * PROBE_N_MAX * 4


def _integer(value: Any) -> int:
    """Return a pyftg enum id or an integer field without importing pyftg."""
    to_int = getattr(value, "to_int", None)
    return int(to_int()) if to_int is not None else int(value)


def _attack_values(attack: Any) -> tuple[int, ...]:
    area = getattr(attack, "current_hit_area")
    return (
        int(area.left), int(area.right), int(area.top), int(area.bottom),
        int(attack.speed_x), int(attack.speed_y), int(attack.active),
        int(attack.current_frame), int(attack.hit_damage), int(attack.attack_type),
    )


def _empty_attack() -> tuple[int, ...]:
    return (0,) * 10


class Engine:
    """Typed calls into the versioned, padding-free libfice wire API."""

    def __init__(self, so_path: str | None = None):
        default = Path(__file__).resolve().parents[1] / "engine/build/libfice.so"
        self._lib = ctypes.CDLL(str(default if so_path is None else so_path))
        self._lib.fice_abi_version.argtypes = []
        self._lib.fice_abi_version.restype = ctypes.c_int
        # prfeedback.md S10: checked immediately, before any other argtypes
        # assignment below -- a stale .so missing a newer symbol (e.g. the
        # fice_policy_* family) must fail with this message, not an
        # AttributeError from the argtypes line that happens to hit it first.
        if self._lib.fice_abi_version() != ABI_VERSION:
            raise RuntimeError("libfice ABI version does not match bridge/fice.py")
        self._lib.fice_obs_size.argtypes = []
        self._lib.fice_obs_size.restype = ctypes.c_int
        self._lib.fice_wire_size.argtypes = []
        self._lib.fice_wire_size.restype = ctypes.c_int
        self._lib.fice_obs_from_wire.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                                  ctypes.POINTER(ctypes.c_float)]
        self._lib.fice_obs_from_wire.restype = ctypes.c_int
        self._lib.fice_obs_from_wire_ctrl.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(FiceCtrl),
            ctypes.POINTER(ctypes.c_float)]
        self._lib.fice_obs_from_wire_ctrl.restype = ctypes.c_int
        self._lib.fice_obs_from_wire_pending.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(FiceCtrl),
            ctypes.POINTER(FicePending), ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
        self._lib.fice_obs_from_wire_pending.restype = ctypes.c_int
        self._lib.fice_mask_from_wire_cost.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                                        ctypes.c_int, ctypes.POINTER(ctypes.c_ubyte)]
        self._lib.fice_mask_from_wire_cost.restype = ctypes.c_int
        self._lib.fice_mask_macros_from_wire_cost.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_ubyte)]
        self._lib.fice_mask_macros_from_wire_cost.restype = ctypes.c_int
        self._lib.fice_action_keys4.argtypes = [ctypes.c_int, ctypes.c_bool,
                                                ctypes.POINTER(ctypes.c_ubyte)]
        self._lib.fice_action_keys4.restype = ctypes.c_int
        self._lib.fice_obs_fill_v6_wire.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int,
            ctypes.POINTER(FicePending), ctypes.POINTER(ctypes.c_float)]
        self._lib.fice_obs_fill_v6_wire.restype = ctypes.c_int
        self._lib.fice_obs_fill_v7_wire.argtypes = list(self._lib.fice_obs_fill_v6_wire.argtypes)
        self._lib.fice_obs_fill_v7_wire.restype = ctypes.c_int
        # Task 16.10a. The opponent-reading tracker (spec 8): an opaque buffer of fice_read_size() bytes.
        self._lib.fice_read_size.argtypes = []
        self._lib.fice_read_size.restype = ctypes.c_int
        self._lib.fice_read_reset.argtypes = [ctypes.c_void_p]
        self._lib.fice_read_reset.restype = None
        self._lib.fice_read_update_wire.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self._lib.fice_read_update_wire.restype = ctypes.c_int
        self._lib.fice_read_fill.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._lib.fice_read_fill.restype = None
        self._lib.fice_read_update_raw.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                                   ctypes.c_int, ctypes.c_int]
        self._lib.fice_read_update_raw.restype = None
        self._lib.fice_read_gaps.argtypes = [ctypes.c_void_p]
        self._lib.fice_read_gaps.restype = ctypes.c_int
        # Task 18.1c. The native CommandCenter key expander and the sidecar's cadence fields.
        # Task 18.2a. The delayed-snapshot tracker and the v9 block from a wire record.
        self._lib.fice_snap_size.argtypes = []
        self._lib.fice_snap_size.restype = ctypes.c_int
        self._lib.fice_snap_reset_buf.argtypes = [ctypes.c_void_p]
        self._lib.fice_snap_reset_buf.restype = None
        self._lib.fice_obs_fill_v9_wire.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
        self._lib.fice_obs_fill_v9_wire.restype = ctypes.c_int
        self._lib.fice_cc_keys.argtypes = [ctypes.c_int, ctypes.c_bool, ctypes.POINTER(ctypes.c_ubyte)]
        self._lib.fice_cc_keys.restype = ctypes.c_int
        self._lib.fice_policy_cadence_cc.argtypes = [ctypes.c_void_p]
        self._lib.fice_policy_cadence_cc.restype = ctypes.c_int
        self._lib.fice_policy_use_live_control.argtypes = [ctypes.c_void_p]
        self._lib.fice_policy_use_live_control.restype = ctypes.c_int
        self._lib.fice_policy_hold_actions.argtypes = [ctypes.c_void_p]
        self._lib.fice_policy_hold_actions.restype = ctypes.c_int
        self._lib.fice_policy_last_value.argtypes = [ctypes.c_void_p]
        self._lib.fice_policy_last_value.restype = ctypes.c_float
        self._lib.fice_super_cost.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        self._lib.fice_super_cost.restype = ctypes.c_int
        self._lib.fice_action_keys.argtypes = [ctypes.c_int, ctypes.c_bool,
                                               ctypes.POINTER(ctypes.c_ubyte)]
        self._lib.fice_action_keys.restype = ctypes.c_int
        self._lib.fice_empty_front.argtypes = [ctypes.c_int]
        self._lib.fice_empty_front.restype = ctypes.c_bool
        # F6 Task 1: CheckpointPolicy. FicePolicy* crosses ctypes as an
        # opaque c_void_p -- nothing here dereferences its contents.
        self._lib.fice_obs_spec_version.argtypes = []
        self._lib.fice_obs_spec_version.restype = ctypes.c_int
        self._lib.fice_policy_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        self._lib.fice_policy_load.restype = ctypes.c_void_p
        self._lib.fice_policy_obs_spec.argtypes = [ctypes.c_void_p]
        self._lib.fice_policy_obs_spec.restype = ctypes.c_int
        self._lib.fice_policy_reset.argtypes = [ctypes.c_void_p]
        self._lib.fice_policy_reset.restype = None
        self._lib.fice_policy_act.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
                                              ctypes.POINTER(ctypes.c_ubyte), ctypes.POINTER(ctypes.c_uint)]
        self._lib.fice_policy_act.restype = ctypes.c_int
        self._lib.fice_policy_observe.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
                                                  ctypes.POINTER(ctypes.c_ubyte), ctypes.POINTER(ctypes.c_uint)]
        self._lib.fice_policy_observe.restype = None
        self._lib.fice_policy_free.argtypes = [ctypes.c_void_p]
        self._lib.fice_policy_free.restype = None
        self._lib.fice_policy_force_argmax.argtypes = [ctypes.c_void_p]
        self._lib.fice_policy_force_argmax.restype = None
        self._lib.fice_policy_last_logits.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        self._lib.fice_policy_last_logits.restype = None
        # Task 10.1c. store_probs writes the masked softmax of the last
        # forward and does not sample. state_save is the recurrent bytes
        # plus those probabilities; the probe hashes them and does not keep
        # them in the capture.
        self._lib.fice_policy_store_probs.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ubyte)]
        self._lib.fice_policy_store_probs.restype = None
        self._lib.fice_policy_last_probs.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        self._lib.fice_policy_last_probs.restype = None
        self._lib.fice_policy_state_size.argtypes = [ctypes.c_void_p]
        self._lib.fice_policy_state_size.restype = ctypes.c_size_t
        self._lib.fice_policy_state_save.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._lib.fice_policy_state_save.restype = None
        self.obs_size = self._lib.fice_obs_size()
        self.num_issuable = NUM_ISSUABLE
        if self.obs_size != OBS_SIZE:
            raise RuntimeError(f"libfice observation size {self.obs_size}, bridge expects {OBS_SIZE}")
        if self._lib.fice_wire_size() != WIRE_SIZE:
            raise RuntimeError(f"libfice wire size {self._lib.fice_wire_size()}, bridge expects {WIRE_SIZE}")
        self._lib.fice_proj_new.argtypes = []
        self._lib.fice_proj_new.restype = ctypes.c_void_p
        self._lib.fice_proj_free.argtypes = [ctypes.c_void_p]
        self._lib.fice_proj_free.restype = None
        self._lib.fice_proj_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
        self._lib.fice_proj_load.restype = ctypes.c_int
        self._lib.fice_proj_obs.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float)]
        self._lib.fice_proj_obs.restype = ctypes.c_int
        self._proj = self._lib.fice_proj_new()
        if not self._proj:
            raise RuntimeError("fice_proj_new failed")

    def pack(self, frame_data: Any, round_frames: int) -> bytes:
        """Pack delayed pyftg FrameData into the documented little-endian record."""
        if frame_data is None or bool(getattr(frame_data, "empty_flag", True)):
            frame = -1 if frame_data is None else int(getattr(frame_data, "current_frame_number", -1))
            return HEADER.pack(1, frame, int(round_frames)) + bytes(2 * FIGHTER_SIZE)
        fighters = getattr(frame_data, "character_data", ())
        if len(fighters) != 2 or fighters[0] is None or fighters[1] is None:
            raise ValueError("non-empty FrameData requires two CharacterData objects")
        out = bytearray(HEADER.pack(0, int(frame_data.current_frame_number), int(round_frames)))
        for fighter in fighters:
            attack = fighter.attack_data
            out.extend(FIGHTER.pack(
                int(fighter.hp), int(fighter.energy), int(fighter.left), int(fighter.right),
                int(fighter.top), int(fighter.bottom), int(fighter.speed_x), int(fighter.speed_y),
                int(fighter.remaining_frame), int(fighter.hit_count), _integer(fighter.state),
                _integer(fighter.action), int(bool(fighter.front)), int(bool(fighter.control)),
                int(bool(fighter.hit_confirm)), int(not attack.empty_flag), *_attack_values(attack),
            ))
            projectiles = list(getattr(fighter, "projectile_attack", ()))
            for slot in range(3):
                projectile = projectiles[slot] if slot < len(projectiles) else None
                if projectile is None:
                    out.extend(PROJECTILE.pack(0, *_empty_attack()))
                else:
                    out.extend(PROJECTILE.pack(int(not projectile.empty_flag), *_attack_values(projectile)))
        return bytes(out)

    def pending(self, keys, macros) -> FicePending:
        """Oldest retained key at index 0. The C side right-aligns a short history."""
        out = FicePending()
        kept_keys = list(keys)[-12:]
        kept_macros = list(macros)[-3:]
        out.n_keys = len(kept_keys)
        out.n_macros = len(kept_macros)
        for i, key in enumerate(kept_keys):
            out.keys[i] = int(key) & 0xFF
        for i in range(3):
            out.macros[i] = -1
        for i, macro in enumerate(kept_macros):
            out.macros[i] = int(macro)
        return out

    def proj_load(self, chars_dir: str, c1: str, c2: str) -> None:
        if self._lib.fice_proj_load(self._proj, str(chars_dir).encode(), c1.encode(), c2.encode()) != 0:
            raise ValueError(f"fice_proj_load failed for {c1} vs {c2}")

    def proj_obs(self, wire: bytes, self_index: int, own_keys, delay: int = 14
                 ) -> ctypes.Array[ctypes.c_float]:
        keys = list(own_keys or [])
        buf = (ctypes.c_uint8 * len(keys))(*[int(key) & 0xFF for key in keys]) if keys else None
        out = (ctypes.c_float * (210 + 2))()
        source = ctypes.create_string_buffer(wire)
        rc = self._lib.fice_proj_obs(
            self._proj, source, len(wire), int(self_index),
            buf, len(keys), int(delay), out)
        if rc != 0:
            raise ValueError("fice_proj_obs rejected the wire")
        return out

    def guard_decide(self, wire: bytes, self_index: int, own_keys, mode: int, margin: int,
                     intended: int, delay: int = 14) -> tuple[int, int]:
        """Task 16.0b. (info bits, held key). The key is meaningful when bit 8
        (override) is set. Reads the projected present, the same view the
        policy's observation is built from, and nothing truer."""
        lib = self._lib
        if not hasattr(lib.fice_proj_guard, "_oice_typed"):
            lib.fice_proj_guard.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
            lib.fice_proj_guard.restype = ctypes.c_int
            lib.fice_proj_guard._oice_typed = True
        keys = list(own_keys or [])
        buf = (ctypes.c_uint8 * len(keys))(*[int(key) & 0xFF for key in keys]) if keys else None
        source = ctypes.create_string_buffer(wire)
        key = ctypes.c_int(0)
        info = lib.fice_proj_guard(
            self._proj, source, len(wire), int(self_index), buf, len(keys), int(delay),
            int(mode), int(margin), int(intended), ctypes.byref(key))
        if info < 0:
            raise ValueError("fice_proj_guard rejected the wire")
        return int(info), int(key.value)

    def search_note_hold(self, handle: ctypes.c_void_p, on: bool, key: int) -> None:
        """Task 16.0b. Tell the search which key the wrapper held on the decision it just made."""
        self._lib.fice_search_note_hold.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self._lib.fice_search_note_hold.restype = ctypes.c_int
        if self._lib.fice_search_note_hold(handle, 1 if on else 0, int(key)) != 0:
            raise ValueError("search_note_hold failed")

    def read_new(self):
        """A reset tracker (game-scoped: make one per game, never reset it at a round boundary)."""
        state = ctypes.create_string_buffer(int(self._lib.fice_read_size()))
        self._lib.fice_read_reset(state)
        return state

    def read_update(self, state, wire: bytes, self_index: int) -> None:
        """Feed the tracker one delayed frame, in order."""
        source = ctypes.create_string_buffer(wire)
        if self._lib.fice_read_update_wire(state, source, len(wire), self_index) != 0:
            raise ValueError("fice_read_update_wire rejected the wire")

    def read_update_raw(self, state, empty: bool, frame: int, self_action: int, opp_action: int, opp_hp: int) -> None:
        """The tracker's update from named fields (FiceAction ids); frame -1 means no frame numbers."""
        self._lib.fice_read_update_raw(state, int(empty), int(frame), int(self_action), int(opp_action), int(opp_hp))

    def read_fill(self, state) -> list:
        out = (ctypes.c_float * 16)()
        self._lib.fice_read_fill(state, out)
        return list(out)

    def read_gaps(self, state) -> int:
        return int(self._lib.fice_read_gaps(state))

    def obs(self, wire: bytes, self_index: int, ctrl: FiceCtrl | None = None,
            pending: FicePending | None = None, super_cost: int = 150,
            spec: int | None = None, own_keys=None, delay: int = 14, read=None,
            macros=None, snap=None, live_control: float = 0.0, queue_rem: int = 0
            ) -> ctypes.Array[ctypes.c_float]:
        if self_index not in (0, 1):
            raise ValueError("self_index must be 0 or 1")
        source = ctypes.create_string_buffer(wire)
        out = (ctypes.c_float * self.obs_size)()
        if pending is None and super_cost == 150:
            if ctrl is None:
                rc = self._lib.fice_obs_from_wire(source, len(wire), self_index, out)
            else:
                rc = self._lib.fice_obs_from_wire_ctrl(
                    source, len(wire), self_index, ctypes.byref(ctrl), out)
        else:
            rc = self._lib.fice_obs_from_wire_pending(
                source, len(wire), self_index,
                None if ctrl is None else ctypes.byref(ctrl),
                None if pending is None else ctypes.byref(pending),
                int(super_cost), out)
        if rc != 0:
            raise ValueError("malformed libfice wire record")
        # Task 9.1d. Spec 5 reads the projected tail. Every other spec
        # leaves 516-727 zero, which is what the v4 builder wrote.
        if spec in (5, 6):
            tail = self.proj_obs(wire, self_index, own_keys, delay)
            for i, value in enumerate(tail):
                out[516 + i] = value
        # Task 16.1b. Spec 6 appends the lever list and the holds' legality and
        # macro history (entries 728 to 783) from the agent's own applied keys.
        # Task 16.1c. Spec 7 is v4 plus the same block, written at 516 (no projected tail).
        if spec in (6, 7):
            keys = [int(key) & 0xFF for key in (own_keys or [])]
            buf = (ctypes.c_uint8 * len(keys))(*keys) if keys else None
            fill = self._lib.fice_obs_fill_v6_wire if spec == 6 else self._lib.fice_obs_fill_v7_wire
            rc = fill(
                source, len(wire), self_index, buf, len(keys),
                None if pending is None else ctypes.byref(pending), out)
            if rc != 0:
                raise ValueError("fice_obs_fill_v6/v7_wire rejected the wire")
        # Task 16.10a. Spec 8 is v3 plus the opponent-reading block at 264, from the caller's tracker.
        if spec == 8:
            if read is None:
                raise ValueError("obs spec 8 needs the opponent-reading tracker (read=)")
            self._lib.fice_read_fill(read, ctypes.addressof(out) + 264 * ctypes.sizeof(ctypes.c_float))
        # Task 18.2a. Spec 9 is v3 plus the delay-complete block at 264 to 751: the agent's own keys and macros, the
        # compressed lever list, three older delayed snapshots (the tracker is fed this frame first), the live control
        # flag the caller has already gated, and the cc queue remainder.
        if spec == 9:
            if snap is None:
                raise ValueError("obs spec 9 needs the snapshot tracker (snap=)")
            keys = [int(key) & 0xFF for key in (own_keys or [])]
            kbuf = (ctypes.c_uint8 * len(keys))(*keys) if keys else None
            ids = [int(m) for m in (macros or [])]
            mbuf = (ctypes.c_int32 * len(ids))(*ids) if ids else None
            rc = self._lib.fice_obs_fill_v9_wire(
                snap, source, len(wire), self_index, kbuf, len(keys), mbuf, len(ids),
                float(live_control), int(queue_rem), out)
            if rc != 0:
                raise ValueError("fice_obs_fill_v9_wire rejected the wire")
        return out

    def snap_new(self):
        """A reset delayed-snapshot tracker (round-scoped: reset it at every round start)."""
        state = ctypes.create_string_buffer(int(self._lib.fice_snap_size()))
        self._lib.fice_snap_reset_buf(state)
        return state

    def snap_reset(self, state) -> None:
        self._lib.fice_snap_reset_buf(state)

    def ctrl(self, action: int, key: int, phase: int, action_repeat: int, valid: bool) -> FiceCtrl:
        return FiceCtrl(action=int(action), key=int(key) & 0xFF, phase=int(phase),
                        action_repeat=int(action_repeat), valid=bool(valid))

    def mask(self, wire: bytes, player: int, super_cost: int = 150) -> ctypes.Array[ctypes.c_ubyte]:
        if player not in (0, 1):
            raise ValueError("player must be 0 or 1")
        source = ctypes.create_string_buffer(wire)
        out = (ctypes.c_ubyte * self.num_issuable)()
        if self._lib.fice_mask_from_wire_cost(source, len(wire), player, super_cost, out) != 0:
            raise ValueError("malformed libfice wire record")
        return out

    def mask_macros(self, wire: bytes, player: int, super_cost: int = 150,
                    hold_enabled: bool = True) -> ctypes.Array[ctypes.c_ubyte]:
        """Task 16.1b. The 46-wide legality mask. With hold_enabled False the four
        holds are 0. A net still masks the holds it does not have."""
        if player not in (0, 1):
            raise ValueError("player must be 0 or 1")
        source = ctypes.create_string_buffer(wire)
        out = (ctypes.c_ubyte * NUM_MACROS)()
        if self._lib.fice_mask_macros_from_wire_cost(
                source, len(wire), player, super_cost, 1 if hold_enabled else 0, out) != 0:
            raise ValueError("malformed libfice wire record")
        return out

    @staticmethod
    def _mask_raw(mask: Any) -> "ctypes.Array[ctypes.c_ubyte]":
        """A 42-wide mask is padded with zeros (no holds); a 46-wide one is used."""
        values = [int(bit) for bit in mask]
        if len(values) == NUM_ISSUABLE:
            values += [0] * NUM_HOLDS
        if len(values) != NUM_MACROS:
            raise ValueError(f"mask has {len(values)} entries, not {NUM_ISSUABLE} or {NUM_MACROS}")
        return (ctypes.c_ubyte * NUM_MACROS)(*values)

    def keys4(self, index: int, front: bool) -> list[int]:
        """Four slots. 0 to 41 are keys() with a neutral fourth slot; 42 to 45 hold one
        key on all four."""
        out = (ctypes.c_ubyte * 4)()
        count = self._lib.fice_action_keys4(int(index), bool(front), out)
        if count < 0:
            raise ValueError(f"invalid action index {index}")
        return [int(out[i]) for i in range(4)]

    def cc_keys(self, index: int, front: bool) -> list[int]:
        """Task 18.1c. The keys of one issued action under cadence_mode cc: one or three, no neutral padding
        (fice_cc_keys). The list length is the number of frames the action occupies."""
        out = (ctypes.c_ubyte * 3)()
        count = self._lib.fice_cc_keys(int(index), bool(front), out)
        if count < 0:
            raise ValueError(f"invalid action index {index}")
        return [int(out[i]) for i in range(count)]

    def policy_cadence_cc(self, handle: ctypes.c_void_p) -> bool:
        return bool(self._lib.fice_policy_cadence_cc(handle))

    def policy_use_live_control(self, handle: ctypes.c_void_p) -> bool:
        return bool(self._lib.fice_policy_use_live_control(handle))

    def policy_last_value(self, handle: ctypes.c_void_p) -> float:
        """The value head of the last forward (decoder row 46)."""
        return float(self._lib.fice_policy_last_value(handle))

    def policy_hold_actions(self, handle: ctypes.c_void_p) -> bool:
        return bool(self._lib.fice_policy_hold_actions(handle))

    def keys(self, index: int, front: bool) -> list[int]:
        out = (ctypes.c_ubyte * 3)()
        count = self._lib.fice_action_keys(int(index), bool(front), out)
        if count < 0:
            raise ValueError(f"invalid issuable action index {index}")
        return [int(out[i]) for i in range(count)]

    def empty_front(self, player: int) -> bool:
        return bool(self._lib.fice_empty_front(player))

    def super_cost(self, chars_dir: str, name: str) -> int:
        cost = self._lib.fice_super_cost(str(chars_dir).encode(), name.encode())
        if cost < 0:
            raise ValueError(f"unknown character {name!r} for super cost lookup")
        return cost

    def obs_spec_version(self) -> int:
        return int(self._lib.fice_obs_spec_version())

    def policy_obs_spec(self, handle: ctypes.c_void_p) -> int:
        return int(self._lib.fice_policy_obs_spec(handle))

    def policy_load(self, weights_path: str) -> ctypes.c_void_p:
        err = ctypes.create_string_buffer(256)
        handle = self._lib.fice_policy_load(str(weights_path).encode(), err, len(err))
        if not handle:
            raise RuntimeError(err.value.decode(errors="replace"))
        return handle

    def policy_reset(self, handle: ctypes.c_void_p) -> None:
        self._lib.fice_policy_reset(handle)

    def policy_force_argmax(self, handle: ctypes.c_void_p) -> None:
        self._lib.fice_policy_force_argmax(handle)

    def policy_last_logits(self, handle: ctypes.c_void_p, macros: bool = False) -> list[float]:
        """Action logits of the last fice_policy_act. The value is not included. The
        first 42 unless macros is True (then all 46, holds last)."""
        out = (ctypes.c_float * NUM_MACROS)()
        self._lib.fice_policy_last_logits(handle, out)
        width = NUM_MACROS if macros else self.num_issuable
        return [float(out[i]) for i in range(width)]

    def policy_store_probs(self, handle: ctypes.c_void_p, mask: Any) -> None:
        """Masked softmax of the last forward. Does not sample and does not read an RNG."""
        self._lib.fice_policy_store_probs(handle, self._mask_raw(mask))

    def policy_last_probs(self, handle: ctypes.c_void_p, macros: bool = False) -> list[float]:
        out = (ctypes.c_float * NUM_MACROS)()
        self._lib.fice_policy_last_probs(handle, out)
        width = NUM_MACROS if macros else self.num_issuable
        return [float(out[i]) for i in range(width)]

    def policy_state_save(self, handle: ctypes.c_void_p) -> bytes:
        size = int(self._lib.fice_policy_state_size(handle))
        buf = ctypes.create_string_buffer(size)
        self._lib.fice_policy_state_save(handle, buf)
        return buf.raw

    def policy_state_load(self, handle: ctypes.c_void_p, data: bytes) -> None:
        """Task 10.2c2. Restore recurrent bytes plus the saved probabilities."""
        size = int(self._lib.fice_policy_state_size(handle))
        if len(data) != size:
            raise ValueError(f"policy state is {len(data)} bytes, checkpoint wants {size}")
        self._lib.fice_policy_state_load.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._lib.fice_policy_state_load.restype = None
        buf = ctypes.create_string_buffer(data, len(data))
        self._lib.fice_policy_state_load(handle, buf)

    # Task 8.10b. CDLL releases the GIL for the duration of each call.
    def search_create(self, weights: str, chars_dir: str, c1: str, c2: str, seat: int,
                      k: int, n: int, h: int, honest: int, threads: int, seed: int) -> ctypes.c_void_p:
        self._lib.fice_search_create.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_uint]
        self._lib.fice_search_create.restype = ctypes.c_void_p
        handle = self._lib.fice_search_create(
            str(weights).encode(), str(chars_dir).encode(), c1.encode(), c2.encode(),
            int(seat), int(k), int(n), int(h), int(honest), int(threads), int(seed))
        if not handle:
            raise RuntimeError("fice_search_create failed")
        return handle

    def search_set_opponent_model(self, handle: ctypes.c_void_p, weights: str) -> None:
        self._lib.fice_search_set_opponent_model.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._lib.fice_search_set_opponent_model.restype = ctypes.c_int
        rc = self._lib.fice_search_set_opponent_model(handle, str(weights).encode())
        if rc != 0:
            raise ValueError("search_set_opponent_model failed")

    def search_set_opponent_models(self, handle: ctypes.c_void_p,
                                   members: list[tuple[str, float]]) -> None:
        k = len(members)
        paths = (ctypes.c_char_p * k)(*[str(path).encode() for path, _ in members])
        weights = (ctypes.c_float * k)(*[float(weight) for _, weight in members])
        self._lib.fice_search_set_opponent_models.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_float)]
        self._lib.fice_search_set_opponent_models.restype = ctypes.c_int
        rc = self._lib.fice_search_set_opponent_models(handle, int(k), paths, weights)
        if rc != 0:
            raise ValueError("search_set_opponent_models failed")

    def search_set_robust(self, handle: ctypes.c_void_p, on: int, budget: int, tau: float) -> None:
        """Task 14.2a. on is 0 or 1. budget 0 matches shipped rollout count; 1 is extra."""
        self._lib.fice_search_set_robust.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float]
        self._lib.fice_search_set_robust.restype = ctypes.c_int
        if self._lib.fice_search_set_robust(handle, int(on), int(budget), float(tau)) != 0:
            raise ValueError("search_set_robust failed")

    def search_robust_stats(self, handle: ctypes.c_void_p) -> dict:
        """Per-search totals. a0_outside_top3 counts decisions whose plain action was not a matched budget."""
        a0, action, reason = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        rollouts, sound = ctypes.c_int(), ctypes.c_int()
        decisions, overrides = ctypes.c_int(), ctypes.c_int()
        gain, incomplete, unsound, total = (ctypes.c_int(), ctypes.c_int(),
                                            ctypes.c_int(), ctypes.c_int())
        self._lib.fice_search_robust_stats.argtypes = [ctypes.c_void_p] + [
            ctypes.POINTER(ctypes.c_int)] * 11
        self._lib.fice_search_robust_stats.restype = None
        self._lib.fice_search_robust_stats(
            handle, ctypes.byref(a0), ctypes.byref(action), ctypes.byref(reason),
            ctypes.byref(rollouts), ctypes.byref(sound), ctypes.byref(decisions),
            ctypes.byref(overrides), ctypes.byref(gain), ctypes.byref(incomplete),
            ctypes.byref(unsound), ctypes.byref(total))
        return {
            "decisions": int(decisions.value),
            "overrides": int(overrides.value),
            "abstain_no_gain": int(gain.value),
            "abstain_incomplete": int(incomplete.value),
            "a0_outside_top3": int(unsound.value),
            "rollouts": int(total.value),
            "last_a0": int(a0.value),
            "last_action": int(action.value),
            "last_reason": int(reason.value),
            "last_rollouts": int(rollouts.value),
            "last_sound": int(sound.value),
        }

    def search_set_opponent_posterior(self, handle: ctypes.c_void_p, mode: int) -> None:
        self._lib.fice_search_set_opponent_posterior.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._lib.fice_search_set_opponent_posterior.restype = ctypes.c_int
        if self._lib.fice_search_set_opponent_posterior(handle, int(mode)) != 0:
            raise ValueError("search_set_opponent_posterior failed")

    def search_get_opponent_posterior(self, handle: ctypes.c_void_p) -> dict:
        events = ctypes.c_int()
        skips = ctypes.c_int()
        weights = (ctypes.c_float * 4)()
        self._lib.fice_search_get_opponent_posterior.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float), ctypes.c_int]
        self._lib.fice_search_get_opponent_posterior.restype = ctypes.c_int
        mode = self._lib.fice_search_get_opponent_posterior(
            handle, ctypes.byref(events), ctypes.byref(skips), weights, 4)
        if mode < 0:
            raise ValueError("search_get_opponent_posterior failed")
        return {
            "mode": int(mode),
            "search_opponent_posterior_events": int(events.value),
            "search_opponent_posterior_skip": int(skips.value),
            "search_opponent_posterior_w": [float(weights[i]) for i in range(4)],
        }

    def search_set_threat(self, handle: ctypes.c_void_p, q: int) -> None:
        self._lib.fice_search_set_threat.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._lib.fice_search_set_threat.restype = ctypes.c_int
        if self._lib.fice_search_set_threat(handle, int(q)) != 0:
            raise ValueError("search_set_threat failed")

    def search_threat_fired(self, handle: ctypes.c_void_p) -> int:
        self._lib.fice_search_threat_fired.argtypes = [ctypes.c_void_p]
        self._lib.fice_search_threat_fired.restype = ctypes.c_int
        return int(self._lib.fice_search_threat_fired(handle))

    def search_threat_none(self, handle: ctypes.c_void_p) -> int:
        self._lib.fice_search_threat_none.argtypes = [ctypes.c_void_p]
        self._lib.fice_search_threat_none.restype = ctypes.c_int
        return int(self._lib.fice_search_threat_none(handle))

    def search_threat_actions(self, handle: ctypes.c_void_p) -> str:
        self._lib.fice_search_threat_actions.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        self._lib.fice_search_threat_actions.restype = ctypes.c_int
        buf = ctypes.create_string_buffer(1024)
        if self._lib.fice_search_threat_actions(handle, buf, len(buf)) != 0:
            raise ValueError("search_threat_actions failed")
        return buf.value.decode()

    def search_set_match(self, handle: ctypes.c_void_p, rounds: int, round_frames: int) -> None:
        self._lib.fice_search_set_match.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self._lib.fice_search_set_match.restype = None
        self._lib.fice_search_set_match(handle, int(rounds), int(round_frames))

    def search_set_lead(self, handle: ctypes.c_void_p, lead: int) -> None:
        self._lib.fice_search_set_lead.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._lib.fice_search_set_lead.restype = None
        self._lib.fice_search_set_lead(handle, int(lead))

    def search_set_extend(self, handle: ctypes.c_void_p, step: int, cap: int) -> None:
        self._lib.fice_search_set_extend.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self._lib.fice_search_set_extend.restype = ctypes.c_int
        if self._lib.fice_search_set_extend(handle, int(step), int(cap)) != 0:
            raise ValueError(f"search_set_extend {step},{cap} was refused")

    def search_set_guard(self, handle: ctypes.c_void_p, guard: int, crn: int) -> None:
        """16.5. guard adds the guard hold as one more candidate; crn gives every candidate one seed."""
        self._lib.fice_search_set_guard.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self._lib.fice_search_set_guard.restype = ctypes.c_int
        if self._lib.fice_search_set_guard(handle, int(guard), int(crn)) != 0:
            raise ValueError(f"search_set_guard {guard},{crn} was refused")

    def search_guard_stats(self, handle: ctypes.c_void_p) -> dict:
        self._lib.fice_search_guard_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        self._lib.fice_search_guard_stats.restype = ctypes.c_int
        out = (ctypes.c_long * 5)()
        if self._lib.fice_search_guard_stats(handle, out) != 0:
            raise ValueError("search_guard_stats was refused")
        return {"decisions": out[0], "candidates": out[1], "chosen": out[2], "gap_sum": out[3], "gap_n": out[4]}

    def search_set_dfb(self, handle: ctypes.c_void_p, table: list) -> None:
        """16.9. The opponent's DFB in rollouts and hidden frames, with probability table[bin] (96 values)."""
        if len(table) != 96:
            raise ValueError("the DFB table has 96 values")
        self._lib.fice_search_set_dfb.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
        self._lib.fice_search_set_dfb.restype = ctypes.c_int
        arr = (ctypes.c_float * 96)(*[float(x) for x in table])
        if self._lib.fice_search_set_dfb(handle, 1, arr) != 0:
            raise ValueError("search_set_dfb was refused")

    def search_dfb_stats(self, handle: ctypes.c_void_p) -> dict:
        self._lib.fice_search_dfb_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        self._lib.fice_search_dfb_stats.restype = ctypes.c_int
        out = (ctypes.c_long * 2)()
        if self._lib.fice_search_dfb_stats(handle, out) != 0:
            raise ValueError("search_dfb_stats was refused")
        return {"checked": out[0], "fired": out[1]}

    def search_set_deadline(self, handle: ctypes.c_void_p, ms: float) -> None:
        """16.8. The anytime deadline in ms per search; 0 is off."""
        self._lib.fice_search_set_deadline.argtypes = [ctypes.c_void_p, ctypes.c_double]
        self._lib.fice_search_set_deadline.restype = ctypes.c_int
        if self._lib.fice_search_set_deadline(handle, float(ms)) != 0:
            raise ValueError(f"search_set_deadline {ms} was refused")

    def search_set_frame_start(self, handle: ctypes.c_void_p, ns: int) -> None:
        """16.8. The CLOCK_MONOTONIC ns (time.perf_counter_ns) of the frame whose arrival starts the next search."""
        self._lib.fice_search_set_frame_start.argtypes = [ctypes.c_void_p, ctypes.c_longlong]
        self._lib.fice_search_set_frame_start.restype = None
        self._lib.fice_search_set_frame_start(handle, int(ns))

    def search_set_timing(self, handle: ctypes.c_void_p, on: int) -> None:
        self._lib.fice_search_set_timing.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._lib.fice_search_set_timing.restype = None
        self._lib.fice_search_set_timing(handle, int(on))

    TIMING_KEYS = ("total", "live", "belief", "rebuild", "rollout_wall", "forward", "self", "opp", "step",
                   "bind", "rounds", "candidates", "cut", "fallback")

    def search_timing(self, handle: ctypes.c_void_p) -> dict:
        self._lib.fice_search_timing.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
        self._lib.fice_search_timing.restype = ctypes.c_int
        out = (ctypes.c_double * 14)()
        if self._lib.fice_search_timing(handle, out) != 0:
            raise ValueError("search_timing was refused")
        return dict(zip(self.TIMING_KEYS, (float(x) for x in out)))

    def search_deadline_stats(self, handle: ctypes.c_void_p) -> dict:
        self._lib.fice_search_deadline_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
        self._lib.fice_search_deadline_stats.restype = ctypes.c_int
        out = (ctypes.c_long * 4)()
        if self._lib.fice_search_deadline_stats(handle, out) != 0:
            raise ValueError("search_deadline_stats was refused")
        return {"decisions": out[0], "cut": out[1], "none": out[2], "rounds": out[3]}

    def search_work(self, handle: ctypes.c_void_p) -> dict:
        self._lib.fice_search_work.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_long), ctypes.POINTER(ctypes.c_long),
            ctypes.POINTER(ctypes.c_long), ctypes.POINTER(ctypes.c_long),
            ctypes.POINTER(ctypes.c_long), ctypes.POINTER(ctypes.c_long),
            ctypes.POINTER(ctypes.c_double)]
        self._lib.fice_search_work.restype = None
        frames = ctypes.c_long()
        forwards = ctypes.c_long()
        extended = ctypes.c_long()
        decisions = ctypes.c_long()
        endpoint = ctypes.c_long()
        fallbacks = ctypes.c_long()
        wall = ctypes.c_double()
        self._lib.fice_search_work(handle, ctypes.byref(frames), ctypes.byref(forwards),
                                   ctypes.byref(extended), ctypes.byref(decisions),
                                   ctypes.byref(endpoint), ctypes.byref(fallbacks),
                                   ctypes.byref(wall))
        return {
            "frames": int(frames.value),
            "forwards": int(forwards.value),
            "extended": int(extended.value),
            "decisions": int(decisions.value),
            "endpoint_sum": int(endpoint.value),
            "fallbacks": int(fallbacks.value),
            "wall_ms": float(wall.value),
        }

    def search_lead_stats(self, handle: ctypes.c_void_p) -> dict:
        self._lib.fice_search_lead_stats.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double)]
        self._lib.fice_search_lead_stats.restype = None
        collects = ctypes.c_int()
        waits = ctypes.c_int()
        fallbacks = ctypes.c_int()
        wait_sum = ctypes.c_double()
        wait_max = ctypes.c_double()
        self._lib.fice_search_lead_stats(handle, ctypes.byref(collects), ctypes.byref(waits),
                                         ctypes.byref(fallbacks), ctypes.byref(wait_sum),
                                         ctypes.byref(wait_max))
        return {
            "collects": int(collects.value),
            "waits": int(waits.value),
            "fallbacks": int(fallbacks.value),
            "wait_ms_sum": float(wait_sum.value),
            "wait_ms_max": float(wait_max.value),
        }

    def search_begin(self, handle: ctypes.c_void_p) -> None:
        """Start the decision for the frame `lead` steps ahead. Returns at once."""
        self._lib.fice_search_begin.argtypes = [ctypes.c_void_p]
        self._lib.fice_search_begin.restype = ctypes.c_int
        if self._lib.fice_search_begin(handle) != 0:
            raise RuntimeError("fice_search_begin failed")

    def search_observe(self, handle: ctypes.c_void_p, wire: bytes, own_key: int,
                       own_ctrl: FiceCtrl) -> None:
        self._lib.fice_search_observe.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(FiceCtrl)]
        self._lib.fice_search_observe.restype = ctypes.c_int
        source = ctypes.create_string_buffer(wire)
        if self._lib.fice_search_observe(handle, source, len(wire), int(own_key) & 0xFF,
                                         ctypes.byref(own_ctrl)) != 0:
            raise ValueError("fice_search_observe rejected the wire")

    def search_decide(self, handle: ctypes.c_void_p, mask: Any) -> int:
        self._lib.fice_search_decide.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_ubyte), ctypes.POINTER(ctypes.c_int)]
        self._lib.fice_search_decide.restype = ctypes.c_int
        raw = self._mask_raw(mask)
        out = ctypes.c_int()
        action = self._lib.fice_search_decide(handle, raw, ctypes.byref(out))
        if action < 0:
            raise RuntimeError("fice_search_decide failed")
        return int(action)

    def search_diag_enable(self, handle: ctypes.c_void_p, on: bool = True) -> None:
        """Task 10.2b. Refuses a K/N the fixed record cannot hold."""
        self._lib.fice_search_diag_enable.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._lib.fice_search_diag_enable.restype = ctypes.c_int
        if self._lib.fice_search_diag_enable(handle, int(bool(on))) != 0:
            raise RuntimeError("fice_search_diag_enable failed")

    def search_diag(self, handle: ctypes.c_void_p) -> FiceSearchDiag:
        """The record for the last decided key. Raises if none is committed."""
        self._lib.fice_search_diag_get.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(FiceSearchDiag), ctypes.c_size_t]
        self._lib.fice_search_diag_get.restype = ctypes.c_int
        out = FiceSearchDiag()
        rc = self._lib.fice_search_diag_get(handle, ctypes.byref(out), ctypes.sizeof(out))
        if rc == 1:
            raise LookupError("no search diagnostic committed")
        if rc != 0:
            raise RuntimeError("fice_search_diag_get failed")
        return out

    def search_factor_enable(self, handle: ctypes.c_void_p) -> None:
        """Task 14.1b. Refuses a K above 42 or an N above 4."""
        self._lib.fice_search_factor_diag_enable.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._lib.fice_search_factor_diag_enable.restype = ctypes.c_int
        if self._lib.fice_search_factor_diag_enable(handle, 1) != 0:
            raise RuntimeError("fice_search_factor_diag_enable failed")

    def search_factor_diag(self, handle: ctypes.c_void_p) -> dict:
        self._lib.fice_search_factor_diag_get.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(FiceSearchFactorDiag), ctypes.c_size_t]
        self._lib.fice_search_factor_diag_get.restype = ctypes.c_int
        out = FiceSearchFactorDiag()
        rc = self._lib.fice_search_factor_diag_get(handle, ctypes.byref(out), ctypes.sizeof(out))
        if rc == 1:
            raise LookupError("no factor diagnostic committed")
        if rc != 0:
            raise RuntimeError("fice_search_factor_diag_get failed")
        k = int(out.k)
        n = int(out.n)
        return {
            "version": int(out.version),
            "k": k,
            "n": n,
            "horizon": int(out.horizon),
            "chosen_action": int(out.chosen_action),
            "chosen_index": int(out.chosen_index),
            "ms": float(out.ms),
            "candidate": [int(out.candidate[i]) for i in range(k)],
            "prior": [float(out.prior[i]) for i in range(k)],
            "q": [float(out.q[i]) for i in range(k)],
            "returns": [[float(out.returns[i][j]) for j in range(n)] for i in range(k)],
        }

    def search_last_ms(self, handle: ctypes.c_void_p) -> float:
        self._lib.fice_search_last_ms.argtypes = [ctypes.c_void_p]
        self._lib.fice_search_last_ms.restype = ctypes.c_double
        return float(self._lib.fice_search_last_ms(handle))

    def probe_create(self, self_weights: str, opp_weights: str | None, chars_dir: str,
                     c1: str, c2: str, seat: int, seed: int, honest: int, threads: int,
                     bot: int) -> ctypes.c_void_p:
        self._lib.fice_probe_create.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_char_p, ctypes.c_int, ctypes.c_uint, ctypes.c_int,
            ctypes.c_int, ctypes.c_int]
        self._lib.fice_probe_create.restype = ctypes.c_void_p
        handle = self._lib.fice_probe_create(
            str(self_weights).encode(), None if opp_weights is None else str(opp_weights).encode(),
            str(chars_dir).encode(), c1.encode(), c2.encode(), int(seat), int(seed),
            int(honest), int(threads), int(bot))
        if not handle:
            raise RuntimeError("fice_probe_create failed")
        return handle

    def probe_free(self, handle: ctypes.c_void_p) -> None:
        self._lib.fice_probe_free.argtypes = [ctypes.c_void_p]
        self._lib.fice_probe_free.restype = None
        self._lib.fice_probe_free(handle)

    def probe_set_match(self, handle: ctypes.c_void_p, rounds: int, round_frames: int) -> None:
        self._lib.fice_probe_set_match.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self._lib.fice_probe_set_match.restype = ctypes.c_int
        if self._lib.fice_probe_set_match(handle, int(rounds), int(round_frames)) != 0:
            raise ValueError("fice_probe_set_match failed")

    def probe_round_start(self, handle: ctypes.c_void_p, round: int) -> None:
        self._lib.fice_probe_round_start.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._lib.fice_probe_round_start.restype = ctypes.c_int
        if self._lib.fice_probe_round_start(handle, int(round)) != 0:
            raise ValueError("fice_probe_round_start failed")

    def probe_step_keys(self, handle: ctypes.c_void_p, key0: int, key1: int) -> int:
        self._lib.fice_probe_step_keys.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self._lib.fice_probe_step_keys.restype = ctypes.c_int
        return int(self._lib.fice_probe_step_keys(handle, int(key0), int(key1)))

    def probe_set_action(self, handle: ctypes.c_void_p, action: int) -> None:
        self._lib.fice_probe_set_action.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._lib.fice_probe_set_action.restype = ctypes.c_int
        if self._lib.fice_probe_set_action(handle, int(action)) != 0:
            raise ValueError("fice_probe_set_action failed")

    def probe_observe(self, handle: ctypes.c_void_p, wire: bytes, own_key: int,
                      own_ctrl: FiceCtrl) -> None:
        self._lib.fice_probe_observe.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(FiceCtrl)]
        self._lib.fice_probe_observe.restype = ctypes.c_int
        source = ctypes.create_string_buffer(wire)
        if self._lib.fice_probe_observe(handle, source, len(wire), int(own_key) & 0xFF,
                                        ctypes.byref(own_ctrl)) != 0:
            raise ValueError("fice_probe_observe rejected the wire")

    def probe_set_context(self, handle: ctypes.c_void_p, player: int, action: int, key: int,
                          phase: int, valid: bool, keys, macros) -> None:
        """Reviewer R2-prep. One player's recorded controller context."""
        keys = [int(k) for k in keys]
        macros = [int(m) for m in macros]
        self._lib.fice_probe_set_context.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        self._lib.fice_probe_set_context.restype = ctypes.c_int
        raw_keys = (ctypes.c_int * max(len(keys), 1))(*keys)
        raw_macros = (ctypes.c_int * max(len(macros), 1))(*macros)
        if self._lib.fice_probe_set_context(handle, int(player), int(action), int(key),
                                            int(phase), int(bool(valid)), raw_keys, len(keys),
                                            raw_macros, len(macros)) != 0:
            raise ValueError("fice_probe_set_context failed")

    def probe_truth_obs(self, handle: ctypes.c_void_p, player: int) -> list[float]:
        """Reviewer R2-prep. The truth replay's observation for one player."""
        self._lib.fice_probe_truth_obs.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_int]
        self._lib.fice_probe_truth_obs.restype = ctypes.c_int
        out = (ctypes.c_float * self.obs_size)()
        n = self._lib.fice_probe_truth_obs(handle, int(player), out, self.obs_size)
        if n < 0:
            raise ValueError("fice_probe_truth_obs failed")
        return list(out)[:n]

    def _probe_run(self, name, handle, k: int, n: int, h: int, memory: int,
                   state_mode: int, opponent_mode: int, crn: int,
                   self_state: bytes | None, opp_state: bytes | None,
                   extra: Any, seed: int) -> FiceProbeDiag:
        self_state = b"" if self_state is None else bytes(self_state)
        opp_state = b"" if opp_state is None else bytes(opp_state)
        self_buf = ctypes.create_string_buffer(self_state, len(self_state)) if self_state else None
        opp_buf = ctypes.create_string_buffer(opp_state, len(opp_state)) if opp_state else None
        if name == "run":
            self._lib.fice_probe_run.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int),
                ctypes.c_int, ctypes.c_uint, ctypes.POINTER(FiceProbeDiag), ctypes.c_size_t]
            self._lib.fice_probe_run.restype = ctypes.c_int
            raw = (ctypes.c_int * len(extra))(*extra) if extra else None
            out = FiceProbeDiag()
            rc = self._lib.fice_probe_run(
                handle, int(k), int(n), int(h), int(memory), int(state_mode),
                int(opponent_mode), int(crn), self_buf, len(self_state),
                opp_buf, len(opp_state), raw, len(extra or ()), int(seed),
                ctypes.byref(out), ctypes.sizeof(out))
        else:
            self._lib.fice_probe_run_list.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int),
                ctypes.c_int, ctypes.c_uint, ctypes.POINTER(FiceProbeDiag), ctypes.c_size_t]
            self._lib.fice_probe_run_list.restype = ctypes.c_int
            raw = (ctypes.c_int * len(extra))(*extra)
            out = FiceProbeDiag()
            rc = self._lib.fice_probe_run_list(
                handle, int(k), int(n), int(h), int(memory), int(state_mode),
                int(opponent_mode), int(crn), self_buf, len(self_state),
                opp_buf, len(opp_state), raw, len(extra), int(seed),
                ctypes.byref(out), ctypes.sizeof(out))
        if rc != 0:
            raise ValueError(f"{name} failed with {rc}")
        return out

    def probe_run(self, handle: ctypes.c_void_p, k: int, n: int, h: int, memory: int,
                  state_mode: int, opponent_mode: int, self_state: bytes | None = None,
                  opp_state: bytes | None = None, extra: Any = None,
                  seed: int = 1, crn: int = 0) -> FiceProbeDiag:
        return self._probe_run("run", handle, k, n, h, memory, state_mode, opponent_mode,
                               crn, self_state, opp_state, list(extra or ()), seed)

    def probe_run_list(self, handle: ctypes.c_void_p, k: int, n: int, h: int, memory: int,
                       state_mode: int, opponent_mode: int, candidates: Any,
                       self_state: bytes | None = None, opp_state: bytes | None = None,
                       seed: int = 1, crn: int = 0) -> FiceProbeDiag:
        return self._probe_run("run_list", handle, k, n, h, memory, state_mode, opponent_mode,
                               crn, self_state, opp_state, list(candidates), seed)

    def probe_run_branches(self, handle: ctypes.c_void_p, k: int, n: int, h: int, memory: int,
                           state_mode: int, opponent_mode: int, candidates: Any,
                           self_state: bytes | None = None, opp_state: bytes | None = None,
                           seed: int = 1, crn: int = 0,
                           buffer_size: int | None = None) -> FiceProbeBranchDiag:
        """Task 15.3a.3. probe_run_list plus the per-branch damage timing. `buffer_size` only lets a test hand the
        library a record that is too short."""
        self_state = b"" if self_state is None else bytes(self_state)
        opp_state = b"" if opp_state is None else bytes(opp_state)
        self_buf = ctypes.create_string_buffer(self_state, len(self_state)) if self_state else None
        opp_buf = ctypes.create_string_buffer(opp_state, len(opp_state)) if opp_state else None
        fn = self._lib.fice_probe_run_branches
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.c_uint, ctypes.POINTER(FiceProbeBranchDiag), ctypes.c_size_t]
        fn.restype = ctypes.c_int
        cands = list(candidates)
        raw = (ctypes.c_int * len(cands))(*cands)
        out = FiceProbeBranchDiag()
        size = ctypes.sizeof(out) if buffer_size is None else int(buffer_size)
        rc = fn(handle, int(k), int(n), int(h), int(memory), int(state_mode), int(opponent_mode), int(crn),
                self_buf, len(self_state), opp_buf, len(opp_state), raw, len(cands), int(seed),
                ctypes.byref(out), size)
        if rc != 0:
            raise ValueError(f"fice_probe_run_branches failed with {rc}")
        return out

    def search_set_read_scope(self, handle: ctypes.c_void_p, round_scope: bool) -> None:
        """17.4b1. True: fice_search_round_reset also restarts the shadow's v8 block (env.read_scope round)."""
        self._lib.fice_search_set_read_scope.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._lib.fice_search_set_read_scope.restype = ctypes.c_int
        if self._lib.fice_search_set_read_scope(handle, 1 if round_scope else 0) != 0:
            raise ValueError("fice_search_set_read_scope failed")

    def search_round_reset(self, handle: ctypes.c_void_p) -> None:
        self._lib.fice_search_round_reset.argtypes = [ctypes.c_void_p]
        self._lib.fice_search_round_reset.restype = None
        self._lib.fice_search_round_reset(handle)

    def search_free(self, handle: ctypes.c_void_p) -> None:
        self._lib.fice_search_free.argtypes = [ctypes.c_void_p]
        self._lib.fice_search_free.restype = None
        self._lib.fice_search_free(handle)

    def search_policy_rng(self, handle: ctypes.c_void_p) -> int:
        """Live-policy LCG inside the search object, before the next decide."""
        self._lib.fice_search_policy_rng.argtypes = [ctypes.c_void_p]
        self._lib.fice_search_policy_rng.restype = ctypes.c_uint
        return int(self._lib.fice_search_policy_rng(handle))

    def policy_act(self, handle: ctypes.c_void_p, obs: Any, mask: Any, rng: ctypes.c_uint) -> int:
        obs_arr = (ctypes.c_float * self.obs_size)(*obs)
        mask_arr = self._mask_raw(mask)
        return int(self._lib.fice_policy_act(handle, obs_arr, mask_arr, ctypes.byref(rng)))

    def policy_observe(self, handle: ctypes.c_void_p, obs: Any, mask: Any, rng: ctypes.c_uint) -> None:
        """Advance recurrent state. The C side does not read rng."""
        obs_arr = (ctypes.c_float * self.obs_size)(*obs)
        mask_arr = self._mask_raw(mask)
        self._lib.fice_policy_observe(handle, obs_arr, mask_arr, ctypes.byref(rng))

    def policy_free(self, handle: ctypes.c_void_p) -> None:
        self._lib.fice_policy_free(handle)
