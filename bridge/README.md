# FICE bridge

Build the C bridge, run its offline check, then launch a random-policy match:

```sh
make -C engine lib
make bridge-test
python -m bridge.watch --opponent MctsAi23i --window
```

The bridge packs only delayed `FrameData` into the versioned wire format and
derives its action mask from that same delayed record. It intentionally ignores
`is_control` and the non-delayed feed: using either would make deployment see
information the environment did not provide during training.

## Native CommandCenter cadence (18.1c)

A checkpoint whose sidecar says `"cadence_mode": "cc"` is played on the native queue, not the 4-frame clock:
`PufferAgent` acts whenever its key queue is empty, takes the keys from `Engine.cc_keys(index, front)` (one frame for
a one-key action, three for DASH, BACK_STEP and the specials, no neutral padding) and sends one per frame. `ctrl.phase`
is the queue position (0 for a one-key action, 0, 1, 2 for a three-key one), and the queue is cleared at every round
end, as `engine/fice.h` clears it. `use_live_control` (sidecar, default false) says the policy reads the live
`isControl` that `get_information` receives; the agent keeps it in `_is_control` either way
(`AIInterface.java:50-56`: it is not delayed). Absent fields mean `repeat` and `false`, so every older checkpoint is
unchanged. cc is refused with search, the guard wrapper and hold actions. `tools/test_cc_parity.py` replays an env_eval
`--step-log` of a seeded 3-round game through the agent and compares key, decision, phase and `is_control` on every
frame, cc against cc and cc against a repeat seat.
