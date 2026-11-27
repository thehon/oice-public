# The BlackMamba recordings

These are recordings of real games between our shipped agent and BlackMamba, the
winner of the 2021 FightingICE competition, in the FightingICE 7.1 Java game.
Our agent is P1; BlackMamba is P2. Both play in real time: the game does not wait
for either of them, and every agent sees the fight 14 frames late.

| Cut | What it is |
| --- | --- |
| [Full games (MP4, 4 min 28 s)](assets/oice-vs-blackmamba-full.mp4) · [GIF](assets/oice-vs-blackmamba-full.gif) | Games 1–3, whole and unedited apart from a caption bar. The GIF is the first 15 seconds of game 1. |
| [Highlights (MP4, 79 s)](assets/oice-vs-blackmamba-highlights.mp4) · [GIF](assets/oice-vs-blackmamba-highlights.gif) | Labelled as highlights: the last 8 seconds of **every** round, all nine, including the round we lost. The GIF is the three match-ending knockouts. |

## Which games, and why these

The rule was fixed before any game was played: **the first three games of
`eval_bridge --seed 40000`, all shown, in order.** We did not play more games
and pick the best. All three were wins for our agent:

| Game | Rounds (P1 HP – P2 HP at the end of each) | Result |
| --- | --- | --- |
| 1 | 0–80 (BlackMamba wins), 112–0, 152–0 | We win 2–1 |
| 2 | 104–0, 160–0, 340–0 | We win 3–0 |
| 3 | 365–0, 70–0, 129–0 | We win 3–0 |

That is a little better than our average: over 400 real-time games, we won 88%
of matches by +387 HP a game (the [results table](../README.md)).

The agent is `s58g1m-main-s58150@1499873280`, the shipped network, with no search.
The games ran on a quiet rented machine on its own, after the seat-2 check. The
bridge's decision time was 0.6 ms median, 3.4 ms worst, and no frame was late.

## How the video was made

FightingICE writes a replay file (`.dat`) for every game. It stores both
fighters' action, animation frame, HP, energy, position and facing for every
frame, along with the keys pressed. The game's own Replay scene re-simulates the
fight from the keys alone, and it drifts. It starts the fighters at x = 40/500,
but the real games started at 100/460. In game 1 its round 1 ran to the time
limit, when the real round ended in a knockout after 38 seconds.

So we patched the Replay scene for rendering only
([`render/replay_state_capture.diff`](assets/render/replay_state_capture.diff)).
After each simulated frame, both fighters are set to the state the real game
recorded for that frame. The picture is the recorded game, drawn by the game's
own renderer. Every round in the render ends on the same frame as in the real
game.

The patch also hides the debug hit boxes and uses a smaller HUD font. It writes
one OpenGL back-buffer image per simulation frame, and these are encoded at
60 Hz, so the video runs at true game speed. The capture and cut scripts are in
[`assets/render/`](assets/render/).

The [provenance record](assets/oice-vs-blackmamba.json) pins the weights, the
replay files, the game jar, the patch and every media file with SHA-256.
BlackMamba's jar and data are not in this repository.

These clips illustrate the result; they are not the measurement. The numbers
come from the pre-registered audit in [FINDINGS.md](../FINDINGS.md).
