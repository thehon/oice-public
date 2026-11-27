<p align="center">
  <img src="docs/assets/oice-banner.svg" alt="oice: learning to fight with a 14-frame delay" width="100%" />
</p>

# oice

**We trained a FightingICE agent from scratch with self-play reinforcement learning, and it beats BlackMamba, the 2021 competition champion.**

<p align="center">
  <a href="https://github.com/TeamFightingICE/FightingICE"><img src="https://img.shields.io/badge/game-FightingICE%207.1-1f6feb" alt="FightingICE 7.1" /></a>
  <a href="engine/"><img src="https://img.shields.io/badge/simulator-C-555555" alt="C simulator" /></a>
  <a href="https://github.com/PufferAI/PufferLib"><img src="https://img.shields.io/badge/training-PufferLib%205.0-8250df" alt="PufferLib 5.0" /></a>
  <a href="https://app.primeintellect.ai/dashboard/environments/thehon/oice-env"><img src="https://img.shields.io/badge/Prime%20Intellect-oice--env-0a7d5a" alt="Prime Intellect: oice-env" /></a>
  <a href="https://app.primeintellect.ai/dashboard/environments/thehon/oice-rl-training"><img src="https://img.shields.io/badge/Prime%20Intellect-oice--rl--training-0a7d5a" alt="Prime Intellect: oice-rl-training" /></a>
</p>

<!-- DRAFT: Henry picks the hero GIF: highlights (below) or full (docs/assets/oice-vs-blackmamba-full.gif). -->
<p align="center">
  <a href="docs/assets/oice-vs-blackmamba-highlights.mp4">
    <img src="docs/assets/oice-vs-blackmamba-highlights.gif" alt="Highlights: the three match-ending knockouts of our agent (P1) against BlackMamba (P2), FightingICE Java game, real time" width="768" />
  </a>
  <br />
  <em>Our agent (P1) against BlackMamba (P2), real time, in the FightingICE Java game: the three match-ending rounds.
  <a href="docs/assets/oice-vs-blackmamba-highlights.mp4">Highlights of every round</a> · <a href="docs/assets/oice-vs-blackmamba-full.mp4">The three full games, unedited</a> · <a href="docs/FIGHT_DEMO.md">How they were chosen and recorded</a></em>
</p>

---

FightingICE is the fighting game of the IEEE Conference on Games AI competition. Every agent sees the fight **14 frames late**, about a quarter of a second, so it has to act on where the opponent was, not where it is. BlackMamba won the 2021 competition. From our first audit in October until now, it beat every agent we built.

Our shipped agent is one small neural network. It plays from the game state alone, with no look-ahead search and no hand-written rules, and it never saw BlackMamba during training.

| Against | Games | Matches won | HP margin per game [95% CI] |
| --- | ---: | ---: | ---: |
| **BlackMamba** (2021 #1), real time | 400 | **352 (88%)** | **+387** [+361, +413] |
| **BlackMamba**, input-synced | 400 | **362 (91%)** | **+409** [+384, +434] |
| BlackMamba, our agent as player 2, real time | 400 | **349 (87%)** | **+354** [+330, +378] |
| Eight other competition bots (2018–2021), real time | 800 | **800 (100%)** | +1,002 to +1,130 per bot |
| The same eight bots, our agent as player 2 | 800 | **800 (100%)** | +1,013 to +1,116 per bot |
| *Our previous agent vs BlackMamba, for comparison* | 400 | | −99 [−139, −59] |

"HP margin" is HP dealt minus HP taken, summed over a game's three rounds. A match is won by taking the majority of its rounds. Real time means the game does not wait for either agent; input-synced means it does. Every Java game before this audit had our agent as player 1, so we also played both seats: as player 2 it also won 346 of 400 input-synced games (+353 [+326, +379]). The audit's rules were committed before its first game, and BlackMamba was never used to train or to choose anything.

## Try it yourself

The arena behind this work is packaged as two environments on the [Prime Intellect Environments Hub](https://app.primeintellect.ai/dashboard/environments), built on [Verifiers](https://github.com/PrimeIntellect-ai/verifiers). Both share our C simulator, frozen opponents from the research, scoring, and an HTML replay viewer.

| Environment | The question | What the agent does |
| --- | --- | --- |
| [**oice-env**](https://app.primeintellect.ai/dashboard/environments/thehon/oice-env) | Can a coding agent write a fighter? | Writes a Python controller, tests it against frozen opponents and submits one |
| [**oice-rl-training**](https://app.primeintellect.ai/dashboard/environments/thehon/oice-rl-training) | Can a coding agent train a fighter? | Writes its own learning code, trains within a fixed compute budget and submits a policy |

`oice-env` is also a plain RL environment. `FightingEnv` and the batched `VecFightingEnv` give you reset and step with delayed observations, legal-action masks and a damage reward, so you can attach your own training loop. The hardest built-in opponent is `policy-s58`, the agent in the video, playing the same way it does here.

```sh
prime env install thehon/oice-env@0.1.0rc16 --prerelease
prime env install thehon/oice-rl-training@0.1.0rc10 --prerelease
```

The policies, `policy-s58` included, come from the [`oice-env-weights-v1`](https://github.com/thehon/oice/releases/tag/oice-env-weights-v1) release, and the character tables from FightingICE's own v7.1 release. The [oice-env README](https://github.com/thehon/oice/blob/env-e31-ship/environments/oice/README.md#install-and-prepare-the-arena) has the five commands that prepare them.

```python
from oice_env import FightingEnv

env = FightingEnv("policy-s58", rounds=1, round_frames=3600)
try:
    observation, info = env.reset(seed=123)
    # Feed observations into your policy and call env.step(action).
finally:
    env.close()
```

The environments do not include BlackMamba or any other competition agent, so their scores are not comparable with the results above.

## From woe to go

**The foundations.** We rewrote FightingICE 7.1's combat in C: hitboxes, motion tables, energy, projectiles, guarding and combos. A golden-fixture harness checks it against the Java game frame by frame. On top of it sits [PufferLib](https://github.com/PufferAI/PufferLib)'s CUDA PPO trainer, which runs millions of game frames a second on one GPU. The policy outputs key presses, not high-level actions, and it trains with the same 14-frame delay the competition applies. A bridge runs the trained network inside the real Java game.

**Early wins.** Small recurrent policies trained by self-play beat ReiwaThunder (2019 #1) in all 30 games. Adding a short look-ahead search on top of the policy beat Thunder2021 (2021 #3). BlackMamba beat that first agent by 616 HP a game; with search, by 284.

**The woe.** For the next month, almost every idea passed our development tests and then failed against BlackMamba:
- Training at the true delay looked 367 HP better on our test panel, and the pick lost every match to BlackMamba.
- Seeds of the same recipe differed by 100 to 230 HP, enough to hide most effects.
- The best agent of this era, `s41c` with search, still lost about 63% of matches.

Then we trained a network only to beat our own agent. This exploiter, EXP1, won 400 games out of 400 by baiting the search and punishing it with one special move. BlackMamba's games showed the same pattern: the search we relied on had become the weakness. Six research lines tried to patch it, with exact opponent models, guards, anchors and fine-tunes, and none passed confirmation.

**The diagnosis.** A review of BlackMamba's replays found walls we had built ourselves:
- Our agent could start an attack on only two of every four frames; BlackMamba used all four.
- We threw away the game's live "can I act now" signal, which the competition allows.
- Our training opponents were old checkpoints trained at the wrong delay.
- The search scored 16 frames of HP and could not see the recovery of the moves it chose.

**The reset.** We started a new lineage from scratch (line 18):
- The agent now decides on the game's own command timing, as the Java bots do.
- It reads the live control signal and has a larger network.
- It trains against a league that includes clones of real competition bots and exploiters built to attack it.

The first plain network of the new recipe beat the old agent's network by 819 HP a game in the simulator. Four league generations later, the first-generation champion was still the best. It won all 800 real-time games against eight competition bots, and then it beat BlackMamba.

[JOURNEY.md](JOURNEY.md) tells the whole story in order, including the dead ends. [FINDINGS.md](FINDINGS.md) is the source of truth for every number.

## The recipe

<p align="center"><img src="docs/assets/ship-recipe.svg" alt="How the shipped agent was trained: its opponent mix, its league, and four league generations of which the first is shipped" width="900" /></p>

**What it sees and does.**
- **Input:** 752 numbers a decision: both fighters' positions, states, HP, energy and projectiles, its own recent keys, and a few older snapshots of the fight. The game data is 14 frames old. The one live input is whether its own fighter can act right now.
- **Output:** one of 46 moves, chosen whenever its fighter can take a new command, as the game's own CommandCenter does.
- **Network:** a residual MLP, 4 blocks of 512 units, about 1 ms a decision on one CPU core.
- **At play time:** it samples a move. There is no search.

**Who it trains against.** Each training game draws an opponent:

| Share | Opponent |
| ---: | --- |
| 25% | Its current self |
| 37.5% | Its own past snapshots, a growing pool sampled toward the ones it loses to |
| 37.5% | A fixed league of 15 (below) |

The league:
- The previous champion.
- Four exploiters, each trained 300M steps only to beat it, in standard, defensive, aggressive and zoning styles.
- Imitation clones of six competition bots, learned from 3,500 recorded Java games.
- Four scripted bots.

**How it learns.**
- **Algorithm:** PPO with the Muon optimiser, 3,840 games in parallel, 1.5 billion steps from scratch.
- **Entropy 0.02:** keeps the policy varied. Lower values collapsed it to near-fixed play within 65M steps.
- **Critic:** during training only, a separate critic sees the true, undelayed game state.
- **Auxiliary head:** a small head on the player's network learns to predict what the opponent is doing right now.
- **Reward:** the HP difference.

**How it was chosen.** The league runs in generations, following [PSRO](https://arxiv.org/abs/1711.00832):
1. Train exploiters against the current champion.
2. Train new champion seeds against everything so far.

We ran four generations. Every later champion lost to the first one head to head, by 160 to 283 HP, so a new champion must now beat the incumbent directly.

**Where the ideas came from.**

| Ingredient | Inspiration |
| --- | --- |
| A league of main agents and exploiters | [AlphaStar](https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf) (Vinyals et al., 2019) |
| Generations of best responses to the current population | [PSRO](https://arxiv.org/abs/1711.00832) (Lanctot et al., 2017) |
| Exploitability as the measure in fighting games | [FightLadder](https://arxiv.org/abs/2406.02081) (ICML 2024): league training reaches the best Elo, yet a fresh exploiter beats every method |
| Exploiters that differ from the main agent | [Shūkai](https://arxiv.org/abs/2406.01103) (ICML 2024) |
| Opponents with distinct styles | [Blade & Soul](https://arxiv.org/abs/1904.03821) (NCSoft, 2019) |
| Under delay: a critic on the undelayed state, the action history in the input, a state-prediction loss | [Wang et al.](https://openreview.net/forum?id=Z8UfDs4J46) (ICLR 2024) |
| Privileged information in the critic only | [Baisero and Amato](https://arxiv.org/abs/2105.11674), asymmetric RL under partial observability |
| Delay in fighting games | [Firoiu et al.](https://arxiv.org/abs/1810.07286) (2018) |
| Confidence intervals over seeds and games | [Agarwal et al.](https://arxiv.org/abs/2108.13264) (NeurIPS 2021) |

## How we kept ourselves honest

- **BlackMamba is held out.** It is never a training opponent or a selection metric. Each candidate gets one audit, with the games, seeds and verdicts committed in advance.
- **Real time is measured alone.** Real-time games run on a whole, otherwise idle machine. A batch where our agent is late on more than 0.5% of frames does not count.
- **Every number has a record.** Each result names its checkpoint, seeds, games and scorer in [FINDINGS.md](FINDINGS.md), including the many results that went against us.

## Run the research stack

You need a C/C++ toolchain and Python. Java-game checks need a JDK. Training runs on Linux with CUDA.

```sh
make fetch            # pinned upstream dependencies and game resources
make venv             # research Python environment
make -C engine test   # native engine tests
make gate             # full local validation
```

To watch a policy in the Java game, start with the [bridge guide](bridge/README.md) and the [local viewing notes](RUNNING_LOCALLY.md). The [GPU runbook](RUNNING_ON_GPU.md#the-pre-flight) explains how training runs are pinned, launched, collected and judged.

## Repository

| Path | Contents |
| --- | --- |
| [`engine/`](engine/) | C combat engine, policy inference, scripted bots, search and tests |
| [`env/ocean/fice/`](env/ocean/fice/) | PufferLib environment wrapper |
| [`bridge/`](bridge/README.md) | Runs our agent inside the Java game |
| [`tools/`](tools/) | Build, training, evaluation and analysis tools |
| [`sweeps/`](sweeps/) | Experiment configurations and source pins |
| [`eval/`](eval/README.md) | Evaluation infrastructure and research records |
| [`fixtures/`](fixtures/README.md) | Reference trajectories from the Java game |
| [JOURNEY.md](JOURNEY.md) | The story, in order |
| [FINDINGS.md](FINDINGS.md) | Every measurement and verdict |

## Acknowledgements

Built on [FightingICE](https://github.com/TeamFightingICE/FightingICE) from the Intelligent Computer Entertainment Lab at Ritsumeikan University, and on [PufferLib](https://github.com/PufferAI/PufferLib). The environments use [Prime Intellect](https://www.primeintellect.ai/) infrastructure and the [Verifiers](https://github.com/PrimeIntellect-ai/verifiers) library. BlackMamba and the other competition agents belong to their authors. We evaluated against them and do not redistribute them.
