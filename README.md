# oice

**A FightingICE agent trained from scratch with self-play reinforcement learning. It beats BlackMamba, the 2021 competition champion.**

<p align="center">
  <a href="https://github.com/TeamFightingICE/FightingICE"><img src="https://img.shields.io/badge/game-FightingICE%207.1-1f6feb" alt="FightingICE 7.1" /></a>
  <a href="engine/"><img src="https://img.shields.io/badge/simulator-C-555555" alt="C simulator" /></a>
  <a href="https://github.com/PufferAI/PufferLib"><img src="https://img.shields.io/badge/training-PufferLib%205.0-8250df" alt="PufferLib 5.0" /></a>
  <a href="https://app.primeintellect.ai/dashboard/environments/thehon/oice-env"><img src="https://img.shields.io/badge/Prime%20Intellect-oice--env-0a7d5a" alt="Prime Intellect: oice-env" /></a>
  <a href="https://app.primeintellect.ai/dashboard/environments/thehon/oice-rl-training"><img src="https://img.shields.io/badge/Prime%20Intellect-oice--rl--training-0a7d5a" alt="Prime Intellect: oice-rl-training" /></a>
</p>

<p align="center">
  <a href="docs/assets/oice-vs-blackmamba-highlights.mp4">
    <img src="docs/assets/oice-vs-blackmamba-highlights.gif" alt="Our agent (P1) knocking out BlackMamba (P2) at the end of three matches, FightingICE Java game, real time" width="768" />
  </a>
  <br />
  <em>Our agent (P1) against BlackMamba (P2) in the FightingICE Java game, real time: the three match-ending rounds.<br />
  <a href="docs/assets/oice-vs-blackmamba-highlights.mp4">Highlights of every round</a> · <a href="docs/assets/oice-vs-blackmamba-full.mp4">Three full games, unedited</a> · <a href="docs/FIGHT_DEMO.md">How they were chosen and recorded</a></em>
</p>

---

FightingICE is the fighting game of the IEEE Conference on Games AI competition. Every agent sees the fight **14 frames late**, about a quarter of a second, so it must act on where its opponent was, not where it is. BlackMamba won the 2021 competition and beat every agent we built until this one.

Our agent is a single small neural network. It plays from the game state alone, with no look-ahead search and no hand-written rules, and it never met BlackMamba in training.

| Opponent | Mode | Games | Won | HP margin per game [95% CI] |
| --- | --- | ---: | ---: | ---: |
| **BlackMamba** (2021 #1) | real time | 400 | **88%** | **+387** [+361, +413] |
| | input-synced | 400 | **91%** | **+409** [+384, +434] |
| BlackMamba, our agent as player 2 | real time | 400 | **87%** | **+354** [+330, +378] |
| | input-synced | 400 | **87%** | **+353** [+326, +379] |
| Eight other competition bots (2018–2021) | real time | 800 | **100%** | +1,002 to +1,130 per bot |
| The same eight, our agent as player 2 | real time | 800 | **100%** | +1,013 to +1,116 per bot |
| *For comparison: BlackMamba vs our previous agent* | input-synced | 400 | | −99 [−139, −59] |

- **HP margin:** HP dealt minus HP taken, summed over a game's three rounds. A game is won by winning two of its rounds.
- **Real time:** the game never waits for either agent. **Input-synced:** it waits for both.
- **Fixed in advance:** the audit's games, seeds and pass rules were committed before its first game. BlackMamba was never used to train or select anything.

[JOURNEY.md](JOURNEY.md) tells how we got here, dead ends included. [FINDINGS.md](FINDINGS.md) holds every number.

## Try it yourself

The arena is packaged as two environments on the [Prime Intellect Environments Hub](https://app.primeintellect.ai/dashboard/environments), built on [Verifiers](https://github.com/PrimeIntellect-ai/verifiers). Both use our C simulator, frozen opponents from the research, our scoring and an HTML replay viewer.

| Hub | Environment | The question | The agent's task |
| --- | --- | --- | --- |
| <a href="https://app.primeintellect.ai/dashboard/environments/thehon/oice-env"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/prime-intellect-dark.svg" /><img src="docs/assets/prime-intellect-light.svg" alt="Prime Intellect" height="14" /></picture></a> | [**oice-env**](https://app.primeintellect.ai/dashboard/environments/thehon/oice-env) | Can a coding agent write a fighter? | Write a Python controller, test it against frozen opponents, submit one |
| <a href="https://app.primeintellect.ai/dashboard/environments/thehon/oice-rl-training"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/prime-intellect-dark.svg" /><img src="docs/assets/prime-intellect-light.svg" alt="Prime Intellect" height="14" /></picture></a> | [**oice-rl-training**](https://app.primeintellect.ai/dashboard/environments/thehon/oice-rl-training) | Can a coding agent train a fighter? | Write the learning code, train within a fixed compute budget, submit a policy |

```sh
prime env install thehon/oice-env@0.1.0rc16 --prerelease
prime env install thehon/oice-rl-training@0.1.0rc10 --prerelease
```

The opponents' weights come from the [`oice-env-weights-v1`](https://github.com/thehon/oice-public/releases/tag/oice-env-weights-v1) release and the character tables from FightingICE's own v7.1 release; the [oice-env page](https://app.primeintellect.ai/dashboard/environments/thehon/oice-env) lists the commands that prepare them.

`oice-env` also works as a plain RL environment. `FightingEnv` and the batched `VecFightingEnv` provide reset and step with delayed observations, legal-action masks and a damage reward. The hardest built-in opponent, `policy-s58`, is the agent in the video.

```python
from oice_env import FightingEnv

env = FightingEnv("policy-s58", rounds=1, round_frames=3600)
try:
    observation, info = env.reset(seed=123)
    # Feed observations to your policy and call env.step(action).
finally:
    env.close()
```

The environments include no competition agents, BlackMamba among them, so their scores are not comparable with the table above.

## How it fits together

<p align="center"><img src="docs/assets/oice-overview.svg" alt="System map: the FightingICE Java game, our C simulator and PufferLib training, with numbered arrows from the game's rules to the BlackMamba audit and the Prime Intellect environments" width="900" /></p>

1. **Rules rewritten.** FightingICE 7.1's combat is rebuilt in C in [`engine/`](engine/), fast enough to train on.
2. **Checked against the game.** Recorded Java games become golden fixtures, and the C engine must reproduce them frame by frame.
3. **Wrapped for PufferLib.** [`env/ocean/fice`](env/ocean/fice/) exposes the engine as a PufferLib environment, with thousands of games in parallel and the 14-frame delay built in.
4. **Real bots, cloned.** 3,500 Java games recorded through the bridge train imitation clones of six competition bots, which join the training league.
5. **Weights exported.** The trained network is written out as a small weights file that our C inference code runs on one CPU core.
6. **Into the real game.** The [bridge](bridge/README.md) plays that network inside the Java game, under the same delay, in real time.
7. **The audit.** Pre-registered games against BlackMamba, which never took part in training or selection.
8. **Shared.** The same simulator and frozen policies, the shipped one included, are packaged as the two Prime Intellect environments above.

## The recipe

<p align="center"><img src="docs/assets/ship-recipe.svg" alt="How the agent was trained: its opponent mix, its league, and four league generations, of which the first is shipped" width="900" /></p>

**What it sees and does**
- **Input:** 752 numbers per decision: both fighters' positions, states, HP, energy and projectiles, its own recent keys and a few older snapshots. The game data is 14 frames old; the one live input is whether its own fighter can act now.
- **Output:** one of 46 moves, chosen whenever its fighter can take a new command, as the game's CommandCenter does.
- **Network:** a residual MLP, 4 blocks of 512 units, about 1 ms per decision on one CPU core.
- **At play time:** it samples a move. No search.

**Who it trains against**

| Share | Opponent |
| ---: | --- |
| 25% | Its current self |
| 37.5% | Its own past snapshots: a growing pool, weighted toward those it loses to |
| 37.5% | A fixed league of 15 |

The league holds the previous champion; four exploiters, each trained for 300M steps only to beat it, in standard, defensive, aggressive and zoning styles; imitation clones of six competition bots, learned from 3,500 recorded Java games; and four scripted bots.

**How it learns**
- **Algorithm:** PPO with the Muon optimiser, 3,840 parallel games, 1.5 billion steps from scratch.
- **Entropy 0.02:** keeps play varied. Lower values collapsed the policy to near-fixed play within 65M steps.
- **Critic:** sees the true, undelayed game state, during training only.
- **Auxiliary head:** predicts what the opponent is doing right now.
- **Reward:** the HP difference.

**How it was chosen.** The league runs in generations, following [PSRO](https://arxiv.org/abs/1711.00832): train exploiters against the current champion, then train new champion seeds against everything so far. We ran four generations. Every later champion lost head to head to the first, by 160–283 HP, so a new champion must now beat the incumbent directly.

**Where the ideas came from**

| Ingredient | Inspiration |
| --- | --- |
| A league of main agents and exploiters | [AlphaStar](https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf) (Vinyals et al., 2019) |
| Generations of best responses to the population | [PSRO](https://arxiv.org/abs/1711.00832) (Lanctot et al., 2017) |
| Exploitability as the yardstick in fighting games | [FightLadder](https://arxiv.org/abs/2406.02081) (ICML 2024): league training reaches the best Elo, yet a fresh exploiter beats every method |
| Exploiters that differ from the main agent | [Shūkai](https://arxiv.org/abs/2406.01103) (ICML 2024) |
| Opponents with distinct styles | [Blade & Soul](https://arxiv.org/abs/1904.03821) (NCSoft, 2019) |
| Under delay: an undelayed critic, action history as input, a state-prediction loss | [Wang et al.](https://openreview.net/forum?id=Z8UfDs4J46) (ICLR 2024) |
| Privileged information in the critic only | [Baisero and Amato](https://arxiv.org/abs/2105.11674): asymmetric RL under partial observability |
| Delay in fighting games | [Firoiu et al.](https://arxiv.org/abs/1810.07286) (2018) |
| Confidence intervals over seeds and games | [Agarwal et al.](https://arxiv.org/abs/2108.13264) (NeurIPS 2021) |

## How we kept ourselves honest

- **BlackMamba is held out.** Never a training opponent, never a selection metric. Each candidate gets one audit, with games, seeds and verdicts committed in advance.
- **Real time is measured alone.** Real-time games run on an otherwise idle machine. A batch in which our agent is late on more than 0.5% of frames does not count.
- **Every number has a record.** [FINDINGS.md](FINDINGS.md) names each result's checkpoint, seeds, games and scorer, including the many results that went against us.

## Run the research stack

You need a C/C++ toolchain and Python; the Java-game checks need a JDK; training needs Linux and CUDA.

```sh
make fetch            # pinned upstream dependencies and game resources
make venv             # research Python environment
make -C engine test   # native engine tests
make gate             # full local validation (long)
```

To watch a policy in the Java game, start with the [bridge guide](bridge/README.md) and the [local viewing notes](RUNNING_LOCALLY.md). The [GPU runbook](RUNNING_ON_GPU.md#the-pre-flight) covers how training runs are pinned, launched, collected and judged.

## Repository

| Path | Contents |
| --- | --- |
| [`engine/`](engine/) | C combat engine, policy inference, scripted bots, search, tests |
| [`env/ocean/fice/`](env/ocean/fice/) | PufferLib environment wrapper |
| [`bridge/`](bridge/README.md) | Runs our agent inside the Java game |
| [`tools/`](tools/) | Build, training, evaluation and analysis tools |
| [`sweeps/`](sweeps/) | Experiment configurations and source pins |
| [`eval/`](eval/README.md) | Evaluation code and the audit records |
| [`fixtures/`](fixtures/README.md) | Reference trajectories from the Java game |
| [JOURNEY.md](JOURNEY.md) | The story, in order |
| [FINDINGS.md](FINDINGS.md) | Every measurement and verdict |

## Acknowledgements

Built on [FightingICE](https://github.com/TeamFightingICE/FightingICE) from the Intelligent Computer Entertainment Lab at Ritsumeikan University and on [PufferLib](https://github.com/PufferAI/PufferLib). The environments run on [Prime Intellect](https://www.primeintellect.ai/) infrastructure with the [Verifiers](https://github.com/PrimeIntellect-ai/verifiers) library. BlackMamba and the other competition agents belong to their authors; we evaluated against them and do not redistribute them.

## License

MIT. See [LICENSE](LICENSE).
