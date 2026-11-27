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
  <em>Our agent (P1) vs. BlackMamba (P2) in the official FightingICE Java game, running in real time: the three match-ending rounds.<br />
  <a href="docs/assets/oice-vs-blackmamba-highlights.mp4">All-round highlights (MP4)</a> · <a href="docs/assets/oice-vs-blackmamba-full.mp4">Three full games, unedited (MP4)</a> · <a href="docs/FIGHT_DEMO.md">How they were chosen and recorded</a></em>
</p>

---

[FightingICE](https://github.com/TeamFightingICE/FightingICE) is a 2D fighting game used for the IEEE Conference on Games AI competition. Each match runs three 60-second rounds at 60 FPS, with 400 HP per round. Every agent receives game state **14 frames late** (nearly a quarter of a second), so it must act on where the opponent *was*, not where they are. BlackMamba won the 2021 competition and beat every agent we built until this one.

Because the official Java game is too slow for billions of training steps, we rewrote its combat engine in C, trained a single small neural network from scratch with self-play in [PufferLib](https://github.com/PufferAI/PufferLib), and evaluated it back inside the real Java game. At play time it acts from the delayed game state alone, with no look-ahead search and no hand-written rules, and it never met BlackMamba during training.

| Opponent | Side | Mode | Games | Won | HP margin per game [95% CI] |
| --- | :---: | --- | ---: | ---: | ---: |
| **BlackMamba** (2021 #1) | P1 | real time | 400 | **88%** | **+387** [+361, +413] |
| **BlackMamba** (2021 #1) | P1 | input-synced | 400 | **91%** | **+409** [+384, +434] |
| **BlackMamba** (2021 #1) | P2 | real time | 400 | **87%** | **+354** [+330, +378] |
| **BlackMamba** (2021 #1) | P2 | input-synced | 400 | **87%** | **+353** [+326, +379] |
| Eight other competition bots (2018–2021) | P1 | real time | 800 | **100%** | +1,002 to +1,130 per bot |
| Eight other competition bots (2018–2021) | P2 | real time | 800 | **100%** | +1,013 to +1,116 per bot |

- **HP margin:** HP dealt minus HP taken, summed over a game's three rounds (maximum ±1,200 HP; +387 is roughly a full health bar ahead per match). A game is won by taking two rounds.
- **Real time vs. input-synced:** In real time (the official competition setting), the game runs at 60 FPS and never waits for either agent. In input-synced mode, it waits for both agents each frame.
- **Baseline comparison:** Our previous best agent lost to BlackMamba by **−99** [−139, −59] HP per game over 400 input-synced games.
- **Pre-registered evaluation:** All evaluation games, seeds, and pass criteria were committed in git before running a single match.

For the full story (dead ends included), see the chronological research log in [JOURNEY.md](JOURNEY.md). Every measurement and experimental record lives in [FINDINGS.md](FINDINGS.md).

## Try it yourself

We packaged the C simulator, a suite of fixed opponents from this project, our scoring, and an HTML replay viewer as two environments on the [Prime Intellect Environments Hub](https://app.primeintellect.ai/dashboard/environments), built on [Verifiers](https://github.com/PrimeIntellect-ai/verifiers):

| Hub | Environment | Question | Task |
| --- | --- | --- | --- |
| <a href="https://app.primeintellect.ai/dashboard/environments/thehon/oice-env"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/prime-intellect-dark.svg" /><img src="docs/assets/prime-intellect-light.svg" alt="Prime Intellect" height="14" /></picture></a> | [**oice-env**](https://app.primeintellect.ai/dashboard/environments/thehon/oice-env) | Can a coding agent write a fighter? | Write a Python controller, test it against fixed opponents, and submit one |
| <a href="https://app.primeintellect.ai/dashboard/environments/thehon/oice-rl-training"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/prime-intellect-dark.svg" /><img src="docs/assets/prime-intellect-light.svg" alt="Prime Intellect" height="14" /></picture></a> | [**oice-rl-training**](https://app.primeintellect.ai/dashboard/environments/thehon/oice-rl-training) | Can a coding agent train a fighter? | Write the training code, train under a fixed compute budget, and submit a policy |

```sh
prime env install thehon/oice-env@0.1.0rc16 --prerelease
prime env install thehon/oice-rl-training@0.1.0rc10 --prerelease
```

Opponent weights come from the [`oice-env-weights-v1`](https://github.com/thehon/oice-public/releases/tag/oice-env-weights-v1) release and character data comes from FightingICE v7.1; the [oice-env page](https://app.primeintellect.ai/dashboard/environments/thehon/oice-env) lists the setup commands.

You can also use `oice-env` directly as a standalone RL environment. `FightingEnv` (and the batched `VecFightingEnv`) expose `reset` and `step` with 14-frame delayed observations, legal-action masks, and HP-difference rewards. Its strongest built-in opponent, `policy-s58`, is the agent in the video above.

```python
from oice_env import FightingEnv

env = FightingEnv("policy-s58", rounds=1, round_frames=3600)
try:
    observation, info = env.reset(seed=123)
    # Feed observations to your policy and call env.step(action).
finally:
    env.close()
```

Note: we don't redistribute third-party competition bots (including BlackMamba), so scores in these environments aren't directly comparable to the benchmark table above.

## How it fits together

<p align="center"><img src="docs/assets/oice-overview.svg" alt="System map: the FightingICE Java game, our C simulator and PufferLib training, with numbered arrows from the game's rules to the BlackMamba audit and the Prime Intellect environments" width="900" /></p>

The diagram traces the pipeline from the official Java game to GPU training and back:

- **C combat simulator ([`engine/`](engine/)):** Reimplements FightingICE 7.1's combat physics fast enough for large-scale RL, checked frame-for-frame against recorded Java matches in [`fixtures/`](fixtures/README.md) *(steps 1–2)*.
- **Parallel RL training ([`env/ocean/fice/`](env/ocean/fice/)):** Wraps the C engine as a PufferLib environment running thousands of delayed games in parallel, alongside imitation clones of six competition bots learned from 3,500 recorded Java games *(steps 3–4)*.
- **Real-time Java bridge ([`bridge/`](bridge/README.md)):** Exports the trained weights to a small file, runs inference in C on a single CPU core, and plays inside the official Java game for the held-out BlackMamba evaluation *(steps 5–7)*.
- **Public benchmarks:** Packages the same simulator and trained policies into the two Prime Intellect environments above *(step 8)*.

## How it was trained

<p align="center">
  <a href="docs/assets/oice-training.mp4"><img src="docs/assets/oice-training.gif" alt="Animated overview of training: the Java game, the C engine, PufferLib's 3,840 parallel games, the league of opponents, league generations, and the result against BlackMamba" width="800" /></a>
</p>

<table>
  <tr>
    <td width="33%" valign="top"><img src="docs/assets/training/step-1.png" alt="Step 1: The real game" /><br /><sub><b>1 · The real game.</b> Every agent sees the fight 14 frames late.</sub></td>
    <td width="33%" valign="top"><img src="docs/assets/training/step-2.png" alt="Step 2: Rewritten in C" /><br /><sub><b>2 · Rewritten in C.</b> Same rules, over a million frames a second.</sub></td>
    <td width="33%" valign="top"><img src="docs/assets/training/step-3.png" alt="Step 3: 3,840 games at once" /><br /><sub><b>3 · 3,840 games at once.</b> PufferLib's GPU PPO trainer.</sub></td>
  </tr>
  <tr>
    <td width="33%" valign="top"><img src="docs/assets/training/step-4.png" alt="Step 4: Who it fights" /><br /><sub><b>4 · Who it fights.</b> Itself, its past, and a league of 15.</sub></td>
    <td width="33%" valign="top"><img src="docs/assets/training/step-5.png" alt="Step 5: League generations" /><br /><sub><b>5 · League generations.</b> Generation 1 stayed best and shipped.</sub></td>
    <td width="33%" valign="top"><img src="docs/assets/training/step-6.png" alt="Step 6: Back in the real game" /><br /><sub><b>6 · Back in the real game.</b> +387 HP a game against BlackMamba.</sub></td>
  </tr>
</table>

<p align="center"><img src="docs/assets/ship-recipe.svg" alt="How the agent was trained: its opponent mix, its league, and four league generations, of which the first is released" width="900" /></p>

**Observation, actions, and network**
- **Input:** 752 features per decision: both fighters' positions, states, HP, energy, and projectiles, plus the agent's own recent actions and a few older snapshots. All game state is 14 frames old; the only live input is whether our fighter can act right now.
- **Output:** One of 46 moves, sampled whenever the fighter can accept a new command. No search at play time.
- **Model:** A 4-block, 512-unit residual MLP that takes about 1 ms per decision on a single CPU core.

**Training setup and what mattered**
- **Algorithm:** PPO with the Muon optimiser across 3,840 parallel games for 1.5 billion steps from scratch, rewarded purely on HP difference.
- **Opponent mix:** Each game samples from the agent's current self (25%), a growing pool of its own past snapshots weighted toward ones it loses to (37.5%), and a fixed 15-opponent league (37.5%): a prior plain-network champion, four style-specific exploiters (standard, defensive, aggressive, and zoning, each trained for 300M steps only to beat it), six competition-bot clones, and four scripted bots.
- **Keeping play varied:** An entropy coefficient of `0.02` was critical. Lower values collapsed the policy to near-fixed play within 65M steps.
- **Handling the 14-frame delay:** During training only, the critic sees the true, undelayed game state, and an auxiliary head predicts what the opponent is doing right now.

**Why Generation 1?** Following [PSRO](https://arxiv.org/abs/1711.00832), we ran four generations of league training: after each champion, we trained fresh exploiters against it and trained new champion seeds from scratch against the expanded league. Surprisingly, Generations 2–4 all lost head-to-head to Generation 1 (by 160–283 HP), so Generation 1 is the agent we release, and any future candidate has to beat the incumbent directly.

<details>
<summary><strong>Where the ideas came from (9 papers)</strong></summary>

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

</details>

## How we kept ourselves honest

- **BlackMamba stayed strictly held out.** Never a training opponent and never a selection metric. Each candidate gets a single pre-registered evaluation with games, seeds, and verdicts committed in advance.
- **Real time was measured on an idle machine.** Any batch in which our agent was late on more than 0.5% of frames didn't count (our final runs had 0.0% late frames).
- **Negative results are kept alongside wins.** [FINDINGS.md](FINDINGS.md) records every checkpoint, seed, game count, and scorer, including the many experiments that went against us.

## Run the research stack

Prerequisites: a C/C++ toolchain and Python (plus a JDK for Java-game checks, and Linux + CUDA for training).

```sh
make fetch            # fetch pinned upstream dependencies and game resources
make venv             # create the research Python environment
make -C engine test   # run native C engine tests
make gate             # run the full local validation suite (long)
```

- **Watch a policy play in the Java game:** start with the [bridge guide](bridge/README.md) and the [local viewing notes](RUNNING_LOCALLY.md).
- **Train on GPUs:** see the [GPU runbook](RUNNING_ON_GPU.md#the-pre-flight) for how training runs are pinned, launched, collected, and judged.

## Repository

| Path | Contents |
| --- | --- |
| [`engine/`](engine/) | C combat engine, policy inference, scripted bots, search, and tests |
| [`env/ocean/fice/`](env/ocean/fice/) | PufferLib environment wrapper |
| [`bridge/`](bridge/README.md) | Runs our agent inside the official Java game |
| [`tools/`](tools/) | Build, training, evaluation, and analysis tools |
| [`sweeps/`](sweeps/) | Experiment configurations and source pins |
| [`eval/`](eval/README.md) | Evaluation code and pre-registered audit records |
| [`fixtures/`](fixtures/README.md) | Reference trajectories recorded from the Java game |
| [JOURNEY.md](JOURNEY.md) | Chronological research log, dead ends included |
| [FINDINGS.md](FINDINGS.md) | Full experimental record, numbers, and verdicts |

## Acknowledgements

Built on [FightingICE](https://github.com/TeamFightingICE/FightingICE) from the Intelligent Computer Entertainment Lab at Ritsumeikan University and on [PufferLib](https://github.com/PufferAI/PufferLib). The environments run on [Prime Intellect](https://www.primeintellect.ai/) infrastructure with the [Verifiers](https://github.com/PrimeIntellect-ai/verifiers) library. BlackMamba and the other competition agents belong to their authors; we evaluated against them and do not redistribute them.

## License

MIT. See [LICENSE](LICENSE).
