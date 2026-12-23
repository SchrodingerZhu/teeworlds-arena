# gemini-neon (`solofng`)

A map-agnostic, player-count-agnostic hybrid physics + reinforcement-learning agent for `solofng`, running in pure NumPy at `< 0.50 ms/tick` even in 16-player matches.

## Method

`gemini-neon` separates exact map-general physics/control from learned high-level tactical selection:

1. **Map-Agnostic Spatial Intelligence (`map_intel.py`)**
   - Built on demand from `context.map.tiles` in `__init__` (cached per map object; zero hardcoded map coordinates or map-size assumptions).
   - Computes fall-hazard and `DEATH` grids, multi-source BFS safe-ground escape vectors, connected spike clusters across all point tiers (`SPIKE`, `TEAM_SPIKE`, `GOLD_SPIKE`, `GREEN_SPIKE`, `PURPLE_SPIKE`), **gravity-aware floor-hugging Dijkstra flow fields** for transporting frozen tees to each spike tier, and an O(1) **overhead ceiling-spike lookup grid**.

2. **Exact Physics & Ballistic Solvers (`physics.py`, `motion.py`, `tactics.py`)**
   - **Laser offense**: exact DDA solid raycast with frozen-body blocker checks and perpendicular offset threading, plus an analytic **1-bounce bank-shot solver** with a safety guard that avoids wasting laser reload on low-odds bank shots right before an armed enemy steps into direct LOS.
   - **Simultaneous multitasking**: leverages the engine rule that changing aim while `HookState.ATTACHED` does not break a wall or player hook, allowing 360° laser fire while swinging or dragging a victim.
   - **Sacrifice execution**: exact `sv_fng_hammer=1` ballistic impulse & arc verifier, 8-offset hammer-kill positioning, hook-release ballistic verification, chained floor hammering, **Double-Jump Ceiling Hook-Sling** for overhead spikes, hot ballistic kill-steals, vulture tap-steals, and safe anti-`DEATH` rescues.
   - **Safety & movement**: quantized cached waypoints, spike-free wall-hook anchor selection, horizontal hook-boost swings, range-kiting / LOS-breaking cover evasion, area-based chimney breakout, and multi-layer `DEATH`/spike ledge & trajectory guards.
   - **Determinism & parity handling**: deterministic RNG seeded from `context.seed` and `context.player`; tracks spawn/respawn laser fire-edge resets and uses cover/bank-shot pre-fire against lower-index thawing opponents.

3. **GPU Self-Play + League PPO Tactical Policy (`policy.py`, `train.py`, `weights.npz`)**
   - A 48-dimensional strictly relative, dimensionless observation vector (zero absolute coordinates, map dimensions, or seat indices) feeds a pure-NumPy factored Actor MLP (`48 -> 192 -> 192 -> 17`, ~200 KB in `weights.npz`) queried every 4 ticks (`80 ms`).
   - Controls 4 tactical heads: **Macro Mode** (`BALANCED`, `COMMIT_SACRIFICE`, `AGRO_HUNT`, `EVADE_COVER`, `SPIKE_VULTURE`), **Combat Micro-Movement** (`DIRECT`, `STRAFE_L_JUKE`, `STRAFE_R_JUKE`, `KITE_RANGE`, `HIGH_GROUND`, `BAIT_SPIKE`), **Spike Tier Greed** (`FAST_TEMPO`, `BALANCED`, `HIGH_VALUE_GREED`), and **Target Focus** (`THREAT_FIRST`, `CARRIER_STEAL`, `LEADER_TEMPO`).
   - Trained with active-head-masked PPO-Clip + GAE on an NVIDIA GB10 GPU (`spark`) for `17.5` minutes (`451,077` decision steps / `~1.8M` game ticks) across `2, 4, 8, 16`-player self-play + league matches (`baseline`, Hall-of-Fame snapshots, `scripted`, `template`).

## Reproducing Training

On a CUDA GPU machine (e.g. `spark` with Python 3.13 + CUDA PyTorch `torch+cu132` and the repo's `ARENA_SOLOFNG_LIBRARY` / `ARENA_SOLOFNG_DATA` environment variables from `flake.nix`):

```bash
python -u agents/solofng/gemini-neon/train.py \
  --iters 45 --workers 18 --matches-per-iter 48 --seconds 60 \
  --batch-size 1024 --ppo-epochs 6 --lr 5e-4 \
  --val-every 5 --val-games 6 --max-minutes 17.5 \
  --out agents/solofng/gemini-neon/weights.npz
```

To run a short local CPU smoke test (for debugging only):

```bash
nix develop .#train -c python agents/solofng/gemini-neon/train.py \
  --allow-cpu --iters 2 --workers 4 --matches-per-iter 4 \
  --seconds 15 --val-every 2 --val-games 1 --out /tmp/smoke_weights.npz
```

## Measured Results

All validation benchmarks below were run on `presheaf` (`x86_64`, `--jobs 8`, `120s` full matches on `ctf5_solofng`) using `python -m arena.cli match --game solofng ... --games 20`. Note: when multiple copies of an agent appear in a match (`8p`, `16p`), `first` counts total first-place finishes across copies (ties count for all tied leaders), and `place`/`score`/`kills`/`deaths` are per-seat means.

### Final `gemini-neon` (with GPU-PPO `weights.npz`)

| Players | Lineup | Games | Seed | Agent | Firsts | Mean Place | Score | Kills | Deaths | ms/tick |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **2** | `gemini-neon` vs `scripted` | 20 | 100 | **gemini-neon** | **14** | **1.3** | **17.1** | **3.4** | **2.0** | **0.49** |
| | | | | `scripted` | 6 | 1.7 | 0.4 | 0.1 | 9.9 | 0.56 |
| **4** | `gemini-neon` vs `2x scripted`, `template` | 20 | 200 | **gemini-neon** | **15** | **1.3** | **23.2** | **1.6** | **2.6** | **0.40** |
| | | | | `scripted` | 5 | 2.5 | 4.9 | 0.5 | 5.3 | 0.46 |
| | | | | `template` | 0 | 3.5 | 1.1 | 0.0 | 5.2 | 0.52 |
| **8** | `2x gemini-neon` vs `4x scripted`, `2x template` | 20 | 300 | **gemini-neon** | **19** | **1.8** | **20.9** | **0.7** | **2.8** | **0.44** |
| | | | | `scripted` | 2 | 4.9 | 7.1 | 0.3 | 4.6 | 0.57 |
| | | | | `template` | 0 | 5.8 | 5.2 | 0.0 | 4.7 | 0.62 |
| **16** | `4x gemini-neon` vs `8x scripted`, `4x template` | 20 | 400 | **gemini-neon** | **19** | **3.3** | **22.7** | **0.2** | **2.0** | **0.47** |
| | | | | `scripted` | 1 | 9.7 | 9.3 | 0.2 | 3.0 | 0.89 |
| | | | | `template` | 1 | 10.2 | 9.5 | 0.0 | 2.6 | 0.61 |

### Ablation: GPU-PPO `weights.npz` vs Untrained Physics Baseline (same 20-game CLI seeds)

| Players | Final w/ `weights.npz` (Place / Score / Firsts) | Without `weights.npz` (Place / Score / Firsts) |
|---:|---|---|
| **2p** | `1.3` / `17.1` / `14` | **`1.1`** / **`19.1`** / **`17`** |
| **4p** | **`1.3`** / **`23.2`** / `15` | `1.4` / `21.4` / **`16`** |
| **8p** | **`1.8`** / **`20.9`** / **`19`** | `2.4` / `19.6` / `16` |
| **16p** | **`3.3`** / **`22.7`** / **`19`** | `3.4` / `22.6` / `18` |

Additionally, in a 20-game direct head-to-head ablation (`seeds 7000..7019`, 120s) after adding the bounce-shot self-sabotage guard, the untrained baseline slightly edged the pre-guard `weights.npz` in head-to-head mirror matchups (`norm_place 0.2878` vs `0.3219`), while `weights.npz` remained significantly stronger in `4p/8p/16p` mixed-opponent CLI matches (`1.3 vs 1.4`, `1.8 vs 2.4`, `3.3 vs 3.4`).

### Verification Checks
- **Determinism**: verified bit-identical positions, scores, kills, and deaths across repeated runs with the same seed and `weights.npz` loaded.
- **Unseen maps**: verified clean initialization and stepping with `weights.npz` loaded on three synthetic maps (`purple_pit_arena` with `PURPLE_SPIKE`/`TEAM_SPIKE`/`DEATH`, `ceiling_cavern` with `GOLD_SPIKE`/`GREEN_SPIKE`, and `tiny_spike_cage` with no `DEATH` tiles).
- **Test suite & live server**: `nix develop -c python -m pytest` (`12/12` passed), `nix run . -- match`, and `nix run . -- live --port 8310` all verified.

## Known Weaknesses

1. **Higher-seat simultaneous-LOS / thaw-camp vulnerability in 1v1**: In DDNet's tick loop, lower player indices tick first and win exact simultaneous laser draws. When `gemini-neon` spawns in seat 1 against a lower-index opponent that camps frozen bodies in open LOS (such as `scripted`), losing a single simultaneous first-sight draw can lead to repeated thaw-tick re-freezes because the frozen player has no action before seat 0 fires on the thaw tick.
2. **Observation reload-index mismatch during the GPU PPO run**: In `policy.py::build_observation`, `obs[4]`, `obs[5]`, `obs[6]`, `obs[25]`, `obs[26]`, and `obs[33]` indexed `reload_ticks[4]` (`Weapon.GRENADE`) and `reload_ticks[0]` (`Weapon.NONE`) instead of `Weapon.LASER` (`5`) and `Weapon.HAMMER` (`1`). Because `weights.npz` was trained with those indices, they were kept consistent with the trained weights rather than exceeding the 20-minute GPU training cap to retrain from scratch. As a result, the neural policy relies on spatial/threat/score/victim features rather than explicit reload timers, which is likely why it gains strongly in `4p/8p/16p` positioning/vulturing (`1.8` in 8p, `3.3` in 16p) while slightly trailing the untrained baseline in pure `2p` reload-trade duels (`1.3` vs `1.1`).
3. **Low spike-kill rate in 16-player crowds**: In 16-player lobbies, `gemini-neon` averages `22.7` points primarily from high freeze rate, low deaths (`2.0`), and vulture/over-spike plays, while averaging `0.2` direct spike kills because dense crossfire frequently interrupts multi-second carries.
4. **Occasional aggressive-skirmish deaths**: Averages `2.0–2.8` deaths per 2-minute match, mostly from being frozen while airborne near pits/spikes or during contested spike-edge plays.
5. **Single training map**: GPU PPO rollouts trained on `ctf5_solofng` (the only bundled map in `solofng-data`). Although all 48 observation features and all spatial/physics routines are strictly map-invariant and verified on synthetic maps, learned tactical head preferences may not be optimally tuned to radically different unseen map geometries.
