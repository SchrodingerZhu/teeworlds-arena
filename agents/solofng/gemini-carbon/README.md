# gemini-carbon (SoloFNG)

`gemini-carbon` is a hybrid **map-agnostic physics search + GPU-PPO neural tactical agent** for SoloFNG. At inference time it uses only Python and NumPy (`< 0.75 ms/tick` across 2 to 16 players) and makes no assumptions about player index, lobby size, or map geometry.

## Method

1. **Map-Agnostic Topology & Trap Analysis (`topology.py`)**
   - At match initialization (~9 ms), scans `context.map.tiles` into flat `bytes` lookup tables (`SOLID`, `UNHOOKABLE`, `DEATH`, and `SPIKE_POINTS` values).
   - Computes a bottom-up 45-degree fall-cone + air-jump + upper-`SOLID`-hook reachability pass to identify true point-of-no-return void/abyss traps (such as `UNHOOKABLE` shafts above `DEATH` tiles) on any map.
   - Scores every exposed spike face by point value, cluster width, approach orientation (floor/pit, wall, ceiling), and approach-side void risk, with an `O(1)` tile-keyed cache for victim-to-spike path lookups.

2. **Inlined DDNet Ballistic Forward Simulation (`physics.py`)**
   - Simulates exact DDNet SoloFNG movement (`gravity = 0.5`, horizontal ground/air friction `0.5 / 0.95`, `28x28` wall collisions, `sv_fng_hammer` `3.2x / 1.2x` impulse scaling, and `PlayerHooking` recoil).
   - **Exact Ballistic Hook Release & Vulture Stealing**: Releases `hook` immediately once a victim's current velocity is guaranteed to hit spikes with `last_touched_by == me`, and intercepts opponents' in-flight victims with a led hook tap or hammer hit right before spike contact.
   - **5-Angle Steered Hammer Search**: Evaluates 5 aim angles along the 21-unit hammer origin circle around the tee to curve knockback trajectories over lips and into floor, wall, or ceiling spikes while vetoing swings that drop frozen victims into `0`-point `DEATH` tiles.
   - **Stalled-Drag Leapfrog Transition**: Detects when front-hooking stalls at a pit lip or closed wall spike and transitions to jumping behind the victim for a hammer finish.
   - **20-Tick Ballistic Self-Safety Shield**: Simulates our own tee forward 20–22 ticks (including chasm drop-to-death checks and ceiling-spike clearance) and overrides unsafe steering with braking, edge-triggered air-jumps, hook release, or `Tile.SOLID` rescue grapples.

3. **3-Ray Hitscan Laser Combat & GPU Clipped-PPO Tactical Policy (`agent.py`, `train.py`)**
   - **Laser Combat**: Uses center + `±20`-unit perpendicular shoulder rays to clip exposed hitboxes around corners and past frozen players (which otherwise absorb laser shots for 0 points), fires off-angle while keeping an `ATTACHED` hook on a dragged victim, pre-switches back to `Weapon.LASER` 1 tick before reload completes, and accounts for entity tick order on unfreeze (`frozen_ticks == 1`).
   - **Residual Tactical Actor-Critic**: A 2-hidden-layer (`24 -> 64 -> 64 -> 1`) map-invariant candidate-scoring policy MLP (`weights.npz`) sits residually on top of calibrated physics priors to choose between aggressive laser dueling, cooldown kiting, and per-victim spike sacrifices based on lobby size, time left, score differential, threat exposure, and freeze urgency. Trained on GPU (`cuda`) with Clipped-PPO and GAE($\lambda$) against an evolving Hall-of-Fame self-play league + `scripted` + `template`.

## Repeat Training

Training uses `arena.solofng.match.Match` (one open match per worker process) and PyTorch with CUDA:

```sh
# Inside the arena environment with a CUDA-enabled PyTorch installation:
nix develop -c bash -c '
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  python agents/solofng/gemini-carbon/train.py \
      --iterations 32 \
      --episodes-per-iter 24 \
      --seconds 75 \
      --ppo-epochs 24 \
      --batch-size 512 \
      --lr 3e-4 \
      --jobs 12 \
      --max-minutes 14.0 \
      --output agents/solofng/gemini-carbon/weights.npz
'
```

## Validation Results

Measured on `presheaf` over **20 games per player count** (`180` seconds = `9,000` ticks per game, default `ctf5_solofng` map, rotating seats and seeds via `arena.cli match`):

| Players | Lineup | Games | Mean Place | First Places | Mean Score | Mean Kills | Mean Deaths | Max ms/tick |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2** | `gemini-carbon`, `scripted` (`--seed 100`) | 20 | **1.1** | **18 / 20** | **5.8** (vs `-17.4`) | **0.8** (vs `0.2`) | **1.0** (vs `21.0`) | **0.46** |
| **4** | `gemini-carbon`, `2x scripted`, `template` (`--seed 200`) | 20 | **1.2** | **16 / 20** | **26.6** (vs `4.3`, `4.5`) | **2.9** (vs `0.6`, `0.0`) | **2.8** (vs `5.6`, `7.2`) | **0.71** |
| **8** | `gemini-carbon`, `5x scripted`, `2x template` (`--seed 300`) | 20 | **1.4** | **15 / 20** | **27.8** (vs `8.0`, `5.5`) | **1.9** (vs `0.3`, `0.0`) | **2.9** (vs `5.0`, `6.0`) | **0.66** |
| **16** | `gemini-carbon`, `11x scripted`, `4x template` (`--seed 400`) | 20 | **2.0** | **14 / 20** | **27.9** (vs `11.0`, `10.6`) | **1.4** (vs `0.2`, `0.0`) | **2.6** (vs `3.6`, `3.3`) | **0.57** |

## Known Weaknesses

1. **Multi-angle crossfire in 16-player spawns**: In dense 16-player lobbies, spawning between multiple off-cooldown opponents can lead to chain-freezes before cover or a defensive freeze is available (accounting for the lower-placing outlier games in 16-player).
2. **Void-overhanging ledge knockbacks in 1v1**: Near outer cliffs above `DEATH` tiles, knocking an opponent off an edge can cause them to fall into `DEATH` (`-1` opponent score, `0` own kill points) instead of hitting a narrow cliff-face spike, yielding high score margins (`+5.8` vs `-17.4` in 2p) but lower absolute spike-kill totals in 1v1.
3. **`UNHOOKABLE` pathfinding climbs**: The underlying `map.waypoint` Dijkstra treats `Tile.UNHOOKABLE` walls like `Tile.SOLID` walls when pricing vertical climbs; although our fall-cone trap mask, overhang bypass, and 36-tick unstuck fallback prevent getting trapped, tall unhookable vertical corridors can still cost ~0.7s before switching routes.
4. **Entity-order wake-up asymmetry**: When an unfreezing enemy has a lower player index (`enemy.id < me.id`), the server ticks their `FireWeapon()` first on the wake-up tick; `gemini-carbon` mitigates this by hammering or juke-jumping before wake-up rather than contesting a simultaneous 0-tick duel, which occasionally forfeits immediate re-freeze pressure.
