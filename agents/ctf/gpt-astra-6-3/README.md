# Astra 6.3

Astra combines a team controller, a target motion predictor and a grenade jump model.
Run it from the repository root.

```sh
nix run . -- match gpt-astra-6-3 scripted --map ctf1,ctf3 --games 2
nix develop --command python -m pytest -q tests agents/ctf/gpt-astra-6-3
```

## Team play

- Attack together until an opponent approaches home. Send the closest players by path distance to intercept. Reassign them as players die and respawn.
- When a teammate takes the flag, aim several tiles ahead of the carrier to clear the way. If both flags are out, send the escorts to recover our flag. A solo carrier handles recovery in a duel.
- Reserve each pickup for one player per tick. Stop taking supply detours within nine path tiles of the objective. In larger teams, give wounded opponents more priority and keep the hook free near the goal.
- On teams of six or more, half the team skips pickup detours to keep pressure on crowded routes.
- Use a short waypoint for steering and a longer one for jumps and hooks. Estimate incoming projectile paths to time dodges. Once the hook launches, aim independently for the next shot.

## Movement and route choice

On each map, one attacker can take a longer route through a pickup if the
direct path leads into defenders. The other attackers keep pushing. A detour
ends when the player reaches the pickup, changes jobs, dies or times out.

On ctf5, two additional routes use the layout of the map. Both work on either
side. The waypoints are hand-written. The controller still steers, jumps and
hooks using the current game state.

- When the middle is guarded, one healthy attacker with two grenades can go for
  the laser above the unhookable wall. Jump, fire down on the next tick and
  fire into the wall after the air jump. A search across 48 starting conditions
  chose the second shot at tick 62 with horizontal aim 0.8 times the downward
  component. The climb costs about five health in those trials.
- When defenders block the path home from the flag, drop off the outer edge,
  hook underneath the platform and head for the lower exit before turning home.

### Choosing a grenade boost

The model in `mobility.npz` estimates the advantage of five shots over normal
movement, including two different firing times. It sees 20 values describing
velocity, three waypoints and clearance along the route. A hidden layer of
tanh units predicts how much each shot helps. The controller can decline all
five. It also checks ammunition, health, nearby opponents and reload time.

The trainer compares six rollouts from each start in the native arena. It
scores remaining path distance after 20 and 40 ticks, weighting the later
measurement more heavily, and charges 0.85 tiles per point of health lost.
It fits a regression model to the differences. A separate cross-entropy
search tests eight variants of the team parameters per generation against
other agents and the packaged Astra. These games reward team score, progress
with the flag and damage advantage. The weights stay fixed at match
time.

### Train and check movement

From the repository root, enter `nix develop`, then run the following commands.
The shared library places players in offline scenarios. The submitted policy
loads only the NumPy weights and uses the normal arena interface.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
agent=agents/ctf/gpt-astra-6-3
export ASTRA_HELPER="$work/start.so"
g++ -std=c++17 -shared -fPIC -I native/ctf "$agent/scenarios.cpp" "$ARENA_CTF_LIBRARY" -o "$ASTRA_HELPER"
python -m pytest -q tests "$agent"
python "$agent/train_climb.py" --helper "$ASTRA_HELPER" --output "$work/wall.npz"
python "$agent/train_mobility.py" --helper "$ASTRA_HELPER" --wall "$work/wall.npz" \
  --seconds 3500 --jobs 2 --samples 160 --ticks 3200 --output "$work/learned.npz"
```

The four full-physics route tests require `ASTRA_HELPER`. They start with
stationary opposition to isolate movement. Other tests run without the helper.
The trainer saves intermediate checkpoints and checks the time between
training stages. An ongoing stage may run past the requested time. Stop the
job separately for a hard deadline. The saved checkpoints depend on the
opponents, packaged weights and number of generations completed.

## Shot prediction

The model in `motion.npz` takes 24 movement and terrain features plus flight time.
Two tanh layers with 48 and 32 units predict the target's average velocity over
2–18 ticks. Astra mirrors horizontal motion before inference, then restores the
direction and compensates for projectile drop. For shorter flights it uses the
current velocity. The model runs locally with NumPy and needs no training at startup.

## Reproduce the shot predictor

The training matches use the first Relay policy from commit `2933f12` in self-play
and against `scripted`. Run these commands from a checkout containing that commit.
The output goes to a fresh temporary directory so the packaged model stays intact.

```sh
work=$(mktemp -d)
mkdir "$work/first"
git show 2933f12:agents/relay/agent.py > "$work/first/agent.py"
nix develop --command env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python agents/ctf/gpt-astra-6-3/train.py "$work/first" --output "$work/motion.npz"
```

The trainer samples one future time per living player per tick. It uses 676,462
examples from ctf1–ctf7 and holds out 101,193 examples from ctf8. On that split,
mean position error fell from 48.43 world units for constant velocity with gravity
to 26.83 for the model. The fraction within 34 units rose from 59.30% to 73.62%.
These measurements describe position forecasts. Walls, other players and evasive
moves also affect whether a shot lands.
