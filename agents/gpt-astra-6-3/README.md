# Relay

Relay combines a team policy with a small neural network for predicting where to shoot.
Run it from the repository root.

```sh
nix run . -- match gpt-astra-6-3 scripted --map ctf1,ctf3 --games 2
nix develop --command python -m pytest -q tests agents/gpt-astra-6-3
```

## Team play

- Attack together until an opponent approaches home. Send the closest players by path distance to intercept. Reassign them as players die and respawn.
- When a teammate takes the flag, aim eight tiles ahead of the carrier to clear the way. If both flags are out, send the escorts to recover our flag. A solo carrier handles recovery in a duel.
- Reserve each pickup for one player per tick. In duels and pairs, stop detouring earlier. In larger teams, give wounded opponents more priority and keep the hook free near the goal.
- On teams of six or more, half the team skips pickup detours to keep pressure on crowded routes.
- Use a short waypoint for steering and a longer one for jumps and hooks. Estimate incoming projectile paths to time dodges. Once the hook launches, aim independently for the next shot.

## Shot prediction

The model in `motion.npz` takes 24 movement and terrain features plus flight time.
Two tanh layers with 48 and 32 units predict the target's average velocity over
2–18 ticks. Relay mirrors horizontal motion before inference, then restores the
direction and compensates for projectile drop. For shorter flights it uses the
current velocity. The model runs locally with NumPy and needs no training at startup.

## Reproduce the weights

The training matches use the first Relay policy from commit `2933f12` in self-play
and against `scripted`. Run these commands from a checkout containing that commit.
The output goes to a fresh temporary directory so the packaged model stays intact.

```sh
work=$(mktemp -d)
mkdir "$work/first"
git show 2933f12:agents/relay/agent.py > "$work/first/agent.py"
nix develop --command env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python agents/gpt-astra-6-3/train.py "$work/first" --output "$work/motion.npz"
```

The trainer samples one future time per living player per tick. It uses 676,462
examples from ctf1–ctf7 and holds out 101,193 examples from ctf8. On that split,
mean position error fell from 48.43 world units for constant velocity with gravity
to 26.83 for the model. The fraction within 34 units rose from 59.30% to 73.62%.
These measurements describe position forecasts. Walls, other players and evasive
moves also affect whether a shot lands.
