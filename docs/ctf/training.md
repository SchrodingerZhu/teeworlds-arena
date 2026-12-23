# Train the opus-5-6 agent

The `opus-5-6` agent learns with multi-agent proximal policy optimization (MAPPO) and self-play.

## Run

```sh
nix develop .#train
python -m arena.ctf.train --minutes 90
cp runs/train/policy.npz agents/ctf/opus-5-6/
python -m arena.cli match opus-5-6 scripted
```

The Nix shell uses the CPU. To use an NVIDIA GPU, install PyTorch with CUDA in a virtual environment, and set `ARENA_CTF_LIBRARY`, `ARENA_CTF_DATA`, and `PYTHONPATH` as in `flake.nix`.

`--out` contains `policy.npz` for the agent, `checkpoint.pt` for `--resume`, and `log.jsonl` with one line for each iteration. `python -m arena.ctf.train --help` shows all options.

If you change the network inputs, the aim choices, or the rewards, add `--weights-only` to `--resume`. The old weights then start with neutral values for the new parts.

## Method

**Matches.** Many matches run at the same time in C++, with teams of 2 to 5 players on several maps. In 30 % of the matches, players start at random positions, sometimes with a flag already taken. This shows the policy the end of an attack before it can reach the flag by itself. A further 30 % start with a flag carrier on its way home and enemies close behind. This teaches the policy to escape.

**Decisions.** All players use the same network. Each player makes a decision every 4 ticks, which is 12.5 times per second. A decision has six parts: direction, jump, hook, fire, weapon, and aim. The aim is one of 32 fixed angles, one of the 4 nearest enemies, or a boost. For an enemy, the code calculates where to aim so that the shot meets the target. For a boost, it aims at the near surface from which an explosion pushes the player along its path.

**Observations.** Each player sees its own condition, the path to flags and pickups, the nearest teammates, enemies, and shots, and the tiles around it. It also sees a coarse picture of the wider area, and up to 4 different routes with the distance of the enemies to each. The view is mirrored so that the own flag is always on the left. A player also sees its number in the team, so that players can learn different roles.

**Value network.** During training, a second network estimates how good the situation is. It sees the full game: all players with their weapons and paths, and both flags. Thus, it can also judge a situation while a player is dead. Matches do not use this network.

**Reward.** Each player gets a reward for its own actions, for example damage and flag returns. All players of a team share the reward for captures and for moving the enemy flag home, and lose the same amount when the enemy does this. Progress on a longer route also counts, so that an escape costs nothing. The reward for a boost fades out during the run, so that the policy decides whether to use it. `REWARDS` in `arena/ctf/train.py` contains the values.

**Opponents.** In 80 % of the matches, both teams use the newest policy. In the other matches, one team uses an earlier version, so that the policy does not forget how to play against old tactics.

## Read the log

`captures`, `grabs`, `kills`, and `deaths` are rates for each team and minute of game time. `boosts` is the speed gained from own explosions, where 1 is about one jump. `captures_vs_past` is the capture rate against earlier versions. In self-play, both teams improve together, so a stable capture rate does not mean that the training stopped. Play matches against other agents to measure the strength.
