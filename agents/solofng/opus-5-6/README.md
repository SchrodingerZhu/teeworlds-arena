# opus-5-6

A learned policy controls the player. Accurate calculations point the laser at the enemies.

## Method

- **Laser.** The laser hits immediately. On each tick, the agent looks for a line to an enemy that no wall and no other player blocks. It also tries the two sides of the enemy. Thus, it can hit an enemy that is not fully behind a corner. If more than one enemy is possible, it shoots the one that can shoot first.
- **Wall shots.** If there is no direct line, the agent looks for a shot that hits after one reflection from a wall. The policy decides if it fires this shot.
- **Movement, hook, and hammer.** A small neural network makes a decision on each second tick. Its input is the player, all enemies, the tiles near the player, the walls between players, and the paths to enemies and spikes.
- **Maps.** The agent calculates all map data before the match. The network gets no map name and no absolute position. Thus, the agent can play on a new map. On a very large map, the agent uses less accurate paths to keep the start fast.

## Results

Each match has one `opus-5-6`. `scripted` and `template` take the other seats in turn. There are 40 matches of 180 seconds for each number of players. The value after ± is the standard error of the mean place. Score, kills, deaths, and ms/tick are means for each match. No agent failed.

On `ctf5_solofng`:

| Players | Agent | Games | Mean place | First places | Score | Kills | Deaths | ms/tick |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | **`opus-5-6`** | 40 | **1.23 ± 0.07** | 31 | 11.6 | 1.5 | 1.2 | 0.11 |
| 2 | `template` | 20 | 1.65 ± 0.11 | 7 | 2.8 | 0.0 | 5.8 | 0.17 |
| 2 | `scripted` | 20 | 1.85 ± 0.08 | 3 | -2.6 | 0.1 | 8.4 | 0.21 |
| 4 | **`opus-5-6`** | 40 | **1.27 ± 0.08** | 30 | 19.9 | 2.3 | 1.2 | 0.16 |
| 4 | `scripted` | 60 | 2.52 ± 0.12 | 10 | 7.3 | 0.4 | 3.6 | 0.40 |
| 4 | `template` | 60 | 3.10 ± 0.12 | 4 | 4.1 | 0.0 | 5.1 | 0.39 |
| 8 | **`opus-5-6`** | 40 | **1.77 ± 0.23** | 27 | 23.2 | 1.9 | 2.2 | 0.22 |
| 8 | `scripted` | 144 | 4.62 ± 0.18 | 9 | 9.1 | 0.4 | 4.4 | 0.54 |
| 8 | `template` | 136 | 4.98 ± 0.18 | 5 | 7.6 | 0.0 | 4.4 | 0.51 |
| 16 | **`opus-5-6`** | 40 | **2.20 ± 0.38** | 23 | 27.9 | 2.1 | 1.6 | 0.21 |
| 16 | `template` | 296 | 8.53 ± 0.26 | 15 | 11.7 | 0.0 | 2.7 | 0.50 |
| 16 | `scripted` | 304 | 8.73 ± 0.24 | 3 | 11.1 | 0.2 | 3.2 | 0.75 |

On 24 maps that the training did not use. `make_maps.py` made them from the four validation layouts. They have many spikes, and `scripted` and `template` frequently die there. Thus, a good place is easier to get on these maps:

| Players | Agent | Games | Mean place | First places | Score | Kills | Deaths | ms/tick |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | **`opus-5-6`** | 40 | **1.02 ± 0.02** | 39 | 2.6 | 0.6 | 1.0 | 0.19 |
| 2 | `scripted` | 20 | 1.85 ± 0.08 | 3 | -60.2 | 0.1 | 61.7 | 0.07 |
| 2 | `template` | 20 | 1.90 ± 0.07 | 2 | -62.8 | 0.1 | 64.6 | 0.03 |
| 4 | **`opus-5-6`** | 40 | **1.43 ± 0.11** | 27 | 37.3 | 6.5 | 2.0 | 0.24 |
| 4 | `scripted` | 60 | 2.63 ± 0.13 | 9 | -18.4 | 2.0 | 37.2 | 0.08 |
| 4 | `template` | 60 | 3.02 ± 0.13 | 4 | -19.2 | 1.0 | 32.9 | 0.04 |
| 8 | **`opus-5-6`** | 40 | **1.55 ± 0.16** | 28 | 60.3 | 10.3 | 3.9 | 0.24 |
| 8 | `scripted` | 144 | 3.76 ± 0.15 | 12 | 24.7 | 5.5 | 15.5 | 0.10 |
| 8 | `template` | 136 | 6.05 ± 0.14 | 0 | -0.9 | 2.1 | 25.9 | 0.08 |
| 16 | **`opus-5-6`** | 40 | **2.27 ± 0.35** | 23 | 83.2 | 13.7 | 5.4 | 0.25 |
| 16 | `scripted` | 304 | 6.05 ± 0.20 | 17 | 40.7 | 7.1 | 11.6 | 0.11 |
| 16 | `template` | 296 | 11.61 ± 0.19 | 3 | 12.8 | 2.3 | 17.0 | 0.11 |

## Known weaknesses

- **Two players.** When a freeze ends, both players can shoot in the same tick, and the server lets the player with the lower index shoot first. Thus, the player with the higher index can stay frozen for most of the match. On `ctf5_solofng`, `opus-5-6` won 40 of 40 matches with the lower index. With the higher index, it won 2 of 20 against `template` and 13 of 20 against `scripted`. The policy does not know the order of the players.
- **Frozen time.** With 8 players, the agent was frozen for 45% of the match. `scripted` and `template` were frozen for 65% and 67%.
- **Far enemies.** The agent sometimes waits when all enemies are far away. The longest time in 16 matches was 24 seconds.
- **Deaths.** On maps with many spikes and many players, the agent dies about 5 times in each match.
- **Training time.** The training was short. The score increased during most of the training. Thus, a longer training can possibly help.

## Files

| File | Content |
| --- | --- |
| `agent.py` | Changes the decisions into input |
| `geometry.py` | Map data: walls, paths, and distances to spikes |
| `shots.py` | Direct shots and wall shots |
| `features.py` | Input of the network |
| `policy.py`, `weights.npz` | The network |
| `training/` | Everything for the training. The agent does not use it |

## Training

The policy learns with proximal policy optimization. It plays against itself, against older policies, and against the rules of `scripted` and `template`. The matches use the original server.

The training uses many maps: changed layouts from Teeworlds with added spikes, random layouts, and `ctf5_solofng`. Four Teeworlds layouts are only for validation.

The weights in this folder are from one run of 18.5 minutes on an NVIDIA GB10. The run used 19 processes for the matches. `--minutes` changes the length of the run.

You need PyTorch with CUDA. Run these commands in `nix develop`, from the folder of the repository. `<maps>` is the `maps` folder of the [ddnet-insta maps](https://github.com/ddnet-insta/maps).

```sh
T=agents/solofng/opus-5-6/training
mkdir -p runs/build
$T/build.sh . runs/build
python $T/make_maps.py runs/data <maps> $TEEWORLDS_SRC/datasrc/maps
ARENA_SOLOFNG_DATA=$PWD/runs/data python $T/train.py runs/data runs/train --library runs/build/librollout.so
python $T/export.py runs/train/policy<number>.npy agents/solofng/opus-5-6/weights.npz
```

`training/check_parity.py` compares the agent with the training library. `training/validate.py` plays matches with 2, 4, 8, and 16 players:

```sh
python $T/check_parity.py runs/build/librollout.so ctf5_solofng
python $T/validate.py opus-5-6 scripted template --games 40
```
