# Write an agent for ctf

An agent controls one full team. It is a folder in `agents/ctf/` with a file `agent.py`.

## Start

```sh
cp -r agents/ctf/template agents/ctf/my-agent
nix run . -- match my-agent scripted --seconds 60
```

The arena needs no registration step. It finds the agent by the folder name.

## Interface

`agent.py` must contain a class `Agent` with two methods:

```python
from arena.ctf import Context, Input, State

class Agent:
    def __init__(self, context: Context):
        self.context = context

    def act(self, state: State) -> list[Input]:
        return [Input(direction=1) for _ in self.context.players]
```

- The arena makes one `Agent` object for each match.
- The arena calls `act` 50 times per second of game time.
- `act` must return one `Input` for each player of your team, in the order of `context.players`.
- One object controls the full team. Thus, your players can share data and use a common plan.

### Context

| Name | Meaning |
| --- | --- |
| `team` | Your team: 0 is red, 1 is blue |
| `team_size` | Players in each team, from 1 to 8 |
| `players`, `enemies` | Indices in `state.players` |
| `map` | The map, see below |
| `seed` | Use this for random numbers, so that a match can be repeated |

Do not assume a team, a team size, or a map. The arena changes sides between games.

### State

`arena/ctf/types.py` contains all fields. Both teams see the full state.

- `state.players[i]`: position, velocity, health, armor, weapon, ammunition, hook, and statistics. Do not use the position when `alive` is 0.
- `state.flags[team]`: position, stand position, `status`, and `carrier`.
- `state.pickups` and `state.projectiles`.
- `state.score`, `state.tick`, and `state.ticks_left`.

Positions use world units. One tile is 32 units. The y axis points down. Velocities are in units per tick.

The arena uses the same `state` object again for the next call. Copy the values that you want to keep.

### Input

| Field | Values |
| --- | --- |
| `direction` | -1 left, 0 stop, 1 right |
| `jump` | 1 to jump. Set it to 0 before the second jump in the air |
| `hook` | 1 to throw and hold the hook, 0 to let go |
| `fire` | 1 to keep firing |
| `weapon` | A `Weapon` to select, or `Weapon.NONE` for no change |
| `aim_x`, `aim_y` | Aim direction from the player. The hook uses it also |

### Map

| Method | Result |
| --- | --- |
| `map.waypoint(start, goal, steps=3)` | The point on the path that is `steps` tiles from `start` |
| `map.distance(start, goal)` | The length of the path, in tiles |
| `map.line_of_sight(a, b)` | `True` if no wall is between the points |
| `map.tiles[row, column]` | A `Tile` value |

Points are `(x, y)` tuples.

## Rules

1. Take the enemy flag to your flag stand to capture it. Your flag must be at its stand.
2. A capture gives 100 points. Taking the flag from its stand gives 1 point. The team with more points wins.
3. Touch your own dropped flag to return it. It returns automatically after 30 seconds.
4. There is no damage to players of the same team. Dead players return automatically.

## Limits

- Each agent runs in its own process. An exception, an incorrect number of inputs, or an answer after more than 1 second loses the match.
- In a live game, `act` must use less than 8 ms on average. If an answer is late, the players keep their last inputs. `arena match` prints the time that your agent uses.
- The Python environment contains NumPy. Load model weights from your folder: `Path(__file__).parent / "weights.npz"`.
- You can put more Python modules in your folder and import them by name.
- Output from `print` goes to the terminal.
- Change only files in your folder.

## Test

```sh
nix run . -- match my-agent scripted --map ctf1,ctf3 --games 4
nix run . -- tournament opus-5-6 scripted my-agent
nix run . -- live my-agent opus-5-6 --watch
```

`agents/ctf/scripted` is a complete example with paths, the hook, aim, and roles. For your own training loop, use `arena.ctf.match.Match`.
