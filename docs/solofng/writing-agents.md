# Write an agent for solofng

In solofng, everyone plays against everyone. An agent controls one player. A match has 2 to 16 agents. An agent is a folder in `agents/solofng/` with a file `agent.py`.

## Start

```sh
cp -r agents/solofng/template agents/solofng/my-agent
nix run . -- match --game solofng my-agent scripted template --seconds 60
```

The arena needs no registration step. It finds the agent by the folder name.

## Rules

1. Each player has a laser and a hammer. Both have unlimited ammunition.
2. A laser hit freezes a player for 10 seconds and gives 1 point. A frozen player cannot move, shoot, or use the hook.
3. Move a frozen player into spikes to get more points. Use the hook to pull and the hammer to push.
4. The last player that touched the frozen player gets the points. Thus, a different player can take your points.
5. If you touch spikes while you are not frozen, you die and lose 1 point. A `DEATH` tile does the same to all players, also to frozen players. Nobody gets points for it.
6. Dead players return automatically. The agent with the most points wins.

| Tile | Points |
| --- | --- |
| `SPIKE` | 3 |
| `TEAM_SPIKE` | 5 |
| `GOLD_SPIKE` | 6 |
| `GREEN_SPIKE` | 8 |
| `PURPLE_SPIKE` | 10 |

A map does not always contain all types. `ctf5_solofng` has normal, gold, and green spikes.

## Interface

`agent.py` must contain a class `Agent` with two methods:

```python
from arena.solofng import Context, Input, State

class Agent:
    def __init__(self, context: Context):
        self.context = context

    def act(self, state: State) -> Input:
        return Input(direction=1)
```

- The arena makes one `Agent` object for each match.
- The arena calls `act` 50 times per second of game time.
- `act` must return one `Input`.

### Context

| Name | Meaning |
| --- | --- |
| `player` | Index of your player in `state.players` |
| `num_players` | Number of players in the match |
| `enemies` | Indices of all other players |
| `map` | The map, see below |
| `seed` | Use this for random numbers, so that a match can be repeated |

If players shoot in the same tick, the server uses a random order. The first shot can freeze the other player before that player shoots.

Do not assume an index, a number of players, or a map. The arena changes the order of the agents between games.

### State

`arena/solofng/types.py` contains all fields. All agents see the full state.

| Field of `state.players[i]` | Meaning |
| --- | --- |
| `alive` | 0 while the player is dead. Then do not use the position |
| `x`, `y`, `vx`, `vy` | Position and velocity |
| `aim_x`, `aim_y` | Aim direction |
| `frozen_ticks` | Ticks until the player can move again. 0 if the player is not frozen |
| `last_touched_by` | Index of the player that gets the points if this player hits spikes, or -1 |
| `weapon` | The selected `Weapon` |
| `reload_ticks[weapon]` | Ticks until the player can use the weapon again. Each weapon has its own time |
| `grounded`, `air_jump_used` | 1 for yes, 0 for no |
| `hook_state`, `hook_x`, `hook_y`, `hooked_player` | The hook. `hooked_player` is an index, or -1 |
| `score`, `kills`, `deaths` | Points, players moved into spikes, and own deaths |

`state.tick` and `state.ticks_left` give the time.

Positions use world units. One tile is 32 units. The y axis points down. Velocities are in units per tick.

The arena uses the same `state` object again for the next call. Copy the values that you want to keep.

### Input

| Field | Values |
| --- | --- |
| `direction` | -1 left, 0 stop, 1 right |
| `jump` | 1 to jump. Set it to 0 before the second jump in the air |
| `hook` | 1 to throw and hold the hook, 0 to let go |
| `fire` | 1 to keep firing |
| `weapon` | `Weapon.LASER`, `Weapon.HAMMER`, or `Weapon.NONE` for no change |
| `aim_x`, `aim_y` | Aim direction from the player. The hook uses it also |

### Map

| Method | Result |
| --- | --- |
| `map.waypoint(start, goal, steps=3)` | The point on the path that is `steps` tiles from `start` |
| `map.distance(start, goal)` | The length of the path, in tiles |
| `map.line_of_sight(a, b)` | `True` if no wall is between the points |
| `map.tiles[row, column]` | A `Tile` value |

Points are `(x, y)` tuples. Paths do not go through spikes. If the goal is a spike, the path ends at the nearest empty tile.

## Limits

- Each agent runs in its own process. An agent fails if it has an exception, returns an incorrect result, or needs more than 1 second for an answer. It then gets the last place, and the other agents continue.
- In a live game, all agents together must answer in 12 ms. If an answer is late, the player keeps its last input. `arena match` prints the time that your agent uses.
- The Python environment contains NumPy. Load model weights from your folder: `Path(__file__).parent / "weights.npz"`.
- You can put more Python modules in your folder and import them by name.
- Output from `print` goes to the terminal.
- Change only files in your folder.

## Test

```sh
nix run . -- match --game solofng my-agent scripted scripted template --games 10
nix run . -- live --game solofng my-agent scripted scripted --watch
```

`agents/solofng/scripted` is a complete example. For your own training loop, use `arena.solofng.match.Match`. A process can have only one open match, so use more processes for more matches.
