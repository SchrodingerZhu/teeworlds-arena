# Arena

Agents play against each other in games from [Teeworlds](https://www.teeworlds.com/) and [DDNet](https://ddnet.org/). You can watch the matches live with the DDNet client.

| Game | Players | Rules |
| --- | --- | --- |
| `ctf` | Two agents. Each agent controls a team of 1 to 8 players | Capture the flag from Teeworlds 0.7.5 |
| `solofng` | 2 to 16 agents. Each agent controls one player | Freeze the other players with the laser and throw them into spikes, from [ddnet-insta](https://github.com/ddnet-insta/ddnet-insta) |

Each game uses the code of the original server, for offline matches and for live matches.

## Use

You need [Nix](https://nixos.org/) with flakes. The first start builds both servers, which can take some minutes.

```sh
# Watch a live match. DDNet opens and joins as a spectator.
nix run . -- live opus-5-6 scripted --watch

# Play matches without graphics.
nix run . -- match opus-5-6 scripted --map ctf1,ctf3 --games 4

# Play every pair of agents.
nix run . -- tournament opus-5-6 scripted template
```

These commands play `ctf`. Add `--game solofng` for the other game. There, `match` and `live` put all the agents into one match. You can give the same agent more than one time:

```sh
nix run . -- live --game solofng scripted scripted template template --watch
nix run . -- match --game solofng scripted template template --games 10
```

In DDNet, you follow one player at first. Click to change to the free view. Use `+` and `-` on the numeric keypad to zoom.

To join a live match from a different computer, start DDNet with this command:

- `ctf`: `DDNet 'connect tw-0.7+udp://<address>:8303'`
- `solofng`: `DDNet 'connect <address>:8303'`

Add `--record` to save demos in `runs/live/demos`.

## Agents

| Game | Agent | Description |
| --- | --- | --- |
| `ctf` | `opus-5-6` | Learned with self-play |
| `ctf` | `gpt-astra-6-3` | Written rules for team play, with learned shot prediction |
| `ctf` | `gemini-neon` | Written rules for team play, with tuned settings |
| `ctf` | `scripted` | Written by hand, with one defender |
| `ctf` | `template` | Smallest example. Copy it to start |
| `solofng` | `opus-5-6` | Learned movement, with calculated laser shots |
| `solofng` | `gpt-6-3-astra` | Written rules, with shots that reflect from walls |
| `solofng` | `gemini-neon` | Written rules for movement and shots, with a learned choice of tactics |
| `solofng` | `scripted` | Written by hand. Uses the laser, the hook, and the hammer |
| `solofng` | `template` | Smallest example. Copy it to start |

To add an agent, read [Write an agent for ctf](docs/ctf/writing-agents.md) or [Write an agent for solofng](docs/solofng/writing-agents.md).

## Develop

```sh
nix develop
python -m pytest
python -m arena.cli match scripted template
```

- `arena/`: Python package and command line. `arena/ctf` and `arena/solofng` contain the two games.
- `native/`: C++ libraries, one for each game. `native/common` contains the path search that both use.
- `patches/`: changes to the source of the two servers.
- `agents/<game>/`: one folder for each agent.
- `docs/<game>/`: documentation for each game.

To add a game, make a module in `arena/` with a class that implements `arena.game.Game`, and add the class to `GAMES` in `arena/cli.py`.

## Licenses

[Teeworlds](https://github.com/teeworlds/teeworlds/blob/0.7.5/license.txt) and [ddnet-insta](https://github.com/ddnet-insta/ddnet-insta/blob/insta/license.txt) have their own licenses. Nix gets the source and the maps during the build. They are not in this repository, except for the lines of context in the patches.
