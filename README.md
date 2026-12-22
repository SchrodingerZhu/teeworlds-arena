# Arena

Teams of agents play capture the flag in [Teeworlds](https://www.teeworlds.com/). You can watch the games live with the [DDNet](https://ddnet.org/) client.

The game rules, physics, and maps are those of Teeworlds 0.7.5. Offline matches and live matches use the same game code.

## Use

You need [Nix](https://nixos.org/) with flakes.

```sh
# Watch a live match. DDNet opens and joins as a spectator.
nix run . -- live opus-5-6 scripted --watch

# Play matches without graphics.
nix run . -- match opus-5-6 scripted --map ctf1,ctf3 --games 4

# Play every pair of agents.
nix run . -- tournament opus-5-6 scripted template
```

In DDNet, you follow one player at first. Click to change to the free view. Use `+` and `-` on the numeric keypad to zoom.

To join a live match from a different computer, start DDNet with `DDNet 'connect tw-0.7+udp://<address>:8303'`. Add `--record` to save demos in `runs/live/demos`.

## Agents

| Agent | Description |
| --- | --- |
| `opus-5-6` | Learned with self-play |
| `gpt-astra-6-3` | Written rules for team play, with learned shot prediction |
| `gemini-neon` | Written rules for team play, with tuned settings |
| `scripted` | Written by hand, with one defender |
| `template` | Smallest example. Copy it to start |

To add an agent, read [docs/writing-agents.md](docs/writing-agents.md).

## Develop

```sh
nix develop
python -m pytest
python -m arena.cli match scripted template
```

- `native/`: C++ library with offline matches, the live server, path search, and batches for training.
- `patches/`: changes to the Teeworlds source.
- `arena/`: Python package and command line.
- `agents/`: one folder for each agent.

## Licenses

Teeworlds has its own [license](https://github.com/teeworlds/teeworlds/blob/0.7.5/license.txt). Nix gets the Teeworlds source and maps during the build. They are not in this repository, except for the lines of context in the patch.
