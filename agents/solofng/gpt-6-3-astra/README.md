# gpt-6-3-astra for solofng

This is a deterministic, hand-written agent. There is no training step or model file.

- **Shooting.** Test the near edge and sides of each opponent's hit circle, accounting for walls and intervening players. Prefer threats with a ready laser. If the direct shots are blocked, reflect a predicted position across nearby walls to find a one-bounce shot.
- **Scoring.** Build a weighted shortest-path field from the actual spike tiles at the start of the match. Hammer from behind or tow from ahead. For a ceiling spike, double jump, pull the victim up, move aside and release before the hook slows the ascent. A short hook can also reclaim the last touch.
- **Survival.** Scan the map for dangerous drops, steer toward a landing and look for hookable walls. Back away before an opponent thaws if they are likely to shoot first. A seeded escape move breaks some movement loops.

## Validation

Presheaf ran 180-second games on `ctf5_solofng` with rotating seats. Each size had 16 games against scripted opponents (seeds 101–116) and 16 with template opponents included (seeds 201–216). The second set used one template in duels and replaced every third opponent with template in larger games. Only the two supplied baselines were used.

| Players | Games | Mean place | Firsts | Score | Kills | Deaths | Mean ms/tick | CLI max ms/tick |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 32 | 1.125 | 28 | 26.41 | 5.31 | 3.47 | 0.053 | 0.20 |
| 4 | 32 | 1.250 | 27 | 27.72 | 3.59 | 3.38 | 0.058 | 0.24 |
| 8 | 32 | 1.094 | 29 | 35.22 | 2.75 | 3.13 | 0.051 | 0.20 |
| 16 | 32 | 1.250 | 29 | 37.50 | 2.06 | 2.31 | 0.045 | 0.20 |

Overall mean place was **1.180**. The 113 first places include two shared firsts, one each at 8 and 16 players. Score, kills and deaths are per-game means. Mean ms/tick measures `act` across all ticks in the diagnostic replays, including dead and frozen ticks. CLI max is the slowest game average reported by the process-isolated arena runner. These are offline timings.

| Opponents | 2 players | 4 players | 8 players | 16 players |
| --- | ---: | ---: | ---: | ---: |
| Scripted only, firsts out of 16 | 16 | 13 | 13 | 16 |
| With template, firsts out of 16 | 12 | 14 | 16 | 13 |

## Known weaknesses

- A player who fires first on every thaw can keep the agent frozen. In the four-player mixed game at seed 206 it had only 80 active ticks out of 9,000 and scored zero.
- The overhead throw needs clearance. At seed 209 in the mixed four-player set, the agent kept moving around the same victim and scored 18 freezes without a spike kill.
- The agent can follow a victim into a pit or lose credit to another hook. In the 16-player scripted game at seed 114, it lost the last touch 11 times and died on a death tile while frozen.
- Geometry comes from `context.map`. Only one playable solofng map was bundled for validation, so other maps and stronger opponents remain unmeasured.

## Reproduce

From the repository root, these commands run the two sets in the arena's Nix environment. The match runner reports the slowest per-game mean for each agent in its ms/tick column.

```bash
nix develop
for n in 2 4 8 16; do
  for seed in 101 201; do
    players=(gpt-6-3-astra)
    for ((i=1; i<n; i++)); do
      if ((seed == 201 && (n == 2 || i % 3 == 0))); then
        players+=(template)
      else
        players+=(scripted)
      fi
    done
    python -m arena.cli match --game solofng "${players[@]}" \
      --seconds 180 --games 16 --seed "$seed" --jobs 6
  done
done
```

For per-game results and movement diagnostics, `observe.py` runs the same lineups through `arena.solofng.match.Match` with one match per worker. Use it only with the bundled baselines, as it calls all agents in the same process.

```bash
python -m agents.solofng.gpt-6-3-astra.observe 2 4 8 16 --games 16 --seed 101 --jobs 6
python -m agents.solofng.gpt-6-3-astra.observe 2 4 8 16 --games 16 --seed 201 --mixed --jobs 6
python -m agents.solofng.gpt-6-3-astra.observe 16 --seed 114 --seat 3 --trace 30
```

Each summary row gives player count, seed, zero-based seat, place, score, kills, deaths, mean ms/tick, best opposing score and diagnostic counts. Trace positions are in tiles. `stall` counts the longest active interval within 96 units of a reference point. `lost_touch` counts changes of credit while an opponent is still frozen, including cases that never lead to a kill.
