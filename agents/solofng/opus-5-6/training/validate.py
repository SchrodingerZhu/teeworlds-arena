"""Plays matches with 2, 4, 8, and 16 players and prints the results for each number of players.

    python validate.py opus-5-6 scripted template --games 40 --maps ctf5_solofng

The first agent has one seat in each match. The other agents take the other seats in turn.
"""

import argparse
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from statistics import mean, stdev

from arena.agent import find_agent
from arena.solofng.game import SoloFng


def play(agents, map_name, seconds, seed):
    return SoloFng().play(agents, map_name, seconds, seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agents", nargs="+")
    parser.add_argument("--players", default="2,4,8,16")
    parser.add_argument("--maps", default="ctf5_solofng")
    parser.add_argument("--games", type=int, default=40, help="games for each number of players")
    parser.add_argument("--seconds", type=int, default=180)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=(os.cpu_count() or 4) // 4)
    args = parser.parse_args()

    own, *others = [find_agent("solofng", name) for name in args.agents]
    maps = args.maps.split(",")
    counts = [int(n) for n in args.players.split(",")]
    with ProcessPoolExecutor(args.jobs, max_tasks_per_child=1) as pool:
        futures = defaultdict(list)
        for count in sorted(counts, reverse=True):  # the slow matches first
            for game in range(args.games):
                # Each opponent meets the agent in each seat, because the order of the players has an effect.
                seats = [others[(game // count + i) % len(others)] for i in range(count - 1)]
                seats.insert(game % count, own)
                task = pool.submit(play, tuple(seats), maps[game % len(maps)], args.seconds, args.seed + game)
                futures[count].append((game % count, task))
        print("players agent           games first place  +-   score  kills deaths ms/tick errors")
        for count in counts:
            rows = defaultdict(list)
            for position, task in futures[count]:
                for index, seat in enumerate(task.result().seats):
                    name = seat.name if index == position or seat.name != own.name else f"{seat.name} (other)"
                    rows[name].append(seat)
            for name, seats in sorted(rows.items(), key=lambda row: mean(s.place for s in row[1])):
                places = [s.place for s in seats]
                error = stdev(places) / len(places) ** 0.5 if len(places) > 1 else 0
                print(
                    f"{count:7} {name:15} {len(seats):5} {places.count(1):5} {mean(places):5.2f} {error:4.2f} "
                    f"{mean(s.score for s in seats):6.1f} {mean(s.kills for s in seats):6.1f} "
                    f"{mean(s.deaths for s in seats):6.1f} {mean(s.milliseconds for s in seats):7.2f} "
                    f"{sum(s.error is not None for s in seats):6}"
                )


if __name__ == "__main__":
    main()
