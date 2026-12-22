"""Command line of the arena."""

import argparse
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import live
from .agent import AgentError, find_agent
from .match import Result, play, schedule

SLOW_MILLISECONDS = 8.0


def _describe(result: Result, map_name: str) -> str:
    red, blue = result.names
    line = f"{map_name}: {red} {result.score[0]} - {result.score[1]} {blue}"
    line += f"  (captures {result.captures[0]} - {result.captures[1]})"
    return f"{line}  {result.error}" if result.error else line


def _run_games(args, agents: list[Path]) -> int:
    games = list(schedule(agents, args.map.split(","), args.games))
    points = defaultdict(lambda: [0, 0, 0])
    captures = defaultdict(int)
    slowest = defaultdict(float)
    failed = False
    with ThreadPoolExecutor(args.jobs) as pool:
        results = pool.map(lambda g: play(g[0], g[1], args.team_size, args.seconds, args.seed + g[2]), games)
        for (pair, map_name, _), result in zip(games, results):
            print(_describe(result, map_name), flush=True)
            failed |= result.error is not None
            for team, path in enumerate(pair):
                outcome = 1 if result.winner is None else 0 if result.winner == team else 2
                points[path][outcome] += 1
                captures[path] += result.captures[team] - result.captures[1 - team]
                slowest[path] = max(slowest[path], result.milliseconds[team])

    print(f"\n{'agent':20} {'win':>4} {'draw':>4} {'loss':>4} {'captures +/-':>13} {'ms/tick':>8}")
    for path in sorted(points, key=lambda p: (points[p][0] - points[p][2], captures[p]), reverse=True):
        win, draw, loss = points[path]
        note = "  too slow for live games" if slowest[path] > SLOW_MILLISECONDS else ""
        print(f"{path.name:20} {win:4} {draw:4} {loss:4} {captures[path]:+13} {slowest[path]:8.2f}{note}")
    return int(failed)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arena", description="Team capture-the-flag arena.")
    commands = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--team-size", type=int, default=3, choices=range(1, 9), metavar="1-8")
    shared.add_argument("--seed", type=int, default=1)

    offline = argparse.ArgumentParser(add_help=False, parents=[shared])
    offline.add_argument("--map", default="ctf1", help="map, or several maps with commas between them")
    offline.add_argument("--games", type=int, default=4, help="games for each pair of agents and each map")
    offline.add_argument("--seconds", type=int, default=180, help="length of a game")
    offline.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 3), help="games at one time")

    match = commands.add_parser("match", parents=[offline], help="play two agents without graphics")
    match.add_argument("agents", nargs=2)
    tournament = commands.add_parser("tournament", parents=[offline], help="play every pair of agents")
    tournament.add_argument("agents", nargs="+")

    show = commands.add_parser("live", parents=[shared], help="play in real time on a server that DDNet can join")
    show.add_argument("agents", nargs=2, metavar=("RED", "BLUE"))
    show.add_argument("--map", default="ctf1")
    show.add_argument("--minutes", type=int, default=5, help="length of a match; a new match then starts")
    show.add_argument("--port", type=int, default=8303)
    show.add_argument("--watch", action="store_true", help="open DDNet and join as a spectator")
    show.add_argument("--record", action="store_true", help="save a demo of each match below --run-dir")
    show.add_argument("--run-dir", type=Path, default=Path("runs/live"))
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        agents = [find_agent(name) for name in args.agents]
        if args.command == "live":
            return live.run(
                tuple(agents),
                args.map,
                args.team_size,
                args.minutes,
                args.port,
                args.run_dir,
                args.record,
                args.watch,
                args.seed,
            )
        return _run_games(args, agents)
    except (AgentError, ValueError) as error:
        print(f"arena: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
