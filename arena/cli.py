"""Command line of the arena."""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

from .agent import AgentError, find_agent
from .ctf.game import CaptureTheFlag
from .game import Game
from .solofng.game import SoloFng

GAMES = {game.name: game for game in (CaptureTheFlag, SoloFng)}


def _create_game(args) -> Game:
    if args.team_size is None:
        return GAMES[args.game]()
    if args.game != CaptureTheFlag.name:
        raise ValueError(f"--team-size is not for {args.game}, which has no teams")
    return CaptureTheFlag(args.team_size)


def _run_games(args, game: Game, groups: list[list[Path]]) -> int:
    maps = (args.map or game.default_map).split(",")
    matches = [match for group in groups for match in game.schedule(group, maps, args.games)]
    results = []
    # Each match has its own process, because a game can have global data.
    with ProcessPoolExecutor(args.jobs, max_tasks_per_child=1) as pool:
        futures = [
            pool.submit(game.play, agents, map_name, args.seconds, args.seed + seed)
            for agents, map_name, seed in matches
        ]
        for (agents, map_name, _), future in zip(matches, futures):
            result = future.result()
            print(f"{map_name}: {game.describe(result)}", flush=True)
            results.append((agents, result))
    print("", *game.table(results), sep="\n")
    return int(any(result.error for _, result in results))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arena", description="Arena for Teeworlds and DDNet agents.")
    commands = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("agents", nargs="+", help="two agents for ctf, or two and more for solofng")
    shared.add_argument("--game", choices=GAMES, default=CaptureTheFlag.name)
    shared.add_argument("--team-size", type=int, choices=range(1, 9), metavar="1-8", help="only for ctf, default 3")
    shared.add_argument("--seed", type=int, default=1)

    offline = argparse.ArgumentParser(add_help=False, parents=[shared])
    offline.add_argument("--map", help="map, or several maps with commas between them")
    offline.add_argument("--games", type=int, default=4, help="games for each group of agents and each map")
    offline.add_argument("--seconds", type=int, default=180, help="length of a game")
    offline.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 3), help="games at one time")

    commands.add_parser("match", parents=[offline], help="play the agents against each other without graphics")
    commands.add_parser("tournament", parents=[offline], help="play every pair of agents")

    show = commands.add_parser("live", parents=[shared], help="play in real time on a server that DDNet can join")
    show.add_argument("--map")
    show.add_argument("--minutes", type=int, default=5, help="length of a match; a new match then starts")
    show.add_argument("--port", type=int, default=8303)
    show.add_argument("--watch", action="store_true", help="open DDNet and join as a spectator")
    show.add_argument("--record", action="store_true", help="save a demo of each match below --run-dir")
    show.add_argument("--run-dir", type=Path, default=Path("runs/live"))
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        game = _create_game(args)
        agents = [find_agent(game.name, name) for name in args.agents]
        if args.command == "tournament":
            return _run_games(args, game, [list(pair) for pair in combinations(agents, 2)])
        game.check_agents(len(agents))
        if args.command == "match":
            return _run_games(args, game, [agents])
        return game.live(
            tuple(agents),
            args.map or game.default_map,
            args.minutes,
            args.port,
            args.run_dir,
            args.record,
            args.watch,
            args.seed,
        )
    except (AgentError, ValueError) as error:
        print(f"arena: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
