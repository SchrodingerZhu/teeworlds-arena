"""Inspect individual games via the public Match API."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from time import perf_counter_ns

from arena.agent import find_agent, load_agent_class
from arena.solofng import Context, Map, Weapon
from arena.solofng.match import Match


def play(args):
    n, seed, seconds, trace, mixed, name, seat = args
    arena = Map(name)
    names = [
        "gpt-6-3-astra"
        if i == seat
        else "template"
        if mixed and (n == 2 or (i - seat) % n % 3 == 0)
        else "scripted"
        for i in range(n)
    ]
    bots = [
        load_agent_class(find_agent("solofng", bot))(Context(i, n, arena, seed))
        for i, bot in enumerate(names)
    ]
    stats = Counter()
    elapsed = 0
    started = 0
    origin = (0, 0)
    claimed = set()
    with closing(Match(arena, n, seed, seconds * 50)) as game:
        while game.state.ticks_left > 0:
            state = game.state
            tick = state.tick
            players = state.players
            me = players[seat]
            for i, bot in enumerate(bots):
                if i == seat:
                    start = perf_counter_ns()
                    action = bot.act(state)
                    elapsed += perf_counter_ns() - start
                    game.inputs[i] = action
                else:
                    game.inputs[i] = bot.act(state)

            free = me.alive and not me.frozen_ticks
            if free:
                stats["active"] += 1
            if not free or (me.x - origin[0]) ** 2 + (me.y - origin[1]) ** 2 > 96**2:
                started = tick
                origin = (me.x, me.y) if me.alive else (0, 0)
            stats["stall"] = max(stats["stall"], tick - started)
            old_score, old_deaths = me.score, me.deaths
            x, y = (me.x, me.y) if me.alive else (0, 0)
            target = bots[seat].target
            victim = players[target] if target >= 0 and players[target].alive else None
            details = (
                f"to {target} ({victim.x / 32:.1f},{victim.y / 32:.1f}) f{victim.frozen_ticks}"
                if victim
                else ""
            )
            game.step()
            event = []
            if me.reload_ticks[Weapon.LASER] == 39 and free:
                stats["shots"] += 1
                event.append("laser")
            if me.reload_ticks[Weapon.HAMMER] == 15 and free:
                stats["hammer"] += 1
                event.append("hammer")
            if free and me.frozen_ticks:
                event.append("frozen")
                stats["frozen"] += 1
            if me.deaths > old_deaths:
                event.append("death")
                if free:
                    stats["suicides"] += 1
            if me.score > old_score:
                event.append(f"+{me.score - old_score}")
            for p in players:
                if p.alive and p.frozen_ticks and p.last_touched_by == seat:
                    claimed.add(p.id)
                elif p.id in claimed:
                    claimed.remove(p.id)
                    if p.alive and p.frozen_ticks:
                        stats["lost_touch"] += 1
                        event.append(f"lost {p.id} to {p.last_touched_by}")
            if trace and (event or (free and tick % trace == 0)):
                print(
                    f"{tick:5d} {me.score:3d} ({x / 32:.1f},{y / 32:.1f}) "
                    f"d{action.direction} j{action.jump} h{action.hook} {details}",
                    *event,
                )
        place = 1 + sum(p.score > me.score for p in players)
        print(
            n,
            seed,
            seat,
            place,
            me.score,
            me.kills,
            me.deaths,
            round(elapsed / seconds / 50 / 1e6, 4),
            max(p.score for p in players if p.id != seat),
            dict(stats),
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("players", type=int, nargs="+")
    cli.add_argument("--seed", type=int, default=1)
    cli.add_argument("--seconds", type=int, default=180)
    cli.add_argument("--trace", type=int, default=0)
    cli.add_argument("--seat", type=int, default=0, help="initial seat, rotates as in arena match")
    cli.add_argument("--mixed", action="store_true")
    cli.add_argument("--games", type=int, default=1)
    cli.add_argument("--jobs", type=int, default=1)
    cli.add_argument("--map", default="ctf5_solofng")
    args = cli.parse_args()
    tasks = [
        (n, s, args.seconds, args.trace, args.mixed, args.map, (args.seat + args.seed - s) % n)
        for s in range(args.seed, args.seed + args.games)
        for n in args.players
    ]
    if args.jobs == 1:
        for task in tasks:
            play(task)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(play, tasks))
