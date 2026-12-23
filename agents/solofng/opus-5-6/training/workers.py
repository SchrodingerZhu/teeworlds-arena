"""Processes that play matches and share their steps with the trainer."""

import ctypes
import os
import resource
import sys
import tempfile
from multiprocessing import get_context
from multiprocessing.connection import wait
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np

RESTART = 3  # exit code of a process that used too much memory
MAX_MEMORY = 3 * 1024**2  # in kilobytes; the server keeps all paths that it has calculated
STATS = (
    "ticks matches learner_ticks score kills deaths frozen_ticks bounces bounce_hits "
    "scripted_matches scripted_place old_matches old_place"
).split()


class Settings(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_float)
        for name in "gamma others_weight carry_reward old_share scripted_share temperature".split()
    ] + [(name, ctypes.c_int) for name in "num_old min_ticks max_ticks".split()]


class Sizes:
    def __init__(self, library):
        values = (ctypes.c_int * 7)()
        library.rollout_sizes(values)
        names = "own enemy patch logits weights stats actors".split()
        self.__dict__.update(zip(names, values))


def load_library(path: str) -> ctypes.CDLL:
    library = ctypes.CDLL(path)
    library.rollout_create.restype = ctypes.c_void_p
    library.rollout_create.argtypes = [ctypes.c_char_p] * 2 + [ctypes.c_uint64, ctypes.c_int] + [ctypes.c_void_p] * 2
    library.rollout_load.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    library.rollout_collect.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p] * 2
    library.rollout_advantages.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 4 + [ctypes.c_float, ctypes.c_void_p]
    return library


def fields(sizes) -> list[tuple[str, type, tuple]]:
    """The arrays of a buffer, in the order of the structure `Buffers` in rollout.cpp."""
    return [
        ("own", np.float32, (sizes.own,)),
        ("enemies", np.float32, (15, sizes.enemy)),
        ("log_prob", np.float32, ()),
        ("reward", np.float32, ()),
        ("discount", np.float32, ()),
        ("tile", np.int32, ()),
        ("map", np.int32, ()),
        ("alive", np.uint16, ()),
        ("hookable", np.uint16, ()),
        ("actions", np.uint8, (6,)),
        ("used", np.uint8, ()),
        ("last", np.uint8, ()),
    ]


class Buffer:
    """Steps of one worker in shared memory."""

    def __init__(self, sizes, capacity: int, name: str | None = None):
        layout = [(field, kind, (capacity, *shape)) for field, kind, shape in fields(sizes)]
        lengths = [int(np.prod(shape)) * np.dtype(kind).itemsize for _, kind, shape in layout]
        self.memory = SharedMemory(name, create=name is None, size=sum(lengths))
        self.arrays, offset = {}, 0
        for (field, kind, shape), length in zip(layout, lengths):
            self.arrays[field] = np.ndarray(shape, kind, self.memory.buf, offset)
            offset += length

    def pointers(self):
        return (ctypes.c_void_p * len(self.arrays))(*[a.ctypes.data for a in self.arrays.values()])


def _work(library_path, data_dir, maps, map_weights, capacity, seed, names, weights_name, pipe):
    os.nice(5)
    library = load_library(library_path)
    sizes = Sizes(library)
    buffers = [Buffer(sizes, capacity, name) for name in names]
    memory = SharedMemory(weights_name)
    weights = np.ndarray((sizes.actors, sizes.weights), np.float32, memory.buf)
    stop = np.ndarray(1, np.int32, memory.buf, weights.nbytes)
    name_array = (ctypes.c_char_p * len(maps))(*[m.encode() for m in maps])
    weight_array = np.asarray(map_weights, np.float32)
    stats = np.zeros(sizes.stats)
    loaded = [None] * sizes.actors
    with tempfile.TemporaryDirectory(prefix="solofng-") as run_dir:
        handle = library.rollout_create(
            data_dir.encode(), run_dir.encode(), seed, len(maps), name_array, weight_array.ctypes.data
        )
        while (command := pipe.recv()) is not None:
            slot, wanted, number, versions, settings = command
            for actor, version in enumerate(versions):
                if version is not None and loaded[actor] != version:
                    library.rollout_load(handle, actor, weights[actor].ctypes.data)
                    loaded[actor] = version
            count = library.rollout_collect(
                handle,
                ctypes.byref(settings),
                buffers[slot].pointers(),
                capacity,
                wanted,
                number,
                stop.ctypes.data,
                stats.ctypes.data,
            )
            pipe.send((count, stats.copy()))
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > MAX_MEMORY:
                sys.stdout.flush()
                os._exit(RESTART)


def _supervise(seed, *arguments):
    """Starts the worker again when it stops to free its memory."""
    context = get_context("spawn")
    generation = 0
    while True:
        library_path, data_dir, maps, map_weights, capacity, *rest = arguments
        process = context.Process(
            target=_work, args=(library_path, data_dir, maps, map_weights, capacity, seed + 1000 * generation, *rest)
        )
        process.start()
        process.join()
        generation += 1
        if process.exitcode != RESTART:
            return


class Workers:
    def __init__(self, library_path, data_dir, maps, map_weights, count, steps, seed):
        self.library = load_library(library_path)
        self.sizes = Sizes(self.library)
        self.steps = steps
        capacity = steps + 64
        self.weights_memory = SharedMemory(create=True, size=self.sizes.actors * self.sizes.weights * 4 + 4)
        self.weights = np.ndarray((self.sizes.actors, self.sizes.weights), np.float32, self.weights_memory.buf)
        # The workers stop when this reaches the number of their round.
        self.stop = np.ndarray(1, np.int32, self.weights_memory.buf, self.weights.nbytes)
        self.stop[0] = self.round = 0
        context = get_context("spawn")
        self.buffers = [[Buffer(self.sizes, capacity) for _ in range(2)] for _ in range(count)]
        self.pipes, self.processes = [], []
        for index in range(count):
            ours, theirs = context.Pipe()
            names = [b.memory.name for b in self.buffers[index]]
            process = context.Process(
                target=_supervise,
                args=(
                    seed * 1_000_000 + index,
                    str(library_path),
                    str(data_dir),
                    maps,
                    map_weights,
                    capacity,
                    names,
                    self.weights_memory.name,
                    theirs,
                ),
            )
            process.start()
            self.pipes.append(ours)
            self.processes.append(process)

    def start(self, slot: int, versions, settings: Settings) -> None:
        self.round += 1
        for pipe in self.pipes:
            pipe.send((slot, self.steps, self.round, versions, settings))

    def finish(self, slot: int):
        """Waits until most workers are ready, and stops the others.

        Returns the steps of each worker and the sum of the statistics.
        """
        parts, total = [], 0
        busy = list(self.pipes)
        while len(busy) > len(self.pipes) // 4:
            for pipe in wait(busy):
                busy.remove(pipe)
        self.stop[0] = self.round
        for pipe, buffers in zip(self.pipes, self.buffers):
            count, stats = pipe.recv()
            parts.append({name: array[:count] for name, array in buffers[slot].arrays.items()})
            total = total + stats
        return parts, dict(zip(STATS, total))

    def close(self) -> None:
        for pipe in self.pipes:
            pipe.send(None)  # a worker reads this after the matches that it plays now
        for process in self.processes:
            process.join()
        for memory in [b.memory for pair in self.buffers for b in pair] + [self.weights_memory]:
            memory.close()
            memory.unlink()


def map_names(data_dir: Path) -> list[str]:
    return sorted(path.stem for path in (data_dir / "maps").glob("*.map"))
