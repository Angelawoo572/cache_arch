"""Pace simultaneous 2 GiB x86 restores on the shared Linux host.

Only the host launch order varies. The gem5 binary, checkpoint, arguments
and workload of each run remain exactly those in its original manifest.
"""

import os
import time
from concurrent.futures import FIRST_COMPLETED, wait
from pathlib import Path

# Resident footprints during a loaded 37-way batch ranged from 2.1 to 2.2 GiB.
# Leave room for concurrent trace verification, compression and builds.
PER_RUN_MIB = 2240
RESERVE_MIB = 8192


def capacity(active, limit, reserve=RESERVE_MIB):
    if active >= limit:
        return limit
    info = Path("/proc/meminfo")
    if not info.exists():
        return limit
    available = next(
        int(line.split()[1]) // 1024
        for line in info.read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    # An already submitted restore can take minutes to touch all of memory.
    # Subtract its outstanding allocation before admitting another wave.
    resident = 0
    for path in Path("/proc/self/task").glob("*/children"):
        try:
            children = path.read_text().split()
        except (ProcessLookupError, FileNotFoundError):
            continue
        for pid in children:
            child = Path("/proc") / pid
            try:
                if (child / "comm").read_text().strip().endswith(".opt"):
                    resident += int((child / "statm").read_text().split()[1])
            except (ProcessLookupError, FileNotFoundError):
                continue
    allocated = resident * os.sysconf("SC_PAGE_SIZE") // (1024 * 1024)
    future = max(0, active * PER_RUN_MIB - allocated)
    free = max(0, available - reserve - future)
    return min(limit, active + free // PER_RUN_MIB)


def paced(pool, fn, jobs, limit, *, priority=False, expand=None):
    """Yield the input and result together as simulations finish.

    A short calibration batch can take the next slots ahead of a large
    sweep, leaving room for host I/O and the running simulations.
    """
    pending = iter(jobs)
    running = {}
    submitted = 0
    reserve = RESERVE_MIB - PER_RUN_MIB if priority else RESERVE_MIB
    while running or submitted < len(jobs):
        if expand:
            path, n = expand
            if path.is_file() and "PASS" in path.read_text().splitlines():
                limit, expand = n, None
        cap = capacity(len(running), limit, reserve)
        while len(running) < cap and submitted < len(jobs):
            job = next(pending)
            running[pool.submit(fn, *job)] = job
            submitted += 1
        if not running:
            time.sleep(10)
            continue
        for f in wait(running, timeout=10, return_when=FIRST_COMPLETED).done:
            yield running.pop(f), f.result()
