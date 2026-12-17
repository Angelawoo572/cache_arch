"""Read live, per-load outcomes and verify their alignment with the Fast trace."""

import numpy as np
from brain_coverage import EVENT, STUDY
from trace_io import read_trace

NAMES = ("timely", "late", "miss", "other")


def live(record, ref):
    path = STUDY / record["run"] / "m5out/outcomes.bin"
    data = read_trace(path, EVENT)
    check_live(ref, data)
    return data["outcome"].copy()


def check_live(ref, data):
    if len(data) != len(ref):
        raise ValueError("unequal stream lengths")
    for start in range(0, len(ref), 524288):
        block = slice(start, start + 524288)
        events = data[block]
        bad = (events["pc"] != ref[block, 0]) | (events["va"] != ref[block, 1])
        if bad.any():
            raise ValueError(f"PC or VA changed at ordinal {start + int(np.argmax(bad))}")
        if (events["outcome"] > 3).any():
            raise ValueError("invalid live outcome")
