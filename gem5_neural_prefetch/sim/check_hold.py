"""Short gem5 integration check for the optional load-readiness intervention."""

import os

import numpy as np
from brain_coverage import EVENT
from hold_design import stream
from hold_trials import CONTROL, RAW
from online_runs import STUDY, digest, request, run, windows


def capture(mode):
    # A test fixture, excluded from all benchmark comparisons.
    j = request(windows()[0], CONTROL, 25000, 100000)
    j.update(hold=str(mode), outcomes="head_wait_and_private", rob_and_fills=True)
    if mode != "observe":
        j["sha256"][str(mode)] = digest(mode)
    r = run(j, "hold_check")
    path = STUDY / r["run"] / "m5out"
    return r, stream(r, "hold", 4), np.fromfile(path / "outcomes.bin", EVENT)


def main():
    os.environ.update(NP_LOG_ROB="1", NP_LOG_OUTCOMES="1")
    RAW.mkdir(exist_ok=True, parents=True)
    r, x, y = capture("observe")
    ids = np.flatnonzero((x[:, 3] & 7) == 7)
    ids = ids[len(ids) // 4 : -len(ids) // 4 : 4]
    assert len(ids) > 0
    plan = np.empty((len(ids), 4), "<u8")
    plan[:, 0], plan[:, 1], plan[:, 2] = ids, y["pc"][ids], y["va"][ids]
    for cycles in (0, 1, 16):
        plan[:, 3] = cycles
        file = RAW / f"smoke_{cycles}.bin"
        plan.tofile(file)
        trial, data, demand = capture(file)
        assert trial["hold_planned"] == len(ids)
        for k in ("pc", "va"):
            np.testing.assert_array_equal(y[k], demand[k])
        if not cycles:
            np.testing.assert_array_equal(x[:, :3], data[:, :3])
            np.testing.assert_array_equal(y, demand)
            for k in ("online_ticks", "dram_bytes", "rob_zero", "rob_pending"):
                assert trial[k] == r[k]
        else:
            used = data[:, 2] != 0
            assert used.sum() == trial["hold_applied"] > 0
            assert (data[used, 2] == cycles).all()
            assert (data[used, 1] >= data[used, 0] + cycles).all()
            assert trial["hold_applied"] + trial["hold_missed"] == len(ids)
        print(
            "delay",
            cycles,
            "applied",
            trial["hold_applied"],
            "missed",
            trial["hold_missed"],
            "cycles",
            trial["cycles"],
            flush=True,
        )


if __name__ == "__main__":
    main()
