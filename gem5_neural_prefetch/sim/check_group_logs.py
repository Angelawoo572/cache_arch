"""Repeat one intact run through zstd and check every uncompressed byte."""

import hashlib
import os

from group_trials import OUT, SEEDS, STUDY, prepare, read, run, write
from trace_io import STREAMS, read_trace


def main():
    os.environ.update(NP_LOG_ROB="1", NP_LOG_OUTCOMES="1")
    ref = min(
        (r for r in read(OUT / "head.csv") if r["arm"] == "fixed" and int(r["seed"]) == SEEDS[0]),
        key=lambda r: float(r["cycles"]),
    )
    job = prepare("head", "fixed", SEEDS[0], ref["window"])
    job["log_codec"] = "zstd"
    actual = run(job, "groups_compression")
    for key in ("roi_insts", "online_ticks", "dram_bytes", "load_wait_ticks", "rob_pending"):
        assert int(ref[key]) == actual[key]
    results = []
    for stream in STREAMS:
        paths = [STUDY / r["run"] / "m5out" / (stream + ".bin") for r in (ref, actual)]
        before, after = [hashlib.sha256(read_trace(p, "u1")).hexdigest() for p in paths]
        assert before == after
        results.append(
            {
                "window": ref["window"],
                "stream": stream,
                "original": paths[0].stat().st_size,
                "compressed": paths[1].with_suffix(".bin.zst").stat().st_size,
                "sha256": after,
            }
        )
        print(stream, after, flush=True)
    write(OUT / "compression.csv", results)


if __name__ == "__main__":
    main()
