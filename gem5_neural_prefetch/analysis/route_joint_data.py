"""Pair local queries with prior B offers to the same consumer, before sampling."""

import argparse
import subprocess

import numpy as np
from address_data import EARLY, FROZEN, LATER, SEEDS
from route_data import ROWS
from route_trials import OUT, ROOT, WORK, read, write

BANK = WORK / "joint"
RESULT = OUT / "joint"
HIST = np.dtype([("tokens", "i1", (4, 8)), ("valid", "u1", 4)])


def extract(index, w, early):
    examples = {}
    if early:
        for split in (0, 1):
            file = WORK / f"local_{index}_{split}.npy"
            if file.exists():
                examples[split] = np.load(file)
    else:
        # Match the earlier calibration sampling rate and apply no positive enrichment.
        full = np.memmap(WORK / (w + ".targets"), ROWS, "r")
        valid = np.flatnonzero(full["lane"] == 0)
        cap = max(
            int(r["rows"])
            for r in read(OUT / "sample.csv")
            if r["head"] == "local" and r["split"] == "1"
        )
        pos = np.random.default_rng([SEEDS[0], index]).choice(
            valid, min(cap, len(valid)), replace=False
        )
        sample = full[np.sort(pos)].copy()
        assert (sample["split"] == 1).all() and sample["target"].max(initial=0) < 1 << 28
        sample["target"][sample["target"] > 0] += index << 28
        examples[2] = sample
    ids = np.concatenate([x["query"] for x in examples.values()])
    assert (ids[1:] > ids[:-1]).all()
    ids.tofile(BANK / (w + ".queries"))
    delay = int((ROOT / "c/models" / f"full_{SEEDS[0]}.txt").read_text().splitlines()[0].split()[5])
    out = subprocess.check_output(
        [
            BANK / "history",
            WORK / w,
            BANK / (w + ".queries"),
            BANK / (w + ".hist"),
            str(delay),
            str(FROZEN["horizon"]),
        ],
        text=True,
    )
    offers, drops, n = map(int, out.split())
    history = np.fromfile(BANK / (w + ".hist"), HIST)
    assert n == len(ids) == len(history)
    results = []
    at = 0
    for split, e in examples.items():
        h = history[at : at + len(e)]
        at += len(e)
        valid = h["valid"].astype(bool)
        assert not np.any(valid[:, :-1] & ~valid[:, 1:])
        positive = e["target"] != 0
        np.savez(BANK / f"{index}_{split}.npz", examples=e, hist=h["tokens"], valid=valid)
        count = valid.sum(1)
        results.append(
            {
                "window": w,
                "split": split,
                "samples": len(e),
                "offers_window": offers,
                "dropped_window": drops,
                "with_history": int((count > 0).sum()),
                "multiple": int((count > 1).sum()),
                "positive": int(positive.sum()),
                "positive_history": int((positive & (count > 0)).sum()),
                "positive_multiple": int((positive & (count > 1)).sum()),
            }
        )
    print(w, n, offers, drops, flush=True)
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--later", action="store_true")
    late = cli.parse_args().later
    BANK.mkdir(exist_ok=True)
    RESULT.mkdir(exist_ok=True)
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "analysis/route_joint_stream.cc",
            "-o",
            BANK / "history",
        ],
        check=True,
    )
    records = [r for i, w in enumerate(LATER if late else EARLY) for r in extract(i, w, not late)]
    write(RESULT / ("later.csv" if late else "early.csv"), records)


if __name__ == "__main__":
    main()
