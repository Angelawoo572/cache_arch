"""Can an address encoder finish before the original handoff?

Only admitted, positive C samples enter this diagnostic. The full history
is recomputed for every query. Even the parallel case assumes no other job
uses the arithmetic lanes. Counts are upper estimates for this execution
model and exclude extra delays for nonlinearities and top-k selection.
"""

import address_temporal as model
import numpy as np
from address_data import DATA, DELTA, EARLY, FROZEN, LATER, ROW, samples
from address_temporal_order import load_image


def lead(split):
    rows = []
    for win in EARLY if split == "dev" else LATER:
        d = DATA / win
        ids = np.load(d / (split + "_credit.npz"))["ids"]
        anchors = np.memmap(d / "rows.bin", dtype=ROW, mode="r")[ids]
        rows.append(anchors["slot"].astype("i8") - anchors["at"])
    return np.concatenate(rows)


def delay(cycles, timing, gate):
    # Two lookup cycles, one offset add, three translation and one handoff.
    fixed = 2 + 1 + 3 + 1
    if timing == "parallel":
        return fixed + max(gate, cycles)
    if timing == "serial":
        return fixed + gate + cycles
    raise ValueError(timing)


def top_choices(x, h, prior, images, selected):
    yield "prior", 0, 0, np.full(len(x), prior, dtype="i4")
    for r in selected:
        for seed in model.CONFIG["replicas"][: int(r["seeds"])]:
            shape, layers = load_image(images, r["arch"], seed)
            z = model.infer(shape, layers, x, h)
            yield shape.arch, seed, int(r["mac_cycles"]), z.argmax(1)


def measure(split, images, selected, prior):
    data = samples(split)
    x, h, y = [data[k] for k in ("x", "seq", "y")]
    gap = lead(split)
    gate = FROZEN["gate"]["decision"]
    assert len(gap) == len(x) and np.all(gap >= delay(0, "serial", gate))
    idx = np.arange(len(x))
    nonpr = np.char.find(data["window"], "_pr_") < 0
    published = {(r["arch"], int(r["seed"])): r for r in model.read(split)}
    for arch, seed, cycles, top in top_choices(x, h, prior, images, selected):
        raw = y[idx, top]
        if arch != "prior":
            ref = published[arch, seed]
            assert float(ref["credit1"]) == raw.sum(dtype="d") / y.sum(dtype="d")
        for scope, mask in [("all", np.ones(len(y), bool)), ("nonPR", nonpr)]:
            total = y[mask].sum(dtype="d")
            best = y[mask].max(1).sum(dtype="d")
            for timing in ["parallel", "serial"]:
                threshold = delay(cycles, timing, gate)
                fit = gap[mask] >= threshold
                earned = raw[mask] * fit
                yield {
                    "split": split,
                    "scope": scope,
                    "arch": arch,
                    "seed": seed,
                    "prior_delta": int(DELTA[prior]) if arch == "prior" else "",
                    "timing": timing,
                    "mac_cycles": cycles,
                    "minimum_lead": threshold,
                    "events": len(fit),
                    "on_time": int(fit.sum()),
                    "fraction": float(fit.mean()),
                    "top1": float((earned > 0).mean()),
                    "credit1": float(earned.sum(dtype="d") / total),
                    "utility": float(earned.sum(dtype="d") / best),
                }


def main():
    selected = [r for r in model.read("sweep") if int(r["selected"])]
    images = model.read("weights")
    # A single constant displacement chosen from training credit only.
    prior = samples("train")["y"].sum(0, dtype="d").argmax()
    rows = [r for split in ("dev", "test") for r in measure(split, images, selected, prior)]
    model.write("timing", rows)
    for r in rows:
        if r["split"] == "test" and r["scope"] == "all" and r["seed"] in (0, model.CONFIG["seed"]):
            print(r["arch"], r["timing"], r["on_time"], "/", r["events"], "in time")


if __name__ == "__main__":
    main()
