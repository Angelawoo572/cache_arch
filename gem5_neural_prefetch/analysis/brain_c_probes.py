"""Refit the selected shape with matched initial weights and one input zeroed."""

import argparse
import itertools
import json
import multiprocessing as mp

from address_data import SEEDS
from brain_c_data import OUT
from brain_c_fit import FEATURES
from brain_c_train import KNOBS, PREFIX, csvwrite, detail, init, run

NAMES = (
    "edge",
    "current_need",
    "late",
    "service",
    "interval",
    "gap_age",
    "gap_count",
    "late_count",
    "stride",
    "spp",
    "line_step",
    "page",
    "depth",
    "line_run",
    "width",
    "byte_offset",
    "root_step",
    "negative",
    "support",
    "direct",
    "bitmap",
    "shift",
    "root_lead",
    "consumer_depth",
    "consumer_interval",
    "consumer_service",
    "consumer_gap",
    "consumer_late",
    "consumer_stride",
    "consumer_spp",
    "consumer_age",
    "consumer_gap_age",
)


def mask(arg):
    vector, seed, idx = arg
    if idx is not None:
        # Temporarily mask the matching input in both passes by remapping
        # the feature to a zero training/development column. The independent
        # legality test always reads column zero.
        from brain_c_train import DEV

        x, wt = PREFIX[seed]
        x = x.copy()
        base = DEV["rows"]
        old = FEATURES[vector[0]]
        alt = next(i for i in range(1, 32) if i not in old)
        DEV["rows"] = base.copy()
        DEV["rows"]["x"][:, alt] = 0
        FEATURES[vector[0]] = [alt if i == idx else i for i in old]
        x["x"][:, alt] = 0
        PREFIX[seed] = (x, wt)
        rec = detail(run((vector, seed)))
        PREFIX[seed] = (original[seed][0], wt)
        FEATURES[vector[0]] = old
        DEV["rows"] = base
    else:
        rec = detail(run((vector, seed)))
    return dict(mask="none" if idx is None else NAMES[idx], **rec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    init("full")
    original = PREFIX.copy()
    sel = json.loads((OUT / "selected.json").read_text())
    vector = tuple(sel[k] for k in KNOBS)
    probes = list(itertools.product([vector], SEEDS, [None, *FEATURES[sel["features"]]]))
    for name, values in [
        ("label", ["binary"]),
        ("quantile", [25, 75]),
        ("lr", [0.003]),
        ("epochs", [6]),
    ]:
        for value in values:
            variant = tuple(value if k == name else sel[k] for k in KNOBS)
            probes.extend(itertools.product([variant], SEEDS, [None]))
    with mp.get_context("fork").Pool(args.jobs) as pool:
        csvwrite("probes", pool.map(mask, probes, chunksize=1))
