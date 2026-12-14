"""Sensitivity to parallel hardware and translation delay at fixed handoffs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from address_data import CFG, FROZEN, LATER, OUT, SEEDS, write
from address_model import Spec, cost
from address_replay import Window
from address_runtime import build, capacity, choose


def measure(w):
    t = Window(w)
    setup = json.loads((OUT / "predictor.json").read_text())
    p = setup["decision"]["neural"]
    selected = Spec(**setup["model"]["spec"])
    rows = []
    crossed = (t.line % 64).astype("i2")
    timing = json.loads((OUT.parent / "triggers/design.json").read_text())
    base = 2 + FROZEN["gate"]["decision"] + 1 + timing["reference"]["translation"] + 1
    extra = max(timing["translation_cycles"]) - timing["reference"]["translation"]
    for seed in SEEDS:
        m = json.loads((OUT / "models" / f"offset_{seed}.json").read_text())
        q = t.predict(m, k=p["k"])
        for lanes in [8, 16, 32, 64]:
            c = cost(selected, lanes)
            ready = t.ready(c["ii"], c["latency"] + p["extra"])
            queries = capacity(t.clock, c["ii"]).sum()
            chosen = choose(t.line, q, ready, p["depth"])
            for slow in [0, extra] if lanes == CFG["mac_lanes"] else [0]:
                cross = (crossed + chosen >= 64) | (crossed + chosen < 0)
                miss = cross & (t.slot - t.at < base + slow)
                pred = np.where(miss, 0, chosen)
                for r in t.result(pred):
                    rows.append(
                        dict(
                            window=w,
                            seed=seed,
                            lanes=lanes,
                            service_mode="cross" if slow else "base",
                            translation_extra=slow,
                            query_cycles=c["latency"] + p["extra"],
                            ii=c["ii"],
                            queries=queries,
                            macs=queries * c["macs"],
                            ready=ready.sum(),
                            proposals=np.count_nonzero(pred),
                            lost_slot=miss.sum(),
                            **r,
                        )
                    )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=8)
    build()
    with ProcessPoolExecutor(parser.parse_args().jobs) as pool:
        write("budget", [r for group in pool.map(measure, LATER) for r in group])
