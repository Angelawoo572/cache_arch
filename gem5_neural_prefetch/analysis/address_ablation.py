"""Retrain with one feature removed or a new target. Keep every other choice fixed."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from address_data import DATA, EARLY, LABELS, LATER, OUT, SEEDS, write
from address_model import Spec, fields, pack, train
from address_replay import Window
from address_runtime import build


def variants(s):
    yield "base", "all", s, None
    for k in fields(s.inputs):
        yield "drop", k, s, k
    for k in LABELS:
        if k != s.label:
            yield "target", k, replace(s, label=k), None


def refit(task):
    group, k, s, mask, seed = task
    _ep, p, vocab = next(train(s, seed, mask=mask))
    m = pack(s, p, vocab)
    if mask is not None:
        # A masked channel has zero contribution even on the original input.
        m["w0"][m["names"].index(mask)] = [0] * s.hidden
    if group == "base":
        assert m == json.loads((OUT / "models" / f"offset_{seed}.json").read_text())
    return group, k, seed, m


def replay(w):
    fit = json.loads((OUT / "predictor.json").read_text())
    models = json.loads((DATA / "ablation.json").read_text())
    t = Window(w)
    c = fit["cost"]
    p = fit["decision"]["neural"]
    out = []
    for group, k, seed, m in models:
        q = t.predict(m, p["k"])
        pred, r = t.issue(q, c["ii"], c["latency"] + p["extra"], "parallel", p["k"], p["depth"])
        if group == "base" and w in LATER:
            assert np.array_equal(pred, np.fromfile(DATA / w / f"neural_{seed}.i8", "i1"))
        for obs in t.result(pred):
            out.append(
                dict(
                    split="dev" if w in EARLY else "later",
                    window=w,
                    group=group,
                    variant=k,
                    seed=seed,
                    vocabulary=" ".join(map(str, m["delta"])),
                    proposed=r["proposed"],
                    **obs,
                )
            )
    print(w, flush=True)
    return out


def main(jobs):
    build()
    s = Spec(**json.loads((OUT / "predictor.json").read_text())["model"]["spec"])
    with ProcessPoolExecutor(jobs) as pool:
        m = list(pool.map(refit, [(*r, i) for r in variants(s) for i in SEEDS]))
        (DATA / "ablation.json").write_text(json.dumps(m))
        write("ablation", [v for part in pool.map(replay, EARLY + LATER) for v in part])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=10)
    main(p.parse_args().jobs)
