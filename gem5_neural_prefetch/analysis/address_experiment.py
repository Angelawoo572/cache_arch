"""Select the candidate-list policy on early suffixes, then replay the later windows."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import ceil, log2

import numpy as np
from address_data import CFG, DATA, EARLY, KEY, LATER, OUT, SEEDS, write
from address_model import Spec, cost, fit, save
from address_replay import Window
from address_runtime import build
from address_search import FITS


def load(key, seed):
    return json.loads((FITS / f"{key}_{seed}.json").read_text())


def policy(k, depth):
    # One winner per trigger. Assume parallel comparisons with the recent line
    # tags. Wider histories require another reduction step per factor of eight.
    extra = ceil(log2(depth + 1) / 3) if depth else 0
    return {
        "k": k,
        "depth": depth,
        "extra": extra,
        "filter_bits": depth * 42 + depth.bit_length() + max(0, k - 1) * 8,
    }


def policies(width):
    yield policy(1, 0)
    for depth in (4, 16, 32):
        for k in (1, 2, 4, 8):
            if k <= width:
                yield policy(k, depth)


def evaluate(t, name, seed, mode, q, info, p, record=False):
    lat = info["latency"] + p["extra"]
    pred, counts = t.issue(q, info["ii"], lat, mode, p["k"], p["depth"])
    if record:
        pred.tofile(DATA / t.w / f"{name}_{seed}.i8")
    out = []
    for s in t.outcomes:
        match = pred[s.a] == s.delta
        out.append(
            dict(
                window=t.w,
                name=name,
                seed=seed,
                mode=mode,
                **p,
                ii=info["ii"],
                latency=lat,
                **counts,
                **s.measure(match, True),
            )
        )
    return out, pred


def evaluate_dev(w):
    chosen = json.loads((OUT / "chosen.json").read_text())
    t = Window(w)
    cases = []
    for seed in SEEDS:
        m = load(chosen["network"], seed)
        info = cost(Spec(**m["spec"]))
        q = t.predict(m, k=8, verify=True)
        for p in policies(q.shape[1]):
            for mode in ["parallel", "matched"]:
                rows, _ = evaluate(t, "neural", seed, mode, q, info, p)
                cases.extend(rows)
        # Identical learned vocabulary with its training-frequency ordering only.
        if seed == SEEDS[0]:
            assert m["spec"]["output"] == "frequent", (
                "A new output family needs its own frequency control"
            )
            q = np.broadcast_to(np.asarray(m["delta"][: q.shape[1]], "i1"), q.shape)
            for p in policies(q.shape[1]):
                rows, _ = evaluate(t, "frequency", 0, "parallel", q, {"ii": 1, "latency": 0}, p)
                cases.extend(rows)
    print("selection", w, flush=True)
    return cases


def choose(pool):
    rows = [r for part in pool.map(evaluate_dev, EARLY) for r in part]
    write("list_windows", rows)
    group = defaultdict(list)
    for r in rows:
        group[r["name"], r["mode"], r["k"], r["depth"]].append(r)
    stats = []
    for (name, mode, k, depth), rs in group.items():
        n = 2 * len({r["seed"] for r in rs})
        stats.append(
            dict(
                name=name,
                mode=mode,
                **policy(k, depth),
                **{
                    j: sum(r[j] for r in rs) / n
                    for j in ["proposed", "net", "net_ticks", "lost", "gained", "ready"]
                },
                selected=0,
            )
        )
    decision = {}
    for name in ("neural", "frequency"):
        best = max(
            [r for r in stats if r["name"] == name and r["mode"] == "parallel"],
            key=lambda r: (r["net_ticks"], r["net"], -r["proposed"], -r["filter_bits"]),
        )
        best["selected"] = 1
        decision[name] = policy(best["k"], best["depth"])
        print("list", best, flush=True)
    write("list_selection", stats)
    chosen = json.loads((OUT / "chosen.json").read_text())
    m = load(chosen["network"], CFG["seed"])
    s = Spec(**m["spec"])
    for seed in SEEDS:
        assert fit(s, seed) == load(chosen["network"], seed)
        save(OUT / "models" / f"offset_{seed}.json", load(chosen["network"], seed))
    save(
        OUT / "predictor.json",
        {"gate": KEY, "seed": CFG["seed"], "model": m, "cost": cost(s), "decision": decision},
    )
    return decision


def refit(task):
    chosen = json.loads((OUT / "chosen.json").read_text())
    alg, seed = task
    spec = Spec(**load(chosen["network"], seed)["spec"])
    m = fit(spec, seed, alg)
    save(FITS / f"omit_{alg}_{seed}.json", m)
    return {"omit": alg, "seed": seed, "vocabulary": " ".join(map(str, m["delta"]))}


def later(w):
    chosen = json.loads((OUT / "chosen.json").read_text())
    setup = json.loads((OUT / "predictor.json").read_text())
    t = Window(w)
    cases = []
    pairs = []
    coverage = []
    audit = []
    one = policy(1, 0)
    cheap = {"ii": 1, "latency": 0}
    active = setup["decision"]["neural"]

    def record(name, seed, mode, q, c, p, cache=False):
        rows, pred = evaluate(t, name, seed, mode, q, c, p, cache)
        cases.extend(rows)
        return pred

    const = np.full((t.count, 1), int(chosen["constant"]), "i1")
    base = record("constant", 0, "parallel", const, cheap, one)
    for depth, q in t.tables.items():
        record("table" + str(depth), 0, "parallel", q[:, None], cheap, one)
    options = np.broadcast_to(
        np.asarray(setup["model"]["delta"], "i1"), (t.count, len(setup["model"]["delta"]))
    )
    freq = record("frequency", 0, "parallel", options, cheap, setup["decision"]["frequency"])
    paired = record("same_list", 0, "parallel", options, setup["cost"], active)
    for s in t.outcomes:
        coverage.append(dict(window=w, name="all_valid_lines", seed=0, k=0, **s.upper()))
    for seed in SEEDS:
        for name, key in [
            ("neural", chosen["network"]),
            ("unseen", "omit_" + w.split("_")[1]),
            ("wide", chosen["matched"]),
        ]:
            m = load(key, seed)
            c = cost(Spec(**m["spec"]))
            # Every final score is checked against a second implementation.
            q = t.predict(m, 8 if name != "wide" else 1, verify=True)
            audit.append(
                {
                    "window": w,
                    "name": name,
                    "seed": seed,
                    "rows": len(q),
                    "scores": len(q) * len(m["b1"]),
                    "mismatch": 0,
                }
            )
            use = active if name != "wide" else one
            predict = record(name, seed, "parallel", q, c, use, name == "neural")
            if name != "unseen":
                record(name, seed, "matched", q, c, use)
            if name != "neural":
                continue
            record(name, seed, "serial", q, c, use)
            record("first_rank", seed, "parallel", q, c, one)
            for s in t.outcomes:
                actual = s.hit(predict[s.a] == s.delta)
                for control, v in [("constant", base), ("frequency", freq), ("same_list", paired)]:
                    prev = s.hit(v[s.a] == s.delta)
                    g, lost = actual & ~prev, prev & ~actual
                    pairs.append(
                        {
                            "window": w,
                            "seed": seed,
                            "service": s.service,
                            "control": control,
                            "gained": int(g.sum()),
                            "lost": int(lost.sum()),
                            "net": int(g.sum() - lost.sum()),
                            "net_ticks": int(s.ticks[g].sum()) - int(s.ticks[lost].sum()),
                        }
                    )
                for k in (1, 2, 4, 8):
                    if k > q.shape[1]:
                        continue
                    match = (q[s.a, :k] == s.delta[:, None]).any(1)
                    coverage.append(
                        dict(window=w, name="rank_union", seed=seed, k=k, **s.measure(match, True))
                    )
            # Keep ports and all other work fixed while varying the extra delay.
            for add in (1, 2, 4, 8, 16):
                record(
                    "delay" + str(add),
                    seed,
                    "parallel",
                    q,
                    dict(c, latency=c["latency"] + add),
                    use,
                )
    print("later", w, flush=True)
    return cases, pairs, coverage, audit


def main(args):
    build()
    with ProcessPoolExecutor(args.jobs) as pool:
        if args.phase in ("all", "dev"):
            choose(pool)
        if args.phase in ("all", "later"):
            algs = sorted({w.split("_")[1] for w in LATER})
            write("transfer_fits", pool.map(refit, [(k, s) for k in algs for s in SEEDS]))
            result = list(pool.map(later, LATER))
            for i, file in enumerate(["windows", "pairs", "rank_union", "audit"]):
                write(file, [r for batch in result for r in batch[i]])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--phase", choices=["all", "dev", "later"], default="all")
    main(p.parse_args())
