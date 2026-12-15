"""Fixed-cost logging replay for the distance head, before queue contention."""

import subprocess
from collections import defaultdict
from statistics import mean, stdev

import numpy as np
from advance_train import credit, evaluate, scores
from plan_io import EARLY, LATER, RAW, ROOT, STEPS, read, write
from plan_targets import records, windows

HARNESS = """#include "advance_model.hh"
#include <iostream>
int main(int argc,char** argv) {
    if(argc!=2)return 1;
    Advance model;
    model.load(argv[1]);
    std::array<int8_t,24> x{};
    while(std::cin.read(reinterpret_cast<char*>(x.data()),x.size())){
        auto y=model.score(x.data());
        std::cout.write(reinterpret_cast<char*>(y.data()),sizeof(y));
    }
}
"""


def load(file):
    fields = np.array((ROOT / file).read_text().split(), "i")
    n, h = fields[:2]
    idx = fields[2 : n + 2]
    a, b, c, d = np.split(fields[n + 2 :], np.cumsum([n * h, h, h * 10]))
    return idx, [a.reshape(n, h), b, c.reshape(h, -1), d]


def tally(y, number, mode, seed, w):
    valid = number >= 0
    sel = number[valid]
    k = np.flatnonzero(valid)
    gain = y[k, sel]
    total = float(y[:, :-1].sum(dtype=np.float64))
    got = float(gain.sum(dtype=np.float64))
    return dict(
        method=mode,
        seed=seed,
        window=w,
        offers=len(y),
        launches=len(k),
        credit=got,
        total=round(total),
        any_timely=int((gain > 0).sum()),
        **{f"step_{step}": int(np.count_nonzero(sel == j)) for j, step in enumerate(STEPS)},
    )


def one(w, path, models):
    e, y, good = records(w)
    _, mask = windows(w, e["at"])
    x = e["x"][mask].copy()
    ids = y["id"][mask]
    a = credit(ids, good[mask])
    x[:, 21] = 0
    steps = np.arange(len(x))

    def event(picks, mode, seed):
        item = tally(a, picks, mode, seed, w)
        valid = (picks >= 0) & (a[steps, picks] > 0)
        item["unique"] = len(np.unique(ids[steps[valid], picks[valid]]))
        return item

    for k, d in enumerate(STEPS):
        yield event(np.full(len(x), k), f"fixed_{d}", 0)
    for row in models:
        omitted = row.get("omit", "")
        if omitted and omitted != w.split("_")[1]:
            continue
        idx, p = load(row["file"])
        z = scores(p, x[:, idx])
        # C++ and NumPy use separate projection and activation routines.
        # Include nonzero waits as a check of the feature mapping.
        data = x[::64].copy()
        data[:, 21] = 127
        result = subprocess.check_output([path, ROOT / row["file"]], input=data.tobytes())
        assert np.array_equal(np.frombuffer(result, "<i4").reshape(-1, 10), z[::64])
        chosen = z[:, :-1].argmax(1)
        valid = z[steps, chosen] - z[:, -1] >= int(row["cut"])
        tag = "omit" if omitted else "full"
        for fire, key in ((valid, tag), (np.ones(len(x), bool), tag + "_force")):
            item = event(np.where(fire, chosen, -1), key, row["seed"])
            if key == tag:
                old = evaluate(p, (x[:, idx], a), int(row["cut"]))
                assert item["launches"] == old["launches"] and np.isclose(
                    item["credit"], old["credit"]
                )
            yield item


def summary(rows):
    d = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for r in rows:
        cell = d[r["method"]][r["seed"]]
        for key, v in r.items():
            if key not in ("seed", "method", "window"):
                cell[key] += v
    for name, seeds in d.items():
        stats = {"method": name, "replicas": len(seeds)}
        for key in next(iter(seeds.values())):
            vals = [z[key] for z in seeds.values()]
            stats[key] = mean(vals)
            if key in ("credit", "launches", "unique"):
                stats[key + "_sd"] = stdev(vals) if len(vals) > 1 else 0
        yield stats


def census(w):
    e, y, g = records(w)
    for split, mask in zip(
        ("train", "dev") if w in EARLY else ("", "later"), windows(w, e["at"]), strict=True
    ):
        if not split:
            continue
        ids = y["id"][mask]
        good = g[mask]
        yield dict(
            window=w,
            split=split,
            offers=len(ids),
            any_timely=int(good.any(1).sum()),
            unique=len(np.unique(ids[good])),
            **{f"step_{step}": int(good[:, j].sum()) for j, step in enumerate(STEPS)},
        )


def main():
    path = RAW / "test_advance"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=undefined",
            "-fsanitize-undefined-trap-on-error",
            "-D_GLIBCXX_ASSERTIONS",
            "-Ianalysis",
            "-x",
            "c++",
            "-",
            "-o",
            path,
        ],
        input=HARNESS,
        text=True,
        check=True,
    )
    models = read("advance/selected") + read("advance/omit")
    rows = []
    for w in LATER:
        rows.extend(one(w, path, models))
        print(w, flush=True)
    write("advance/later", rows)
    write("advance/aggregate", summary(rows))
    write("advance/data", [r for w in EARLY + LATER for r in census(w)])
    print("PASS")


if __name__ == "__main__":
    main()
