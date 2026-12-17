"""Put the matched conventional engines and the internal control on one scale."""

import csv
from pathlib import Path
from statistics import geometric_mean, mean, stdev

ROOT = Path("measurement")
GROUPS = ROOT / "brain/groups"


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def calculate():
    head = read(GROUPS / "head.csv")
    runs = [r for r in head if r["arm"] in ("fast", "fixed", "conventional")]
    runs.extend(
        r for r in read(ROOT / "brain/dual/later.csv") if r["arm"] in ("rules", "root_broad")
    )
    base = {(r["window"], r["arm"], int(r["seed"])): r for r in runs}
    assert len(base) == len(runs)
    no_pf = {}
    for r in read(ROOT / "traversal/results/windows.csv"):
        w = r["workload"] + "__o" + r["offset"]
        if r["arm"] == "nopf" and (w, "fast", 0) in base:
            f = base[w, "fast", 0]
            assert (r["instructions"], r["loads"]) == (f["roi_insts"], f["load_commits"])
            assert no_pf.setdefault(w, float(r["ipc"])) == float(r["ipc"])
    seeds = sorted({s for w, a, s in base if a == "fixed"})
    windows = [r["window"] for r in read(GROUPS / "membership.csv")]
    assert set(windows) == set(no_pf) and len(windows) == 8 and len(seeds) == 5
    obs = []
    for scope in ["all", *windows]:
        chosen = windows if scope == "all" else [scope]
        fits = []
        for s in seeds:
            ipc = {"nopf": geometric_mean(no_pf[w] for w in chosen)}
            for k in ("fast", "conventional", "fixed", "root_broad", "rules"):
                seed = 0 if k in ("fast", "conventional") else s
                batch = [base[w, k, seed] for w in chosen]
                for r in batch:
                    assert int(r["roi_insts"]) == 20_000_000 and int(r["warmup"]) == 5_000_000
                    assert r["load_commits"] == base[r["window"], "fast", 0]["load_commits"]
                ipc[k] = geometric_mean(float(v["ipc"]) for v in batch)
            record = {a + "_index": 100 * u / ipc["fast"] for a, u in ipc.items()}
            for a, b in [
                ("fast", "nopf"),
                ("conventional", "fast"),
                ("fixed", "fast"),
                ("fixed", "conventional"),
                ("fixed", "rules"),
                ("rules", "fixed"),
                ("rules", "conventional"),
                ("root_broad", "conventional"),
            ]:
                record[a + "_vs_" + b] = 100 * (ipc[a] / ipc[b] - 1)
            fits.append(record)
        line = dict(window=scope)
        for k in fits[0]:
            line[k] = mean(r[k] for r in fits)
            line[k + "_sd"] = stdev(r[k] for r in fits)
        obs.append(line)
    return obs


def write(target, rows):
    out = csv.DictWriter(target, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)


if __name__ == "__main__":
    data = calculate()
    with (GROUPS / "baselines.csv").open("w") as f:
        write(f, data)
