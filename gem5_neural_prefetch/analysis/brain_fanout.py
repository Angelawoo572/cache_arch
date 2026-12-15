"""Explain losses between consumer discovery and producer launch on the frozen Fast traces."""

import argparse
import csv
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from typed_b_eval import DELAY
from warning_extract import FAST

STUDY = Path(__file__).resolve().parents[1]
M = STUDY / "measurement"
OUT = M / "brain/fanout"
SEED = json.loads((M / "neural/design.json").read_text())["seed"]
FIELDS = {
    "site": "rank distance consumers recent in_history offered ambiguous denied rejected outranked selected cached full admitted blocked duplicate writes stable_writes crossings producers stable_reads alternate eligible second added removed dual",
    "lead": "rank table lead plans in_time roots lines gaps timely exact original d32 projected unbounded",
    "audit": "loads mac queries dropped full rejected cached unscaled scaled bitmap",
    "rival": "producer prior incoming decrements replaced eligible_instead",
}


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    if not rows:
        return
    with (OUT / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def targets(window):
    result = {}
    for r in read(M / "traversal/results/sites.csv"):
        if r["arm"] != FAST or not r["producer_pc"]:
            continue
        if r["workload"] + "__o" + r["offset"] != window:
            continue
        result[int(r["rank"])] = {
            k: r[k]
            for k in [
                "consumer_pc",
                "producer_pc",
                "shift",
                "base",
                "residual_now",
                "share_of_residual_stall",
            ]
        }
    return result


def check(w, seed, actual):
    control = [
        r
        for r in read(M / "brain/b/later.csv")
        if r["window"] == w and r["image"] == f"full_{seed}" and r["mode"] == "0"
    ]
    assert len(control) == 3
    for r in control:
        for key in ["loads", "mac", "queries", "dropped", "full", "rejected", "cached"]:
            assert int(r[key]) == actual[key], (w, key, r[key], actual[key])
        kind = ["unscaled", "scaled", "bitmap"][int(r["form"])]
        assert int(r["plans"]) == actual[kind], (w, kind, r["plans"], actual[kind])


def run(meta, binary, seed):
    w = meta["window"]
    sites = targets(w)
    data = ""
    for rank, t in sites.items():
        prod, cons, shift, base = [
            int(t[name], 0) for name in ["producer_pc", "consumer_pc", "shift", "base"]
        ]
        data += f"{rank} {prod} {cons} {shift} {base % (1 << 64)}\n"
    result = subprocess.run(
        [
            binary,
            M / f"brain/b/models/full_{seed}.txt",
            STUDY / f"raw/m11/{w}/load.bin",
            meta["period"],
            str(DELAY),
            meta["enable_tick"],
        ],
        input=data,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(f"{w} {result.stderr}")
    out = {k: [] for k in FIELDS}
    for line in result.stdout.splitlines():
        kind, *values = line.split(",")
        row = {
            key: (v if key == "table" else int(v))
            for key, v in zip(FIELDS[kind].split(), values, strict=True)
        }
        if kind == "audit":
            check(w, seed, row)
        if kind == "site":
            row = {**sites[row["rank"]], **row}
            assert row["offered"] == sum(
                row[x] for x in ["denied", "rejected", "outranked", "selected"]
            )
            assert row["selected"] == row["admitted"] + row["full"]
            row["pending"] = row["admitted"] - row["blocked"] - row["duplicate"] - row["writes"]
            assert row["pending"] >= 0
            assert row["eligible"] + row["added"] - row["removed"] == row["second"]
        if kind == "lead":
            assert row["d32"] <= row["original"] <= row["timely"] <= row["unbounded"]
            assert row["roots"] <= row["projected"] <= row["plans"]
        if kind == "rival":
            row["producer"] = hex(row["producer"])
        out[kind].append(dict(window=w, seed=seed, **row))
    for s in out["site"]:
        profile = [r for r in out["lead"] if r["rank"] == s["rank"]]
        for name in ["one", "two", "prescribed"]:
            group = [r for r in profile if r["table"] == name]
            locked = next(r for r in group if r["lead"] == s["distance"])
            if name != "prescribed":
                assert locked["plans"] == s["eligible" if name == "one" else "second"]
            peak = max(group, key=lambda r: r["timely"])
            s[name + "_timely"] = locked["timely"]
            s[name + "_unbounded"] = locked["unbounded"]
            s[name + "_best_lead"] = peak["lead"] if peak["timely"] else ""
            s[name + "_best_timely"] = peak["timely"]
    print(w, len(sites), "tracked relations, frozen replay counts matched", flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        binary = Path(tmp) / "fanout"
        subprocess.run(
            [
                "c++",
                "-O3",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                STUDY / "analysis/brain_fanout.cc",
                "-o",
                binary,
            ],
            check=True,
        )
        subprocess.run([binary], check=True)
        if args.self_test:
            print("Two-slot publication and timing tests passed")
            return
        merged = {key: [] for key in FIELDS}
        for meta in read(M / "triggers/extraction.csv"):
            if meta["window"].endswith("__o0"):
                continue
            out = run(meta, binary, SEED)
            for key, part in out.items():
                merged[key].extend(part)
                write(key, merged[key])


if __name__ == "__main__":
    main()
