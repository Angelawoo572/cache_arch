"""Audit integer parity, bounded MAC traffic and prior C-anchor visibility."""

import subprocess
from collections import defaultdict
from statistics import mean, stdev

import numpy as np
from address_data import DATA, LATER, RAW, ROW, SEEDS, WINDOWS
from discover_data import OUT, WORK, dump
from discover_train import FRAME, read_model, scores
from indicator_data import arrays, read
from offset_oracle import LOAD

EDGE = np.dtype(
    [
        ("ordinal", "<u4"),
        ("delta", "<i2"),
        ("stride", "<i2"),
        ("producer", "<u8"),
        ("consumer", "<u8"),
        ("age", "<u4"),
        ("confidence", "u1"),
        ("support", "u1"),
        ("alternatives", "u1"),
        ("delay", "u1"),
    ]
)
assert EDGE.itemsize == 32


def test_models():
    path = WORK / "test_discover_online"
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
            "analysis/test_discover_online.cc",
            "-o",
            path,
        ],
        check=True,
    )
    subprocess.run([path], check=True)
    checked = 0
    for w in WINDOWS:
        f = WORK / w / "discovery_eval.bin"
        frames = np.fromfile(f, FRAME)
        for tag in ("full", "orderless", "omit_" + w.split("_")[1]):
            for s in SEEDS:
                file = OUT / f"{tag}_{s}.txt"
                p, _ = read_model(file)
                got = np.frombuffer(subprocess.check_output([path, file, f]), "<i4").reshape(-1, 2)
                assert np.array_equal(got, np.stack(scores(frames, p), axis=1))
                checked += len(got)
    print("integer parity", checked, flush=True)
    return checked


def timing():
    n = 0
    for r in read(OUT / "main.csv") + read(OUT / "ablate.csv"):
        w = r["window"]
        tag = r["tag"]
        f = WORK / w / f"edges_{tag}.bin"
        e = np.fromfile(f, EDGE)
        assert len(e) == int(r["emitted"])
        assert np.all(e["ordinal"][1:] > e["ordinal"][:-1])
        assert np.all(e["producer"] != e["consumer"])
        assert np.all(e["age"] > 0)
        if tag in ("matched", "counter"):
            assert int(r["macs"]) == 0
            continue
        q = np.fromfile(WORK / w / f"work_{tag}.bin", "<u4").reshape(-1, 2)
        assert len(q) == int(r["mac_cycles"])
        assert np.all(q[1:, 0] > q[:-1, 0])
        assert int(q[:, 1].sum()) == int(r["macs"])
        assert np.all((q[:, 1] > 0) & (q[:, 1] <= int(r["lanes"])))
        n += len(q)
    print("scheduled MAC cycles", n, flush=True)
    return n


def audit():
    evidence = read(OUT.parents[1] / "feedback/graph_inputs.csv")
    rows = read(OUT / "main.csv") + read(OUT / "ablate.csv")
    for row in evidence:
        if row["split"] != "later" or not row["source_pc"]:
            continue
        w = row["window"]
        x = np.memmap(RAW / "m11" / w / "load.bin", dtype=LOAD, mode="r")
        ordinals = arrays(w)[np.fromfile(DATA / w / "rows.bin", ROW)["event"]]["ordinal"]
        target = int(row["pc"], 16)
        source = int(row["source_pc"], 16)
        j = ordinals[x["pc"][ordinals] == target]
        assert len(j) == int(row["events"])
        ids = np.flatnonzero(x["pc"] == source)
        k = np.searchsorted(ids, j)
        assert k.min() > 0
        prev = ids[k - 1]
        value = x["value"][prev].astype("i8")
        va = x["va"][j].astype("i8")
        period = int(WINDOWS[w]["period"])
        origin = (x["commit"][prev] + period - 1) // period
        demand = (x["commit"][j] + period - 1) // period
        issued = x["issue"][j]
        service = x["service"][j]
        cases = [r for r in rows if r["window"] == w]
        for r in sorted(cases, key=lambda r: r["tag"] != "counter"):
            tag = r["tag"]
            e = np.fromfile(WORK / w / f"edges_{tag}.bin", EDGE)
            a = np.searchsorted(e["ordinal"], prev)
            live = a < len(e)
            pick = e[np.minimum(a, len(e) - 1)] if len(e) else np.zeros(len(j), EDGE)
            matched = live & (pick["ordinal"] == prev) & (pick["consumer"] == target)
            exact = matched & (value + pick["delta"] == va)
            ready = (origin + pick["delay"]) * period
            if tag == "counter":
                control = exact
            yield {
                "window": w,
                "source": row["source_pc"],
                "target": row["pc"],
                "tag": tag,
                "events": len(j),
                "retained_by_baseline": row["source_match"],
                "baseline_va": row["current_va_match"],
                "prev_word_is_va": int(np.count_nonzero(value == va)),
                "predicted": int(matched.sum()),
                "exact": int(exact.sum()),
                "gain_vs_counter": int(np.count_nonzero(exact & ~control)),
                "loss_vs_counter": int(np.count_nonzero(control & ~exact)),
                "before_consumer_commit": int(
                    np.count_nonzero(exact & (origin + pick["delay"] < demand))
                ),
                "before_consumer_issue": int(np.count_nonzero(exact & (ready < issued))),
                "service_fits": int(np.count_nonzero(exact & (ready + service <= issued))),
            }


def pool(rows):
    stats = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for r in rows:
        if r["window"] not in LATER:
            continue
        tag = r["tag"]
        if tag.isdigit():
            tag = "full_" + tag
        name, _, seed = tag.rpartition("_")
        case = stats[name or tag][seed]
        for k, v in r.items():
            if k not in ("window", "tag", "source", "target"):
                case[k] += int(v)
    for key, seeds in stats.items():
        rec = {"method": key, "replicas": len(seeds)}
        for k in next(iter(seeds.values())):
            if k in ("history", "lanes", "beta_code", "support", "peak"):
                continue
            values = [s[k] for s in seeds.values()]
            rec[k] = mean(values)
            rec[k + "_sd"] = stdev(values) if len(values) > 1 else 0
        yield rec


def pairs():
    for w in LATER:
        for tag in ["counter", "matched", "delta", *map(str, SEEDS)]:
            for r in read(WORK / w / f"pairs_{tag}.csv"):
                yield {"window": w, "tag": tag, **r}


def main():
    checks = test_models()
    jobs = timing()
    dump("verified", [{"integer_matches": checks, "work_rows": jobs}])
    summary = list(
        pool([r for name in ("main", "ablate", "resource") for r in read(OUT / (name + ".csv"))])
    )
    dump("later", summary)
    rows = list(audit())
    dump("audit", rows)
    dump("observability", pool(rows))
    dump("pairs", pairs())
    print("PASS")


if __name__ == "__main__":
    main()
