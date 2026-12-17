"""Check the bypass and list counters before comparing any simulated policy."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from brain_coverage import DATA, source
from brain_overlap import live
from brain_results import number
from group_audit import check_by_window, verify
from group_results import compare, totals
from group_trials import STUDY, read, write
from list_results import exact
from producer_trials import ARMS, GROUPS, LATER, OUT, SEEDS, keys
from route_coverage import breakdown


def check_counters(row):
    def n(name):
        return int(row.get("learned_" + name) or 0)

    spec = ARMS[row["arm"]]
    a, b = spec.get("bypass", [0, 0])
    job = json.loads((STUDY / row["run"] / "complete.json").read_text())
    args = job["args"]
    text = Path(args[args.index("--neural-config") + 1]).read_text().split()
    i = text.index("route1")
    h = (STUDY / text[i + 5]).read_text().splitlines()[0].split()
    root = int((STUDY / text[3]).read_text().splitlines()[1].split()[0])
    local = (int(h[1]) + 1) * int(h[2])
    assert n("mac_indicator") == root * n("evaluated") + n("local_gate_macs")
    assert n("local_gate_macs") == local * (n("local_queries") - n("local_gate_busy"))
    if a:
        assert n("bypass_local") == n("local_scored") == n("pass_a")
        assert n("pass_a") == n("a_evaluated") + n("a_drops")
        assert not any(
            n(k)
            for k in (
                "local_queries",
                "local_gate_busy",
                "local_gate_macs",
                "local_ready",
                "observed_declines",
            )
        )
    else:
        assert n("local_queries") == n("local_scored") and not n("bypass_local")
    if b:
        assert n("bypass_root") == n("linked_scored") == n("pass_b")
        assert n("bypass_publish") + n("reused") <= n("bypass_root")
        assert not (n("evaluated") or n("indicator_drops"))
    else:
        assert not (n("bypass_root") or n("bypass_publish"))
    if a and b:
        assert not n("mac_indicator")
    if spec.get("counts"):
        assert text[6] == "1" and text[-4:] == ["bypass1", "1", "1", "quick_counts1"]
        assert not any(n(k) for k in ("macs", "mac_a", "mac_b", "null", "temporal_writes"))
    if spec.get("heads"):
        head = (STUDY / text[2]).read_text().splitlines()[0].split()
        assert head[0] == "typedmulti1" and int(head[-1]) == spec["heads"]
        (image,) = [
            r
            for r in read(OUT / "early_images.csv")
            if int(r["heads"]) == spec["heads"] and int(r["seed"]) == int(row["seed"])
        ]
        assert hashlib.sha256((STUDY / text[2]).read_bytes()).hexdigest() == image["sha256"]
    if spec.get("local"):
        image = STUDY / text[text.index("temporal1") + 1]
        assert image.name == f"{spec['local']}_{row['seed']}.txt"
        assert image.read_text().split()[:3] == ["att1", "attention", "2"]
    else:
        assert "temporal1" not in text and not n("temporal_writes")
    slots, limit = spec.get("list", [2, 2])
    ix = text.index("list1")
    assert list(map(int, text[ix + 1 : ix + 3])) == [slots, limit]
    if "bypass" in spec:
        ix = text.index("bypass1")
        assert list(map(int, text[ix + 1 : ix + 3])) == [a, b]
    else:
        assert "bypass1" not in text
    excess = n("authorized_links") - n("root_plans") - n("list_plans")
    assert 0 <= excess <= max(0, limit - 2) * n("list_plans")
    if limit == 1:
        assert n("list_plans") == 0
    return {"slots": slots, "limit": limit, "links_beyond_two": excess}


def audit(row):
    checks = check_counters(row)
    stamp = verify(row)
    w = row["window"]
    n = int(row["load_commits"])
    ids = np.fromfile(DATA / (w + ".u8"), "u1")
    assert len(ids) == n
    measure = breakdown(ids & 3, live(row, source(w, n)), (ids & 32) != 0)
    print("checked", w, row["seed"], row["arm"], flush=True)
    return {**stamp, **checks, **measure}


def summarize(index):
    base = exact(read(GROUPS / "head.csv"))
    for k, stamp in exact(read(GROUPS / "head_audit.csv")).items():
        base[k].update(stamp)
    for w in LATER:
        x = index["replay", str(SEEDS[0]), w]
        y = base["fixed", str(SEEDS[0]), w]
        for k in (
            "online_ticks",
            "dram_bytes",
            "rob_pending",
            "rob_zero",
            "load_wait_ticks",
            "rob_sha256",
            "demand_sha256",
            "fills_sha256",
            "outcome_sha256",
            "wait_sha256",
        ):
            assert x[k] == y[k], (w, k)

    paired = []
    for scope in ("all", *LATER):
        windows = LATER if scope == "all" else [scope]
        runs = [index["quick_rules", str(SEEDS[0]), w] for w in windows]
        r = dict(arm="quick_rules", scope=scope, **totals(runs))
        for ref in ("conventional", "fast", "fixed"):
            seed = str(SEEDS[0]) if ref == "fixed" else "0"
            control = [base[ref, seed, w] for w in windows]
            r.update({k + "_vs_" + ref: v for k, v in compare(runs, control).items()})
        for k in ("timely", "original_misses", "gained", "lost", "net"):
            r[k] = sum(number(x, k) for x in runs)
        r["coverage"] = 100 * r["timely"] / r["original_misses"]
        paired.append(r)
    write(OUT / "results.csv", paired)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["early", "later"])
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--summary-only", action="store_true")
    o = p.parse_args()
    data = read(OUT / (o.phase + "_runs.csv"))
    idx = exact(data)
    assert set(idx) == {(a, str(s), w) for a, s, w in keys(o.phase)}
    path = OUT / (o.phase + "_runs_audit.csv")
    if not o.summary_only:
        with ProcessPoolExecutor(o.jobs) as pool:
            checked = check_by_window(pool, audit, data)
        assert len({r["manifest"] for r in checked}) == len(data)
        assert len({r["executable"] for r in checked}) == 1
        write(path, checked)
    stamps = exact(read(path))
    for k, r in idx.items():
        assert r["run"].endswith(stamps[k]["manifest"][:16])
        r.update(stamps[k])
    if o.phase == "later":
        summarize(idx)


if __name__ == "__main__":
    main()
