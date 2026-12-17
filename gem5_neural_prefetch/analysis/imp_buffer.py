"""Does the finite training FIFO materially weaken the default IMP comparison?"""

import json
from statistics import mean

from brain_overlap import live
from group_audit import verify
from group_trials import SEEDS, STUDY, read, write
from imp_results import WINDOWS, change, check_imp, geomean_change, reference
from imp_trials import DEFAULT, OUT
from list_results import exact
from route_coverage import breakdown
from transfer_inputs import length
from transfer_results import data
from transfer_trials import FULL, GRAPH, TARGETS


def check_job(base, wide):
    def manifest(row):
        return json.loads((STUDY / row["run"] / "complete.json").read_text())

    a, b = manifest(base), manifest(wide)
    for field in ("window", "arm", "mode", "warmup", "measure", "outcomes", "rob_and_fills"):
        assert a[field] == b[field]
    args = list(b["args"])
    j = args.index("--neural-config") + 1
    model = args[j]
    args[j] = a["args"][j]
    assert args == a["args"] and model in b["sha256"]
    for path, stamp in a["inputs"].items():
        if path != a["gem5"]:
            assert b["inputs"][path] == stamp
    for path, h in a["sha256"].items():
        if path != args[j]:
            assert b["sha256"][path] == h
    for k in ("imp_distance", "imp_launch_spacing", "imp_output_capacity", "load_commits"):
        assert base[k] == wide[k]
    assert int(base["imp_update_capacity"]) == 8
    info = json.loads((STUDY / wide["run"] / "m5out/run_info.json").read_text())
    assert int(wide["imp_update_capacity"]) == int(info["o3_sizes"]["LQEntries"])


def main():
    trials = exact(read(OUT / "runs.csv"))
    stamps = exact(read(OUT / "runs_audit.csv"))
    wider = exact(read(OUT / "buffer_runs.csv"))
    assert wider.keys() == {(DEFAULT, "0", w) for w in WINDOWS}
    db = data()
    checked, results = [], []
    for key, wide in wider.items():
        w = wide["window"]
        base, prior = trials[key], stamps[key]
        assert base["run"].endswith(prior["manifest"][:16])
        check_imp(wide)
        check_job(base, wide)
        f = db["fast", "0", w]
        ref, original, fast = reference(w, f)
        stamp = verify(wide, reproduce=False, reference=ref, bounds=length(w))
        stamp.update(breakdown(fast, live(wide, ref), original))
        checked.append(stamp)
        result = dict(
            window=w, loads=int(wide["load_commits"]),
            drops_before=int(base["imp_update_drops"]), drops_after=int(wide["imp_update_drops"]),
            unobserved_before=int(base["imp_unobserved"]), unobserved_after=int(wide["imp_unobserved"]),
            timely_change=stamp["timely"] - int(prior["timely"]),
            children_change=int(wide["learned_children_sent"]) - int(base["learned_children_sent"]),
            ipc_change=change(wide["ipc"], base["ipc"]),
            dram_change=change(wide["dram_bytes_per_ki"], base["dram_bytes_per_ki"]),
            vs_fast=change(wide["ipc"], f["ipc"]),
        )
        for s in SEEDS:
            result[f"ml_vs_wide_{s}"] = change(db[FULL, str(s), w]["ipc"], wide["ipc"])
        results.append(result)
        print(w, result["drops_before"], result["drops_after"], result["ipc_change"], flush=True)
    assert len({r["manifest"] for r in checked}) == len(WINDOWS)
    write(OUT / "buffer_audit.csv", checked)
    for name, ws in (("graph", GRAPH), ("non_graph", TARGETS), ("all", WINDOWS)):
        batch = [r for r in results if r["window"] in ws]
        total = dict(window=name)
        for k in list(batch[0])[1:]:
            values = [r[k] for r in batch]
            total[k] = geomean_change(values) if k.startswith("ml_vs_wide_") or k in (
                "ipc_change", "dram_change", "vs_fast"
            ) else sum(values)
        results.append(total)
    for row in results:
        row["ml_vs_wide"] = mean(row[f"ml_vs_wide_{s}"] for s in SEEDS)
    write(OUT / "buffer.csv", results)


if __name__ == "__main__":
    main()
