"""Re-evaluate the frozen pointer plan against alternative commit paths."""

import json
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, stdev

from address_data import FROZEN, LATER, SEEDS
from distance_report import data, split
from distance_select import MODELS, perf
from distance_train import bankof
from root_edges import read
from root_probe import OUT, TASKS, program, write
from root_replay import settings, submit


def policies():
    params = settings()
    p = json.loads((OUT.parent / "feedback/policy.json").read_text())
    z = bankof(p["spec"])
    common = [*z.params(), *params[5:7]]
    d = params[-1]
    yield "off", 0, params + ["off", "-", 0, 0, 0], "rebook", "none"
    yield (
        "compact",
        0,
        params + ["rule", "-", 0, 0, 1],
        "capacity_later",
        f"hold_rule_{params[3]}_2",
    )
    yield (
        "tree",
        0,
        common
        + [p["tree_cut"], p["tree_depth"] + 1, d, "tree", MODELS / "feedback_tree_None", 0, 0, 1],
        "probes",
        "hold_tree",
    )
    lat, ii = perf(z, int(p["spec"]["hidden"]))
    for seed in SEEDS:
        for hold in [0, 1]:
            profile = common + [
                p["cut"][str(seed)],
                lat,
                d,
                "mlp",
                MODELS / f"feedback_None_{seed}",
                ii,
                FROZEN["gate"]["query_ii"],
                hold,
            ]
            if hold:
                yield "mlp_hold", seed, profile, "probes", f"hold_0_{seed}"
            else:
                yield "mlp_release", seed, profile, "later", f"mlp_{seed}"


def main():
    chosen = next(r for r in read("shared_choice") if int(r["selected"]))
    d = settings()[-1]
    refs = {
        (f, r.get("name", r.get("key")), r["window"]): r
        for f in ["rebook", "capacity_later", "later", "probes"]
        for r in data(f)
        if r["service"] == "-1" and r.get("retry", "0") == "0"
    }
    shape = [d, chosen["stride"], chosen["entries"], 0, 8]
    tasks = [[f"s{service}_{t}", *shape, service, t] for service in (0, 128) for t in (3, 33)]
    baseline = {r["window"]: int(r["baseline"]) for r in data("later") if r["service"] == "-1"}

    def work(job):
        w, (method, seed, params, f, k) = job
        result = submit("../relation/root_replay", w, [params, *tasks])
        assert len(result) == 5
        other = sum(
            int(refs[f, k, v]["hit"]) - baseline[v] for v in LATER if program(v) not in TASKS
        )
        for row in result:
            assert int(row["base"]) == int(refs[f, k, w]["hit"]), (
                f,
                k,
                w,
                row["base"],
                refs[f, k, w]["hit"],
            )
            row.update(policy=method, seed=seed, preset=baseline[w], untouched_net=other)
        return result

    jobs = [(w, p) for p in policies() for w in LATER if program(w) in TASKS]
    with ThreadPoolExecutor(5) as pool:
        rows = [r for part in pool.map(work, jobs) for r in part]
    write("joint", rows)
    totals = []
    for (method, key), part in split(rows, lambda r: (r["policy"], r["key"])).items():
        samples = []
        for items in split(part, lambda r: r["seed"]).values():
            assert len(items) == 4
            sums = {
                n: sum(int(r[n]) for r in items)
                for n in [
                    "preset",
                    "base",
                    "hit",
                    "gained",
                    "lost",
                    "net",
                    "roots",
                    "children",
                    "unique_b",
                    "fresh_b",
                    "issued_c",
                    "issued_pf",
                ]
            }
            sums["all_net"] = sums["hit"] - sums["preset"] + items[0]["untouched_net"]
            samples.append(sums)
        record = {k: mean(r[k] for r in samples) for k in samples[0]}
        sd = stdev(r["all_net"] for r in samples) if len(samples) > 1 else 0
        totals.append(dict(policy=method, case=key, fits=len(samples), all_sd=sd, **record))
    write("joint_summary", totals)
    for r in totals:
        if r["case"] in ("base", "s0_3"):
            print(r["policy"], r["case"], r["net"], r["all_net"], r["all_sd"])


if __name__ == "__main__":
    main()
