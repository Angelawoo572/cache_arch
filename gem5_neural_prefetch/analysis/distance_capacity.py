"""Check the storage cost of a simpler rule on the selected distance grid."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from address_data import EARLY, LATER
from distance_select import OUT, choose, profile, submit, write
from distance_train import bankof


def main():
    p = json.loads((OUT / "policy.json").read_text())
    bank = bankof(p["spec"])
    tasks = []
    for d in [4, 8, 16, 32]:
        z = replace(bank, depth=d)
        for delay in (2, 6, 10):
            key = f"hold_rule_{d}_{delay}"
            tasks.append(profile(key, "rule", "-", z, p["rule_cut"], delay, 0, False))

    def run(w):
        return [
            dict(
                model=f"delay_{r['key'].split('_')[-1]}",
                variant=r["key"].split("_")[-2],
                seed=0,
                **r,
            )
            for r in submit("probe_replay", w, tasks, w in EARLY)
        ]

    with ThreadPoolExecutor(8) as pool:
        dev = [r for rows in pool.map(run, EARLY) for r in rows]
        write("capacity_dev", dev)
        scores, best = choose(dev)
        write("capacity_choice", scores)
        # The entire storage curve is a sensitivity. Lock the early recommendation.
        rows = [r for rows in pool.map(run, LATER) for r in rows]
        for r in rows:
            r["selected"] = int(r["variant"] == best[r["model"]])
        write("capacity_later", rows)


if __name__ == "__main__":
    main()
