"""Freeze producer thresholds on development windows before scoring later phases."""

import argparse
import json

from path_eval import ORIGINAL, OUT, replay, rows
from plan_io import SEEDS


def selected(metrics, variants):
    by = {r["variant"]: r for r in metrics if r["scope"] == "all"}
    k = max(variants, key=lambda n: (float(by[n]["net"]), -float(by[n]["lines"])))
    return k


def gates():
    pilot = rows("screen_summary")
    configs = json.loads((OUT / "screen_cases.json").read_text())
    main = [k for k in configs if k.startswith("u") and "_r" in k]
    top = [
        selected(pilot, [k for k in main if configs[k]["u"] == u])
        for u in sorted({configs[k]["u"] for k in main})
    ]
    tests = {k: configs[k] for k in top}
    tests.update(
        shared={},
        uncharged={"screen": False},
        always={"u": 0, "r": 0},
        blocked={"u": 256, "r": 256},
        old={"b": "joint", "screen": False},
        previous={"b": "joint"},
        minimum={"b": "minimum"},
    )
    summary = replay("thresholds", tests)
    key = selected(summary, top + ["shared"])
    spec = {"u": ORIGINAL["utility"], "r": ORIGINAL["risk"]}
    spec.update(tests[key])
    (OUT / "thresholds.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(key, spec)


def readout():
    cuts = json.loads((OUT / "thresholds.json").read_text())
    cases = {"original": dict(**cuts)}
    for a in ["lead_selected", "lead_scalar", "scalar", "compact", "rule"]:
        cases[a] = dict(**cuts, a=a)
    for d in [2, 4, 16, 32]:
        cases[f"d{d}"] = dict(**cuts, d=d)
    for b in ["minimum", "joint"]:
        cases[b] = dict(**cuts, b=b)
    summary = replay("design", cases)
    net = selected(summary, ["original", "lead_selected", "lead_scalar", "scalar", "compact"])
    lock = {
        "name": net,
        "settings": cases[net],
        "seeds": SEEDS,
        "criterion": "highest mean development net within gated attention-only designs at the frozen range",
    }
    (OUT / "selection.json").write_text(json.dumps(lock, indent=2) + "\n")
    print(lock)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["gates", "readout"])
    {"gates": gates, "readout": readout}[ap.parse_args().stage]()
