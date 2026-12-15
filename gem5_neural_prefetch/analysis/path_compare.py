"""Test locked thresholds, no-delta design, capacity and delayed alternatives."""

import json

from path_eval import LOCK, ORIGINAL, OUT, replay


def cases():
    chosen = json.loads((OUT / "selection.json").read_text())["settings"]

    def arm(**changes):
        return {**chosen, **changes}

    grid = {
        "selected": chosen,
        "no_A": arm(a="off"),
        "no_B": arm(b="off"),
        "old_cut": arm(u=ORIGINAL["utility"], r=ORIGINAL["risk"]),
        "delta": arm(b="joint"),
        "nearest": arm(b="minimum"),
        "bypass": arm(screen=False),
        "charged": arm(u=0, r=0),
        "deny": arm(u=256, r=256),
        "prior": {"a": LOCK["a"], "b": "joint", "screen": False},
        "previous_query": {"a": LOCK["a"], "screen": False},
        "omit": arm(holdout=True),
        "omit_delta": arm(b="joint", holdout=True),
        "zero_step": arm(d=0),
        "root_128": arm(fixed=128),
    }
    for a in (
        "selected",
        "compact",
        "rule",
        "scalar",
        "lead_selected",
        "lead_scalar",
        "lead_shuffle",
        "lead_slack",
        "lead_whole",
    ):
        grid["local_" + a] = arm(a=a)
    for n in (4, 8, 16):
        for b in ("query", "joint", "minimum"):
            grid[b + "_" + str(n)] = arm(b=b, limit=n)
    return grid


def extra():
    chosen = cases()["selected"]
    return {
        name: {**chosen, "a": "lead_conv", **opts}
        for name, opts in (
            ("conv", {}),
            ("conv_dense", {"dense": True}),
            ("conv_delta", {"b": "joint"}),
            ("conv_omit", {"holdout": True}),
            ("conv_no_B", {"b": "off"}),
        )
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--conv", action="store_true")
    if parser.parse_args().conv:
        replay("spatial", extra(), dev=False, workers=12)
    else:
        replay("test", cases(), dev=False, workers=16)
