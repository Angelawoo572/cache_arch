"""Locked joint comparisons and scheduling sensitivities."""

import json

from plan_io import LATER, SEEDS, read, write
from plan_run import execute
from plan_select import selection


def tests():
    plans = selection()
    best = plans["joint"]["options"]
    full = plans["full"]["options"]
    routed = plans["routed"]["options"]
    fixed = max(
        (r for r in read("pilot_summary") if r["variant"].startswith("d_") and r["scope"] == "all"),
        key=lambda r: int(r["net"]),
    )

    def change(**kw):
        return {**best, **kw}

    return {
        "pf": {"a": "off", "b": "off", "c": "off"},
        "joint": best,
        "A_only": change(b="off"),
        "B_only": change(a="off"),
        "routed": routed,
        "autonomous": plans["autonomous"]["options"],
        "full": full,
        "full_open": {**full, "c": "off"},
        "omit": change(holdout=True),
        "omit_full": {**full, "holdout": True},
        "omit_routed": {**routed, "holdout": True},
        **{
            "A_" + k: change(a=k)
            for k in ("residual", "shuffle", "scalar", "compact", "rule", "old")
        },
        **{"B_" + k: change(b=k) for k in ("counter", "matched", "memory", "query", "independent")},
        "B_current": change(d=0),
        "B_fixed": change(d=int(fixed["variant"].split("_")[1])),
        "B_force": change(d="learned", force=True),
        "gate_off": change(c="off"),
        "gate_all": change(c="selected", bypass=0),
        "gate_root": change(c="selected", bypass=5),
        "gate_child": change(c="selected", bypass=3),
        "gate_small": change(c="small", bypass=0),
        "gate_compact": change(c="compact", bypass=0),
        "gate_risk": change(c="selected", bypass=0, du="off"),
        "gate_value": change(c="selected", bypass=0, dr="off"),
        "root_50": change(srv=50),
        "root_200": change(srv=200),
        "delay_16": change(delay=16),
        "delay_32": change(delay=32),
        "slow_2": change(slow=2),
        "slow_4": change(slow=4),
        "ideal_plan": change(free=True),
    }


def main():
    cases = tests()
    write(
        "contrasts",
        [{"variant": name, "config": json.dumps(c, sort_keys=True)} for name, c in cases.items()],
    )
    execute("later", cases, LATER, SEEDS, 16, False)


if __name__ == "__main__":
    main()
