"""Use development-only pilot results to construct and then lock joint plans."""

import json

from plan_io import EARLY, OUT, SEEDS, STEPS, read, write
from plan_run import execute


def candidates():
    pilot = {r["variant"]: int(r["net"]) for r in read("pilot_summary") if r["scope"] == "all"}
    d = max(STEPS, key=lambda x: pilot[f"d_{x}"])
    a = max(
        ("selected", "compact", "scalar"),
        key=lambda x: pilot["all" if x == "selected" else "A_" + x],
    )
    c = max(
        ("selected", "small", "compact"),
        key=lambda x: pilot["all" if x == "selected" else "C_" + x],
    )
    candidates = {"full": {"a": "selected", "c": "selected", "d": "learned"}}
    for name, stage in [("learned", "learned"), ("fixed", d)]:
        for gate, extra in [
            ("open", {"c": "off"}),
            ("all", {"c": c}),
            ("root", {"c": c, "bypass": 5}),
            ("child", {"c": c, "bypass": 3}),
            ("light", {"c": "compact", "bypass": 5}),
        ]:
            candidates[f"{name}_{gate}"] = dict(a=a, d=stage, **extra)
    for style in ("selected", "compact", "rule", "old", "off"):
        candidates["fixed_" + style] = {"a": style, "d": d, "c": "off"}
    for ways in [1, 8]:
        candidates[f"buffer_{ways}"] = {"a": a, "d": d, "c": "off", "ways": ways}
    for n in (1, 4, 8):
        candidates[f"paired_{n}"] = {"a": a, "c": "off", "d": "learned", "ways": n, "fanout": 2}
    return candidates


def select():
    choices = candidates()
    write(
        "options",
        [{"variant": name, "config": json.dumps(c, sort_keys=True)} for name, c in choices.items()],
    )
    scores = execute("dev", choices, EARLY, SEEDS, 16, True)

    def decision(legal):
        row = max(
            (x for x in scores if legal(choices[x["variant"]])),
            key=lambda x: (x["net"], -x["lines"], -x["plan_macs"]),
        )
        return {
            "key": row["variant"],
            "net": row["net"],
            "sd": row["sd"],
            "options": choices[row["variant"]],
        }

    def neural(c):
        return c["a"] not in ("off", "rule", "old")

    best = decision(neural)
    locked = {
        "joint": best,
        "reference": decision(lambda c: True),
        "routed": decision(lambda c: neural(c) and c["c"] != "off"),
        "autonomous": decision(lambda c: neural(c) and c["d"] == "learned"),
        "full": decision(lambda c: c == choices["full"]),
    }
    (OUT / "lock.json").write_text(json.dumps(locked, indent=2) + "\n")
    print("locked", locked, flush=True)


if __name__ == "__main__":
    select()
