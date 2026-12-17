"""Select joint plans from the development sweep alone."""

import argparse
import csv
import json
from pathlib import Path


def candidates():
    from plan_io import STEPS, read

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
    from plan_io import EARLY, SEEDS, write
    from plan_run import execute

    choices = candidates()
    write(
        "options",
        [{"variant": name, "config": json.dumps(c, sort_keys=True)} for name, c in choices.items()],
    )
    execute("dev", choices, EARLY, SEEDS, 16, True)


def selection():
    """Recover the five comparisons without running the simulator or reading later results."""
    folder = Path(__file__).resolve().parents[1] / "measurement/plan"
    with (folder / "options.csv").open() as f:
        choices = {r["variant"]: json.loads(r["config"]) for r in csv.DictReader(f)}
    with (folder / "dev_summary.csv").open() as f:
        scores = [r for r in csv.DictReader(f) if r["scope"] == "all"]
    if len(scores) != len(choices) or {r["variant"] for r in scores} != choices.keys():
        raise ValueError("Expected one development summary per plan")

    def decision(legal):
        row = max(
            (x for x in scores if legal(choices[x["variant"]])),
            key=lambda x: (float(x["net"]), -float(x["lines"]), -float(x["plan_macs"])),
        )
        return {
            "key": row["variant"],
            "net": json.loads(row["net"]),
            "sd": json.loads(row["sd"]),
            "options": choices[row["variant"]],
        }

    def neural(c):
        return c["a"] not in ("off", "rule", "old")

    return {
        "joint": decision(neural),
        "reference": decision(lambda c: True),
        "routed": decision(lambda c: neural(c) and c["c"] != "off"),
        "autonomous": decision(lambda c: neural(c) and c["d"] == "learned"),
        "full": decision(lambda c: c == choices["full"]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary-only", action="store_true", help="Use the existing development CSVs")
    if not p.parse_args().summary_only:
        select()
    print(json.dumps(selection(), indent=2))
