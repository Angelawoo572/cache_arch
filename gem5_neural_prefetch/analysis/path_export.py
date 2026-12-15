"""Export the locked replay settings and named online controls for gem5."""

import argparse
import json

from path_eval import LOCK, ORIGINAL, OUT, PRIOR, build
from plan_io import FROZEN, LATER, ROOT, SEEDS

CONFIG = OUT.parent / "online/configs"


def export(seed):
    choice = json.loads((OUT / "selection.json").read_text())["settings"]
    policy = json.loads((PRIOR / "b/policy.json").read_text())
    state = FROZEN["state"]
    target = CONFIG if seed == SEEDS[0] else CONFIG / str(seed)
    target.mkdir(parents=True, exist_ok=True)
    diagnostics = {
        "b_delta": {"a": "off", "b": "joint"},
        "b_open": {"a": "off", "r": 0, "u": 0},
        "block_a": {},
    }
    for name, changes in {
        **diagnostics,
        "neural": {},
        "delta": {"b": "joint"},
        "counts": {"a": "rule"},
        "tcn": {"a": "lead_selected"},
        "conv": {"a": "lead_conv"},
        "b_only": {"a": "off"},
        "a_only": {"b": "off"},
        "block_b": {"r": 256},
        "open_b": {"r": 0, "u": 0},
        "shared": {"r": ORIGINAL["risk"], "u": ORIGINAL["utility"]},
    }.items():
        spec = choice | changes
        arr = build(LATER[0], name, seed, **spec)
        local = {"rule": "counts", "-": "off"}.get(arr[3], arr[3])
        b = spec.get("b", "query")
        keys = "off" if b == "off" else f"measurement/plan/b/full_{seed}.txt"
        beta = policy["beta_code"] if b == "joint" else 0
        matrix = [
            ["online1", "measurement/neural/frozen/weights.txt", local, keys],
            arr[18:25],
            [
                *arr[4:8],
                spec.get("d", LOCK["d"]),
                policy["support"],
                beta,
                state["shift"],
                state["delay"],
            ],
            [*arr[-3:], ORIGINAL["queue"], spec.get("limit", 0)],
            [ORIGINAL["utility"], ORIGINAL["risk"], spec["u"], spec["r"]],
        ]
        for f in matrix[0][1:]:
            if f not in ("off", "counts") and not (ROOT / f).is_file():
                raise FileNotFoundError(f)
        folder = target
        if name in diagnostics:
            folder = target / "probe"
            folder.mkdir(exist_ok=True)
        if name == "block_a":
            matrix[-1][1] = 256
        (folder / (name + ".txt")).write_text(
            "".join(" ".join(map(str, line)) + "\n" for line in matrix)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    for seed in SEEDS if args.all else [args.seed]:
        export(seed)
