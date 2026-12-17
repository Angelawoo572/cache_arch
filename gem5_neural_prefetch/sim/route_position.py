"""Test whether A can choose a more useful future producer index for B."""

import argparse
import hashlib
import os

from route_lead import baseline, early_reference, ordered, run_matrix
from route_trials import (
    BASE,
    OUT,
    SEEDS,
    STUDY,
    WORK,
    freeze,
    load,
    model,
    read,
    request,
    windows,
)

REF = "repeat_position"
FIX = "pos_fixed"


def choices(phase):
    if phase == "position":
        return load("position.json")["arms"]
    assert phase == "position_early"
    kinds = load("fields/choice.json")["families"]
    arms = {REF: {"kind": "base", "reuse": 0}, FIX: {"kind": "fixed", "reuse": 0}}
    for k in kinds:
        for i, tag in enumerate(("fresh", "reuse")):
            arms[f"pos_{k}_{tag}"] = {"kind": k, "reuse": i}
    return arms


def jobs(phase):
    arms = choices(phase)
    early = phase.endswith("_early")
    rule = load("policy.json")["arms"]["pooled_root"]
    assert rule["pool"] and not rule.get("child")
    audit = {(r["kind"], int(r["seed"])): r for r in read(OUT / "positions/check.csv")}
    for seed in SEEDS[:1] if early else SEEDS:
        for w in windows():
            if early:
                w = w.split("__")[0] + "__o0"
            template = (model(seed, w, "pooled_root", rule) / "pooled_root.txt").read_text().strip()
            folder = WORK / "position" / str(seed) / w
            folder.mkdir(parents=True, exist_ok=True)
            for arm, p in arms.items():
                line = template
                if arm != REF:
                    image = audit[p["kind"], 0 if arm == FIX else seed]
                    path = OUT / "positions" / image["path"]
                    assert hashlib.sha256(path.read_bytes()).hexdigest() == image["image_sha256"]
                    assert not int(image["mismatches"])
                    line += f" position1 {path.relative_to(STUDY)} {p['reuse']}"
                (folder / (arm + ".txt")).write_text(line + "\n")
                job = request(w, arm, BASE["warmup"], BASE["measure"], folder)
                job["args"] += ["--ml-dest", "L2"]
                job["outcomes"] = "head_wait_and_private"
                yield seed, job


def choose(rows, refs):
    arms = choices("position_early")
    ranking, geometric = ordered(rows, refs, "position_early", arms)
    if (OUT / "position.json").exists():
        assert all(arms[k] == v for k, v in load("position.json")["arms"].items())
        return
    neural = next(r["arm"] for r in ranking if r["arm"] not in (REF, FIX))
    attn = next(r["arm"] for r in ranking if r["kind"] in ("one", "two"))
    fastest = next(r["arm"] for r in geometric if r["arm"] not in (REF, FIX))
    # Match the original gate's input across modes, including the fixed
    # control. The lead sweep changes that input too.
    scaled, spacing = baseline()
    held = {k: arms[k] for k in (FIX, neural, attn, fastest)}
    freeze(
        OUT / "position.json",
        {
            "reference": REF,
            "early": ranking[0]["arm"],
            "geometric": geometric[0]["arm"],
            "selected": neural,
            "attention": attn,
            "geometric_followup": fastest,
            "scaled": scaled,
            "spacing": spacing,
            "arms": held,
        },
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=["position_early", "position"])
    cli.add_argument("--jobs", type=int, default=8)
    cli.add_argument("--summary-only", action="store_true")
    cli.add_argument("--share-until")
    cli.add_argument("--shared-jobs", type=int, default=2)
    args = cli.parse_args()
    os.environ["NP_LOG_OUTCOMES"] = "1"
    refs = early_reference() if args.phase.endswith("_early") else None
    rows = run_matrix(args, args.phase, choices(args.phase), list(jobs(args.phase)), refs)
    if refs is not None:
        choose(rows, refs)


if __name__ == "__main__":
    main()
