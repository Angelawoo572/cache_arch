"""Combine the frozen wait-ranking head with live shared reads and optional earlier launches."""

import argparse
import hashlib
import os
from functools import lru_cache

from route_lead import baseline, early_reference, grid, name, ordered, run_matrix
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
    write,
)

REF = "repeat_adaptive"
OMIT = "wait_omit"


@lru_cache(maxsize=None)
def verified_image(seed, omit=""):
    # A held-out fold changes only the fit. The deployed model is identical
    # for every trace in the primary comparison, including both graphs.
    folder = OUT / "blocks"
    if omit:
        path = folder / "omit" / f"{omit}_{seed}.txt"
        ledger = read(folder / "omit_check.csv")
    else:
        path = folder / f"{seed}.txt"
        ledger = read(folder / "check.csv")
    (row,) = [r for r in ledger if int(r["seed"]) == seed and r.get("program", "") == omit]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["image_sha256"]
    assert int(row["rows"]) > 0 and not int(row["mismatches"])
    return path, row


def choices(phase):
    if phase == "adaptive":
        return load("adaptive.json")["arms"]
    assert phase == "adaptive_early"
    _, spacing = baseline()
    policy = load("blocks/choice.json")
    assert policy["beats_fixed"]
    kind = policy["model"]["kind"]
    arms = {REF: {"kind": "base", "reuse": 0, "on_return": 0, "spacing": spacing}}
    for step in sorted({r["spacing"] for r in grid().values()}):
        for mode in ("fresh", "reuse", "return"):
            arms[f"wait_{mode}_s{step}"] = {
                "kind": kind,
                "reuse": int(mode != "fresh"),
                "on_return": int(mode == "return"),
                "spacing": step,
            }
    return arms


def jobs(phase):
    arms = choices(phase)
    early = phase.endswith("_early")
    rule = load("policy.json")["arms"]["pooled_root"]
    for seed in SEEDS[:1] if early else SEEDS:
        for w in windows():
            if early:
                w = w.split("__")[0] + "__o0"
            template = (model(seed, w, "pooled_root", rule) / "pooled_root.txt").read_text().split()
            idx = template.index("list1") - 1
            assert int(template[idx]) == baseline()[1]
            folder = WORK / "adaptive" / str(seed) / w
            folder.mkdir(parents=True, exist_ok=True)
            for arm, p in arms.items():
                args = template.copy()
                args[idx] = str(p["spacing"])
                if arm != REF:
                    path, _ = verified_image(seed, w.split("_")[1] if arm == OMIT else "")
                    args.extend(["position1", str(path.relative_to(STUDY)), str(p["reuse"])])
                    if p["on_return"]:
                        args.append("return1")
                (folder / (arm + ".txt")).write_text(" ".join(args) + "\n")
                job = request(w, arm, BASE["warmup"], BASE["measure"], folder)
                job["args"] += ["--ml-dest", "L2"]
                job["outcomes"] = "head_wait_and_private"
                yield seed, job


def global_order():
    order = []
    for stage in ("lead", "advance", "position", "adaptive"):
        for r in read(OUT / (stage + "_early_ranking.csv")):
            if r["arm"].startswith("repeat_"):
                continue
            arm = "pooled_root" if r["arm"] == name(*baseline()) else r["arm"]
            order.append(
                dict(
                    arm=arm,
                    stage=stage,
                    **{
                        k: r[k]
                        for k in (
                            "wins",
                            "worst_ratio",
                            "worst_window",
                            "ipc_ratio",
                            "ipc",
                            "dram",
                            "macs",
                        )
                    },
                )
            )
    return sorted(
        order,
        key=lambda r: (
            -int(r["wins"]),
            -float(r["worst_ratio"]),
            -float(r["ipc"]),
            float(r["dram"]),
            r["arm"],
        ),
    )


def choose(rows, refs):
    arms = choices("adaptive_early")
    ranking, geo = ordered(rows, refs, "adaptive_early", arms)
    if (OUT / "adaptive.json").exists():
        prior = load("adaptive.json")
        for k, v in prior["arms"].items():
            assert arms[prior["selected"] if k == OMIT else k] == v
        write(OUT / "combined_early_ranking.csv", global_order())
        return
    selected = next(r["arm"] for r in ranking if r["arm"] != REF)
    fastest = next(r["arm"] for r in geo if r["arm"] != REF)
    # Pair early return with reuse at the selected launch interval. This
    # isolates what changes when the same grant is available before commit.
    s = arms[selected]["spacing"]
    follow = {a: arms[a] for a in (selected, fastest, f"wait_reuse_s{s}", f"wait_return_s{s}")}
    # Only the all-program arm participates in the ranking.
    follow[OMIT] = arms[selected]
    combined = global_order()
    write(OUT / "combined_early_ranking.csv", combined)
    freeze(
        OUT / "adaptive.json",
        {
            "reference": REF,
            "early": ranking[0]["arm"],
            "selected": selected,
            "geometric": geo[0]["arm"],
            "overall": combined[0]["arm"],
            "arms": follow,
        },
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=["adaptive_early", "adaptive"])
    cli.add_argument("--jobs", type=int, default=8)
    cli.add_argument("--summary-only", action="store_true")
    cli.set_defaults(share_until=None)
    args = cli.parse_args()
    os.environ["NP_LOG_OUTCOMES"] = "1"
    refs = early_reference() if args.phase.endswith("_early") else None
    rows = run_matrix(args, args.phase, choices(args.phase), list(jobs(args.phase)), refs)
    if refs is not None:
        choose(rows, refs)


if __name__ == "__main__":
    main()
