"""Follow-up measurements, always retaining the locked operating point as the reference."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from address_data import LATER, SEEDS
from distance_select import MODELS, OUT, WORK, encode, perf, profile, submit, write
from distance_train import bankof, inputs, learned, pack, performance, predict


def probes(policy):
    s = policy["spec"]
    z = bankof(s)
    h = int(s["hidden"])
    latency, ii = perf(z, h)
    for seed in SEEDS:
        for label, cols in [
            ("histogram", list(range(z.bins))),
            ("reward", [z.bins]),
            ("byte", [z.bins + 1]),
            ("service", [z.bins + 2]),
        ]:
            p = list(learned(z, h, float(s["lr"]), seed, None, int(s["epoch"]), cols))[-1][1]
            p[0][cols] = 0
            model = pack(p)
            path = MODELS / f"without_{label}_{seed}"
            encode(path, model)
            x, y = inputs(z, "dev", None)
            margin = performance(y, predict(x, model))[policy["method"]]
            yield (
                "no_" + label,
                seed,
                profile("no_" + label + "_" + str(seed), "mlp", path, z, margin, latency, ii),
            )
        path = MODELS / f"feedback_None_{seed}"
        for extra in (0, 4, 8):
            key = f"hold_{extra}"
            yield (
                key,
                seed,
                profile(
                    key + "_" + str(seed),
                    "mlp",
                    path,
                    z,
                    policy["cut"][str(seed)],
                    latency + extra,
                    ii,
                ),
            )
    for d in (4, 16, 32):
        key = f"depth_{d}"
        yield (
            key,
            0,
            profile(key, "rule", "-", replace(z, depth=d), policy["rule_cut"], 2, 0, False),
        )
    for name, kind, cutoff, delay in [
        ("rule", "rule", policy["rule_cut"], 2),
        ("tree", "tree", policy["tree_cut"], 1 + policy["tree_depth"]),
    ]:
        yield (
            "hold_" + name,
            0,
            profile(
                "hold_" + name, kind, MODELS / "feedback_tree_None", z, cutoff, delay, 0, False
            ),
        )


def main():
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-Wall",
            "-Wextra",
            "-Werror",
            "analysis/distance_replay.cc",
            "-o",
            WORK / "probe_replay",
        ],
        check=True,
    )
    policy = json.loads((OUT / "policy.json").read_text())
    jobs = list(probes(policy))
    keys = {r[0]: (tag, seed) for tag, seed, r in jobs}

    def run(w):
        output = submit("probe_replay", w, [r for _, _, r in jobs])
        print(w, flush=True)
        return [dict(model=keys[r["key"]][0], seed=keys[r["key"]][1], **r) for r in output]

    with ThreadPoolExecutor(8) as pool:
        write("probes", [r for rows in pool.map(run, LATER) for r in rows])


if __name__ == "__main__":
    main()
