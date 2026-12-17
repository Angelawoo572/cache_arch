"""Diagnostic trees on uniform prelabel positions. Export integer gate images."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from indicator_data import OUT, RAW, read, save, windows

CFG = json.loads((OUT / "design.json").read_text())
NAMES = [
    "tap",
    "src_pc",
    "dst_pc",
    "width",
    "line_offset",
    "prior_delta",
    "run",
    "history",
    "current_gap",
    "previous_gap",
    "recent_gaps",
    "older_gaps",
    "late",
    "stride_timely",
    "spp_timely",
    "age",
    "interval",
    "last_interval",
    "service",
    "last_service",
    "event_service",
    "service_per_interval",
    "gap_service",
    "relations",
    "form",
    "value_low",
    "value_bits",
    "l2_in_service",
    "l3_in_service",
    "spp_queue",
    "stride_queue",
    "gap_age",
]
GROUPS = {
    "pc": [1, 2],
    "address": [3, 4, 5, 6],
    "feedback": [7, 8, 9, 10, 11, 12, 13, 14],
    "interval": [15, 16, 17, 31],
    "service": [18, 19, 20, 22],
    "ratio": [21],
    "relation": [23, 24],
    "values": [25, 26],
    "pressure": [27, 28, 29, 30],
}
BASE = list(range(32))
PORTABLE = [i for i in BASE if i not in GROUPS["pc"] + GROUPS["values"]]
TINY = [0, 3, 4, 6, 8, 10, 11, 15, 16, 18, 20, 23, 31]
SETS = {
    "tap": [0],
    "pc_tap": [0, 1, 2],
    "recent": [0, 8, 9, 10, 11, 12, 13, 14],
    "timing": [0, 15, 16, 17, 18, 19, 20, 21, 22, 31],
    "full": BASE,
    "portable": PORTABLE,
    "tiny": TINY,
}
for group, cols in GROUPS.items():
    skip = cols + ([21] if group in ("interval", "service") else [])
    SETS["drop_" + group] = [i for i in BASE if i not in skip]
SETS["drop_time"] = [i for i in BASE if i not in range(15, 23) and i != 31]
SETS["drop_live"] = [i for i in BASE if i not in (8, 20)]
SETS["drop_activity"] = [i for i in BASE if i not in (8, 9, 10, 11, 12, 13, 14, 31)]
SETS["no_history"] = [0, 1, 2, 3, 4, 8, 20, 23, 24, 25, 26, 27, 28, 29, 30]
SETS["tiny_notime"] = [i for i in TINY if i not in (15, 16, 18, 20, 31)]
SETS["tiny_nofeedback"] = [i for i in TINY if i not in (8, 10, 11, 31)]
SETS["tiny_noservice"] = [i for i in TINY if i not in (18, 20)]

for i, feature in enumerate(NAMES):
    SETS["omit_" + feature] = [j for j in BASE if i != j]


def kernel(win):
    return win.split("_")[1]


def later(win):
    return not win.endswith("__o0")


def scores(y, risk, credit):
    fixed = y[:, 1] > 0
    observed = y[:, 2] > 0
    return {
        "gap": (risk[:, 0] > 0).astype(float),
        "name": (y[:, 0] > 0).astype(float),
        "fixed": fixed.astype(float),
        "observed": observed.astype(float),
        "robust": (fixed & observed).astype(float),
        "blend": (fixed.astype(float) + observed) * 0.5,
        "stall": np.log1p(y[:, 3].astype(float)) / np.log1p(4095),
        "credit": np.minimum(credit.mean(axis=1), 1),
        "multi": (y[:, 1] > 1).astype(float),
        "lanes": np.minimum(4, y[:, 1]) / 4,
    }


def sampled(w, tag):
    d = RAW / w
    ids = np.fromfile(d / "sample.bin", "<u4")
    x = np.fromfile(d / ("sample" + tag + ".bin"), "<u2").reshape(-1, 32)
    assert len(ids) == len(x)

    def select(file, cols, dtype="<u4"):
        return np.memmap(d / file, dtype=dtype, mode="r").reshape(-1, cols)[ids]

    y = select("labels.bin", 8)
    return x, scores(
        y, select("risk.bin", 2), np.fromfile(d / "sample_credit.bin", "<f4").reshape(len(ids), 2)
    )


def quantize(p):
    return np.rint(np.clip(p, 0, 1) * 255).astype(np.uint8)


def metrics(truth, q):
    # Group all ties in one threshold step. AP uses no test-set calibration.
    mass = np.bincount(q, minlength=256)[::-1]
    hit = np.bincount(q, weights=truth, minlength=256)[::-1]
    tp = np.cumsum(hit)
    precision = tp / np.maximum(1, np.cumsum(mass))
    p = np.arange(255, -1, -1) / 255
    return float(np.dot(precision, hit) / max(1, tp[-1])), float(
        (np.dot(mass, p * p) - 2 * np.dot(hit, p) + tp[-1]) / len(q)
    )


def tree_data(model, cols):
    tree = model.tree_
    # The split tests operate directly on nonnegative integer feature values.
    return [
        [
            int(tree.children_left[i]),
            int(tree.children_right[i]),
            cols[tree.feature[i]] if tree.feature[i] >= 0 else -1,
            int(np.floor(tree.threshold[i])),
            *quantize(tree.value[i, :, 0]).tolist(),
        ]
        for i in range(tree.node_count)
    ]


def trial(job, verify=None):
    from sklearn.tree import DecisionTreeRegressor

    name, group, target, depth, tag, holdout = job
    cols = SETS[group]
    folds = sorted({kernel(w) for w in CACHE}) if holdout else ["all"]
    results = []
    for fold in folds:
        train = [w for w in CACHE if not later(w) and kernel(w) != fold]
        test = [w for w in CACHE if later(w) and (fold == "all" or kernel(w) == fold)]
        x = np.concatenate([CACHE[w][0][:, cols] for w in train])
        outputs = target.split("+")
        y = np.concatenate([np.column_stack([CACHE[w][1][key] for key in outputs]) for w in train])
        model = DecisionTreeRegressor(
            max_depth=depth, min_samples_leaf=128, random_state=CFG["seed"]
        )
        model.fit(x, y)
        used = [cols[i] for i in np.unique(model.tree_.feature) if i >= 0]
        nodes = tree_data(model, cols)
        key = name + ("_out_" + fold if holdout else "")
        if verify is not None:
            if nodes != verify[key]:
                raise ValueError(f"Refitted {key} tree differs from gates.json")
        elif name in (*DEPLOY, *EXTRA):
            (RAW / "trees" / (key + ".txt")).write_text(
                str(len(nodes))
                + " "
                + str(len(outputs))
                + "\n"
                + "".join(" ".join(map(str, line)) + "\n" for line in nodes)
            )
        for w in test:
            values, truth = CACHE[w]
            q = quantize(model.predict(values[:, cols]).reshape(len(values), -1))
            for j, output in enumerate(outputs):
                pred = q[:, j]
                record = {
                    "model": name,
                    "inputs": group,
                    "objective": output,
                    "slots": tag,
                    "split": "unseen" if holdout else "later",
                    "window": w,
                    "depth": depth,
                    "nodes": len(nodes),
                    "leaves": model.get_n_leaves(),
                    "features": len(cols),
                    "used_features": len(used),
                    "samples": len(pred),
                    "used": "/".join(NAMES[i] for i in used),
                }
                for field in ("gap", "name", "fixed", "observed", "robust", "multi"):
                    ap, brier = metrics(truth[field], pred)
                    record[field + "_ap"] = ap
                    record[field + "_brier"] = brier
                results.append(record)
                if (
                    verify is None
                    and name in (*DEPLOY, *EXTRA)
                    and (not holdout or name == "portable")
                ):
                    pred[::64].tofile(RAW / w / (key + "_" + output + ".check"))
    print(name, tag, "unseen" if holdout else "later", flush=True)
    return results


EXTRA = ("lean", "lean_credit")
DEPLOY = (
    "full",
    "portable",
    "tiny",
    "gap",
    "name",
    "fixed",
    "observed",
    "credit",
    "stall",
    "joint",
    "shallow",
    "deep",
    "tap",
    "drop_time",
)


def plans():
    for i, feature in enumerate(NAMES):
        name = "omit_" + feature
        yield (name, name, "blend", 6, "32", False)
    for group in SETS:
        if group.startswith("omit_"):
            continue
        yield (group, group, "blend", 6, "32", False)
        yield (group, group, "blend", 6, "32", True)
    for label in ("gap", "name", "fixed", "observed", "robust", "credit", "stall"):
        for held in (False, True):
            yield (label, "portable", label, 6, "32", held)
    for held in (False, True):
        yield ("joint", "portable", "gap+fixed+observed+multi+lanes", 6, "32", held)
    for depth, name in [
        (3, "shallow"),
        (4, "depth4"),
        (5, "depth5"),
        (7, "depth7"),
        (8, "deep"),
        (10, "depth10"),
    ]:
        for held in (False, True):
            yield (name, "portable", "blend", depth, "32", held)


def summarize(rows):
    groups = {}
    for r in rows:
        k = (r["model"], r["objective"], r["split"], r["slots"])
        groups.setdefault(k, []).append(r)
    out = []
    for group in groups.values():
        assert len(group) == 8
        meta = {k: v for k, v in group[0].items() if k not in ("window", "used")}
        for k in (
            "nodes",
            "leaves",
            "used_features",
            *[k for k in meta if k.endswith(("_ap", "_brier"))],
        ):
            meta[k] = float(np.mean([r[k] for r in group]))
        out.append(meta)
    return out


def check_fit():
    """Refit both controls from saved samples without changing the experiment."""
    images = json.loads((OUT / "gates.json").read_text())
    reference = {
        (r["model"], r["window"]): r
        for r in read(OUT / "probe_windows.csv")
        if r["split"] == "later"
    }
    for job in plans():
        if job[0] not in ("gap", "credit") or job[-1]:
            continue
        rows = trial(job, verify=images)
        for row in rows:
            prior = reference[row["model"], row["window"]]
            for field in row:
                if field.endswith(("_ap", "_brier")):
                    np.testing.assert_allclose(
                        row[field], float(prior[field]), rtol=1e-10, atol=1e-12
                    )
        print(f"{job[0]} tree and all metrics match across {len(rows)} later windows.")


CACHE = {}
if __name__ == "__main__":
    import multiprocessing as mp

    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument(
        "--verify",
        action="store_true",
        help="refit the two main trees and check their saved scores without writing files",
    )
    a = p.parse_args()
    CACHE = {r["window"]: sampled(r["window"], "32") for r in windows()}
    if a.verify:
        check_fit()
        raise SystemExit(0)
    (RAW / "trees").mkdir(exist_ok=True)
    rows = []
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("fork")) as pool:
        rows = [r for result in pool.map(trial, plans()) for r in result]
    for tag, *_ in CFG["state"]:
        if tag == "32":
            continue
        for w in CACHE:
            x = np.fromfile(RAW / w / ("sample" + tag + ".bin"), "<u2").reshape(-1, 32)
            assert x.shape == CACHE[w][0].shape
            CACHE[w] = x, CACHE[w][1]
        for held in (False, True):
            rows.extend(trial(("state_" + tag, "portable", "blend", 6, tag, held)))
    save("probes.csv", summarize(rows))
    save("probe_windows.csv", rows)
    save(
        "inputs.csv",
        [
            {
                "number": i,
                "name": n,
                "group": next((g for g, ids in GROUPS.items() if i in ids), "tap"),
            }
            for i, n in enumerate(NAMES)
        ],
    )
