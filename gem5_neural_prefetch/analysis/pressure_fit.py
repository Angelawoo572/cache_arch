"""Fit an integer root-policy Indicator on matched early gem5 trajectories.

Each label compares cycles over the next fixed number of committed loads.
The states come from two complete runs, so these are trajectory proxies.
Only a live run can measure the cost and benefit of switching policies.
"""

import hashlib
import itertools
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")

import numpy as np
from address_data import EARLY
from brain_c_fit import encode
from brain_c_train import pr
from group_trials import ROOT, SEEDS, STUDY, read, write
from list_trials import freeze
from route_fit import EPOCHS, HIDDEN, LEARNING, resources, score
from route_joint import _grad

OUT = ROOT / "schedule"
FEATURES = ["link", "jobs", "fifo", "ml", "miss", "exposed", "pace", "edges"]
PERIODS = (1, 4, 16)
CHUNK = 256
INDEX = list(range(len(FEATURES)))
MASKS = {"full": INDEX, "blind": INDEX[4:], "pressure": INDEX[:4]}
ARMS = ("parent", "grant")
ROW = np.dtype([("x", "i1", 16), ("delta", "<i8")])
SPLITS = ("train", "calibrate", "validate")


def trajectory(path):
    with path.open() as f:
        assert f.readline().strip().split(",") == ["epoch", "cycles", *FEATURES], path
        data = np.loadtxt(f, dtype="i8", delimiter=",", ndmin=2)
    assert data.shape[1] == 2 + len(FEATURES)
    assert np.array_equal(data[:, 0], np.arange(len(data))), path
    assert (data[:, 1] > 0).all() and ((data[:, 2:] >= 0) & (data[:, 2:] <= 127)).all()
    return data[:, 1:]


def pairs():
    runs = read(OUT / "pairs_runs.csv")
    index = {(r["window"], r["arm"]): r for r in runs}
    assert len(index) == len(runs) and set(index) == set(itertools.product(EARLY, ARMS))
    assert {int(r["seed"]) for r in runs} == {SEEDS[0]}
    result = {}
    for window in EARLY:
        paths = [STUDY / index[window, a]["run"] / "m5out/pressure.csv" for a in ARMS]
        result[window] = np.stack([trajectory(p) for p in paths], axis=1)
    return result


def split(pair, period):
    """Keep the target span identical across periods, including at boundaries."""
    block = max(PERIODS)
    assert period in PERIODS and block % period == 0
    units = len(pair) // block
    # Independent chronological partitions per window. An entire maximum
    # period initializes each partition. Never use a label across a boundary.
    boundaries = (0, units // 2, 3 * units // 4, units)
    result = {}
    for name, lo, hi in zip(SPLITS, boundaries, boundaries[1:]):
        assert hi - lo >= 2, (name, len(pair))
        view = pair[lo * block : hi * block].reshape(-1, period, 2, 1 + len(FEATURES))
        sums = view.sum(axis=1, dtype="i8")
        skip = block // period
        previous = sums[skip - 1 : -1, :, 1:] // period
        delta = sums[skip:, 0, 0] - sums[skip:, 1, 0]
        rows = np.zeros(2 * len(delta), dtype=ROW)
        rows["x"][:, INDEX] = previous.reshape(-1, len(INDEX))
        rows["delta"] = np.repeat(delta, 2)
        result[name] = rows
    return result


def fit(rows, mask, hidden, seed, lr, checkpoints):
    """Use the gate optimizer with loss weighted by absolute cycle difference."""
    x = np.ascontiguousarray(rows["x"][:, INDEX], dtype="f") / 32
    delta = rows["delta"]
    y = (delta > 0).astype("f")
    weight = np.abs(delta).astype("f")
    if weight.any():
        weight /= weight.mean()
    rng = np.random.default_rng(seed)
    params = (
        rng.normal(0, np.sqrt(2 / len(INDEX)), (len(INDEX), hidden)).astype("f"),
        np.full(hidden, 0.1, "f"),
        rng.normal(0, np.sqrt(2 / hidden), hidden).astype("f"),
        np.zeros(1, "f"),
    )
    # Keep identical dimensions and MAC reservations even when inputs are removed.
    inactive = [j for j in INDEX if j not in MASKS[mask]]
    x[:, inactive] = 0
    params[0][inactive] = 0
    m, v = ([np.zeros_like(p) for p in params] for _ in range(2))
    t = 0
    for epoch in range(1, max(checkpoints) + 1):
        order = rng.permutation(len(rows))
        for start in range(0, len(order), 1024):
            i = order[start : start + 1024]
            _, grads = _grad(x[i], None, None, y[i], weight[i], params)
            t += 1
            alpha = lr * np.sqrt(1 - 0.999**t) / (1 - 0.9**t)
            for p, g, mt, vt in zip(params, grads, m, v, strict=True):
                mt *= 0.9
                mt += 0.1 * g
                vt *= 0.999
                vt += 0.001 * g * g
                p -= alpha * mt / (np.sqrt(vt) + 1e-8)
        if epoch in checkpoints:
            yield epoch, encode(*params)


def choose_cut(scores, delta):
    """Maximize summed proxy gain over unbroken integer ties on calibration only."""
    order = np.argsort(-scores, kind="stable")
    z = scores[order]
    ends = np.r_[np.flatnonzero(z[:-1] != z[1:]), len(z) - 1]
    gain = delta[order].cumsum()[ends]
    best = int(gain.argmax())
    if gain[best] <= 0:
        return int(np.iinfo("i4").max)  # Always parent
    if ends[best] == len(z) - 1:
        return int(np.iinfo("i4").min)  # Always grant
    return int(z[ends[best]])


def metrics(rows, scores, cut):
    # Two possible input histories for each label. Average them, counting
    # each fixed-work period once. Positive gain means fewer proxy cycles.
    delta = rows["delta"][::2]
    take = scores.reshape(-1, 2) >= cut
    by_arm = delta @ take.astype("i8")
    saved = float(by_arm.mean())
    grant = int(delta.sum())
    return {
        "periods": len(delta),
        "positives": int((delta > 0).sum()),
        "ties": int((delta == 0).sum()),
        "ap": float(pr(rows["delta"] > 0, scores)),
        "grant_rate": float(take.mean()),
        "disagreement": float((take[:, 0] != take[:, 1]).mean()),
        "grant_vs_parent": grant,
        "oracle_vs_parent": int(delta[delta > 0].sum()),
        "gain_vs_parent": saved,
        "gain_vs_grant": saved - grant,
        "gain_vs_best": saved - max(grant, 0),
        "from_parent_vs_parent": int(by_arm[0]),
        "from_grant_vs_parent": int(by_arm[1]),
    }


def candidates(data, period, mask, hidden, seed, lr, checkpoints):
    cal, dev = data["calibrate"], data["validate"]
    for epoch, image in fit(data["train"], mask, hidden, seed, lr, checkpoints):
        cut = choose_cut(score(cal, INDEX, image), cal["delta"])
        cost = resources(len(INDEX), hidden)
        row = dict(
            mask=mask,
            period=period,
            hidden=hidden,
            seed=seed,
            lr=lr,
            epochs=epoch,
            cut=cut,
            train_periods=len(data["train"]) // 2,
            calibration_periods=len(cal) // 2,
            **cost,
            macs_per_load=cost["macs"] / (period * CHUNK),
            idle_first_visible=cost["latency"] + 3,  # Two I/O cycles and strict publication.
            **metrics(dev, score(dev, INDEX, image), cut),
        )
        yield row, image


def export(path, image, cut, data, checker):
    w, b, v, d, shift = image
    cost = resources(len(INDEX), len(b))
    with path.open("w") as f:
        print("route1", len(INDEX), len(b), shift, cost["ii"], cost["latency"], cut, file=f)
        print(*INDEX, file=f)
        np.savetxt(f, np.c_[b, w.T], fmt="%d")
        print(int(d[0]), *v, file=f)
    test = np.concatenate(list(data.values()))
    raw = subprocess.check_output([checker, path], input=test["x"].tobytes())
    expected = score(test, INDEX, image)
    assert np.array_equal(np.frombuffer(raw, "<i4"), expected), path
    return {"checked_rows": len(test), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    runs = pairs()
    screen, datasets, windows = [], {}, {}
    for period in PERIODS:
        parts = {w: split(r, period) for w, r in runs.items()}
        data = {k: np.concatenate([p[k] for p in parts.values()]) for k in SPLITS}
        datasets[period] = data
        windows[period] = {w: p["validate"] for w, p in parts.items()}
        for mask, hidden, lr in itertools.product(MASKS, HIDDEN, LEARNING):
            trials = candidates(data, period, mask, hidden, SEEDS[0], lr, EPOCHS)
            screen.extend(r for r, _ in trials)
        print("screened", period, "chunks", flush=True)
    assert len({r["grant_vs_parent"] for r in screen}) == 1
    screen.sort(
        key=lambda r: (-r["gain_vs_best"], r["macs_per_load"], r["model_bytes"], r["epochs"])
    )
    write(OUT / "pressure_screen.csv", screen)
    # Keep the pressure intervention and its matched ablation even if another
    # mask wins offline. The unrestricted ranking is preserved in the screen.
    best = next(r for r in screen if r["mask"] == "full")
    config = {k: best[k] for k in ("period", "hidden", "lr", "epochs")}
    freeze(
        OUT / "pressure.json",
        dict(
            **config,
            chunk_loads=CHUNK,
            features=FEATURES,
            masks=MASKS,
            source_seed=SEEDS[0],
            selection="Highest validation gain over the better constant among full models",
            label="Next period parent cycles minus grant cycles, weighted by absolute difference",
            split="Per early window, half train, quarter calibrate, quarter validate. "
            "Align to 16 chunks and reserve the first 16 of each split for history.",
        ),
    )
    period = config["period"]
    data = datasets[period]
    models = OUT / "models"
    models.mkdir(parents=True, exist_ok=True)
    selected, by_window = [], []
    with TemporaryDirectory(dir=STUDY.parent / ".runtime") as tmp:
        checker = Path(tmp) / "check"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-O3",
                STUDY / "analysis/route_check.cc",
                "-o",
                checker,
            ],
            env={**os.environ, "TMPDIR": tmp},
            check=True,
        )
        for mask, seed in itertools.product(("full", "blind"), SEEDS):
            ((row, image),) = candidates(
                data, period, mask, config["hidden"], seed, config["lr"], [config["epochs"]]
            )
            if seed == SEEDS[0]:
                assert row in screen
            path = models / f"{mask}_{seed}.txt"
            selected.append({**row, **export(path, image, row["cut"], data, checker)})
            for w, part in windows[period].items():
                by_window.append(
                    dict(
                        mask=mask,
                        seed=seed,
                        window=w,
                        **metrics(part, score(part, INDEX, image), row["cut"]),
                    )
                )
    write(OUT / "pressure_selected.csv", selected)
    write(OUT / "pressure_windows.csv", by_window)


if __name__ == "__main__":
    main()
