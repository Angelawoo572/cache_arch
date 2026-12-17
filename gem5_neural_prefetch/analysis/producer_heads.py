"""Train multi-head producer discovery on the original B reservoirs.

Heads independently score the consumer's legal producer keys plus null.
Select the architecture and cut on early data only. Replay the exported
integer heads and compare every result with the live C++ implementation.
"""

import argparse
import csv
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import ceil
from statistics import mean, stdev

import numpy as np
from address_data import CFG, EARLY, LATER, ROOT, SEEDS
from discover_train import parameters, scores, update
from typed_b_data import MODELS as ARCHIVE
from typed_b_data import OUT as OLD
from typed_b_data import WORK as FRAMES
from typed_b_fit import FRAME, inputs, samples

OUT = OLD.parent / "producer"
WORK = FRAMES.parent / "producer"
MODELS = OUT / "models"
CHECK = WORK / "producer_check"
ORIGINAL = json.loads((OLD / "architecture.json").read_text())
HISTORY = ORIGINAL["h"]
LABEL = ORIGINAL["label"]
HEADS = (2, 4)
FEATURES = FRAME["q"].shape[0]
LANES = CFG["mac_lanes"]
LUT = np.rint(255 * np.exp(-np.arange(128) / 16)).astype("i4")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / f"{name}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def initial(seed, heads, dim):
    # Reproduce the first head's original initialization, including the null.
    bank = [parameters(seed if i == 0 else [seed, i], HISTORY, dim) for i in range(heads)]
    return (
        np.column_stack([w[0] for w in bank]),
        np.column_stack([w[1] for w in bank]),
        np.stack([w[2][-1] for w in bank]),
    )


def loss_grad(p, q, k, y, valid):
    """Cross-entropy against future confirmation credit shared by competing keys."""
    query, key, null = p
    heads, dim = null.shape
    n, slots = valid.shape
    rows = k.reshape(-1, FEATURES)
    ceiling = 127 / 32
    a = np.clip(q @ query, -ceiling, ceiling).reshape(n, heads, dim)
    b = np.clip(rows @ key, -ceiling, ceiling).reshape(n, slots, heads, dim)
    z = np.empty((n, heads, slots + 1), a.dtype)
    dots = np.einsum("nhd,nkhd->nhk", a, b)
    z[:, :, :-1] = np.where(valid[:, None], dots, -1e6)
    z[:, :, -1] = np.einsum("nhd,hd->nh", a, null)
    z -= z.max(2, keepdims=True)
    exp = np.exp(z)
    denom = exp.sum(2, keepdims=True)
    prob = exp / denom
    logp = z - np.log(denom)

    # Derivative of log(mean_h p_h). Each key's mass is distributed
    # across heads in proportion to the probability each head gave it.
    high = logp.max(axis=1, keepdims=True)
    mass = np.exp(logp - high)
    total = mass.sum(axis=1)
    loss = -(y * (high[:, 0] + np.log(total / heads))).sum() / n
    credit = mass * (y / total)[:, None]
    dz = (prob * credit.sum(axis=2, keepdims=True) - credit) / n
    da = np.einsum("nhk,nkhd->nhd", dz[:, :, :-1], b) + dz[:, :, -1:] * null
    db = np.einsum("nhk,nhd->nkhd", dz[:, :, :-1], a)
    dnull = np.einsum("nh,nhd->hd", dz[:, :, -1], a)
    da *= np.abs(a) < ceiling
    db *= np.abs(b) < ceiling
    return loss, (q.T @ da.reshape(n, -1), rows.T @ db.reshape(n * slots, -1), dnull)


def fit(f, seed, heads, dim, rate, epochs):
    training = inputs(f, HISTORY, LABEL)
    ids = np.flatnonzero(training[-1].any(1))
    p = list(initial(seed, heads, dim))
    m = [np.zeros_like(w) for w in p]
    v = [np.zeros_like(w) for w in p]
    step = 0
    bs = CFG["batch"] * 2
    rng = np.random.default_rng(seed)
    for epoch in range(1, max(epochs) + 1):
        order = rng.permutation(ids)
        for start in range(0, len(ids), bs):
            idx = order[start : start + bs]
            _, g = loss_grad(p, *(a[idx] for a in training))
            step += 1
            update(p, m, v, g, step, rate)
        if epoch in epochs:
            yield epoch, tuple(np.clip(np.rint(a * 32), -127, 127).astype("i4") for a in p)


def counts(f):
    # The sampler preserves ascending lag. The selected history is a prefix.
    ok = (f["lag"] > 0) & (f["lag"] <= HISTORY)
    n = ok.sum(axis=1)
    assert np.all(ok == (np.arange(ok.shape[1]) < n[:, None]))
    return n


def integer(f, p, count):
    """Return the best real key and its signed margin over null in summed Q10."""
    wq, wk, null = p
    heads, dim = null.shape
    n = len(f)
    valid = np.arange(HISTORY) < count[:, None]
    q = f["q"].astype("i4")
    k = f["key"][:, :HISTORY].reshape(-1, FEATURES).astype("i4")
    a = np.clip((q @ wq + 16) >> 5, -127, 127).reshape(n, heads, dim)
    b = np.clip((k @ wk + 16) >> 5, -127, 127).reshape(n, HISTORY, heads, dim)
    z = np.empty((n, heads, HISTORY + 1), "i4")
    z[:, :, :-1] = np.where(valid[:, None], np.einsum("nhd,nkhd->nhk", a, b), -(1 << 25))
    z[:, :, -1] = np.einsum("nhd,hd->nh", a, null)
    # Scores are Q10. Round the nonnegative distance from the peak to Q4.
    delta = (z.max(2, keepdims=True) - z + 32) >> 6
    weights = LUT[np.minimum(delta, len(LUT) - 1)]
    weights[:, :, :-1] *= valid[:, None]
    total = weights.sum(2, keepdims=True, dtype="i4")
    prob = ((weights << 10) + total // 2) // total
    joint = prob.sum(1, dtype="i4")
    idx = joint[:, :-1].argmax(axis=1)
    margin = joint[np.arange(n), idx] - joint[:, -1]
    margin[count == 0] = 0
    return idx, margin


def threshold(f, count, idx, margin):
    """Maximize useful-key F1 at complete margin ties on the early split."""
    hit = f["gaps"][np.arange(len(f)), idx] > 0
    positive = np.count_nonzero(f["gaps"].max(1))
    active = np.flatnonzero(count)
    order = active[np.argsort(-margin[active])]
    ends = np.r_[np.flatnonzero(np.diff(margin[order])), len(order) - 1]
    f1 = 2 * hit[order].cumsum()[ends] / (positive + ends + 1)
    return int(margin[order[ends[f1.argmax()]]])


def timing(heads, dim, n):
    """Match typed_b::Net. Verification and cache shortcuts are separate."""
    if not n:
        return 0, 0, 0
    k = n + 1
    proj = k * FEATURES * dim
    dot = k * dim
    rounds = ceil(proj / LANES) + ceil(dot / LANES)
    if heads > 1:
        rounds += (k - 1).bit_length() + 1 + k + 11 + 1
    ii = heads * rounds
    return heads * (proj + dot), ii, ii + 1


def ledger(heads, dim):
    params = (2 * FEATURES + 1) * heads * dim
    lut = len(LUT) if heads > 1 else 0
    slots = HISTORY + 1
    # Logical scorer only. History ring, tags, descriptors, cut and leads are
    # unchanged. Heads serialize and reuse projections and normalization state.
    scratch = slots * (2 * dim + 4) if heads == 1 else slots * (dim + 4 + 4 + 2) + 2
    return dict(
        heads=heads,
        dim=dim,
        parameters=params,
        lut_bytes=lut,
        scratch_bytes=scratch,
        bytes=params + lut + scratch + int(heads > 1),
        divider_lanes=slots if heads > 1 else 0,
        **{
            f"{name}_{n}": t
            for n in (1, 2, HISTORY)
            for name, t in zip(("macs", "ii", "latency"), timing(heads, dim, n), strict=True)
        },
    )


def measure(f, count, idx, margin, cut, heads, dim, ref=None):
    sent = (margin >= cut) & (count > 0)
    rows = np.arange(len(f))
    hit = f["gaps"][rows, idx] > 0
    good = hit & sent
    positive = int((f["gaps"].max(1) > 0).sum())
    amb = count > 1
    active = int((count > 0).sum())
    freq = np.bincount(count, minlength=HISTORY + 1)
    work = np.asarray([timing(heads, dim, n) for n in range(HISTORY + 1)])
    macs, ii, latency = freq @ work
    result = {
        "n": len(f),
        "active": active,
        "positive": positive,
        "sent": int(sent.sum()),
        "hits": int(good.sum()),
        "verified": int((sent & (f["exact"][rows, idx] > 0)).sum()),
        "ambiguous": int(amb.sum()),
        "amb_sent": int((amb & sent).sum()),
        "amb_hits": int((amb & good).sum()),
        "amb_first": int((amb & sent & (f["gaps"][:, 0] > 0)).sum()),
        "precision": float(good.sum() / max(1, sent.sum())),
        "recall": float(good.sum() / max(1, positive)),
        "f1": float(2 * good.sum() / max(1, positive + sent.sum())),
        "macs": int(macs),
        "macs_per_active": float(macs / max(1, active)),
        "ii_per_active": float(ii / max(1, active)),
        "latency_per_active": float(latency / max(1, active)),
    }
    if ref is not None:
        old_idx, old_sent = ref
        old_good = (f["gaps"][rows, old_idx] > 0) & old_sent
        common = sent & old_sent
        result.update(
            vs_one_f1=result["f1"] - float(2 * old_good.sum() / max(1, positive + old_sent.sum())),
            extra_hits=int((good & ~old_good).sum()),
            lost_hits=int((old_good & ~good).sum()),
            new_admissions=int((sent & ~old_sent).sum()),
            lost_admissions=int((old_sent & ~sent).sum()),
            common_ambiguous=int((amb & common).sum()),
            rank_changes=int((common & (idx != old_idx)).sum()),
            rank_gains=int((common & good & ~old_good).sum()),
            rank_losses=int((common & ~good & old_good).sum()),
        )
    return result


def screen(cfg):
    heads, dim, rate = cfg
    cal = samples("eval")
    count = counts(cal)
    rows = []
    for epoch, model in fit(samples("train"), SEEDS[0], heads, dim, rate, CFG["epochs"]):
        idx, margin = integer(cal, model, count)
        cut = threshold(cal, count, idx, margin)
        rows.append(
            dict(
                heads=heads,
                dim=dim,
                rate=rate,
                epoch=epoch,
                cut=cut,
                **measure(cal, count, idx, margin, cut, heads, dim),
            )
        )
    print("calibrated", *cfg, flush=True)
    return rows


def image(heads, seed):
    return ARCHIVE / f"full_{seed}.txt" if heads == 1 else MODELS / f"h{heads}_{seed}.txt"


def export(path, seed, p, cut):
    wq, wk, null = p
    heads, dim = null.shape
    # Preserve support and all three archived leads from this specific seed.
    header = image(1, seed).read_text().splitlines()[0].split()
    assert header[0] == "typed1" and int(header[1]) == HISTORY
    with path.open("w") as f:
        print("typedmulti1", HISTORY, dim, cut, *header[4:8], heads, file=f)
        print(*LUT, file=f)
        for i in range(heads):
            sl = slice(i * dim, (i + 1) * dim)
            print(*wq[:, sl].ravel(), file=f)
            print(*wk[:, sl].ravel(), file=f)
            print(*null[i], file=f)


def read_image(path):
    header, *rows = path.read_text().splitlines()
    tag, h, d, cut, _, _, _, _, *extra = header.split()
    h, d, cut = int(h), int(d), int(cut)
    assert h == HISTORY
    if tag == "typed1":
        q, k, z = (np.fromstring(r, dtype="i4", sep=" ") for r in rows)
        emb = np.zeros((h + 1, d), "i4")
        emb[-1] = z
        return (q.reshape(FEATURES, d), k.reshape(FEATURES, d), emb), cut
    assert tag == "typedmulti1"
    (heads,) = map(int, extra)
    assert np.array_equal(np.fromstring(rows[0], dtype="i4", sep=" "), LUT)
    wq, wk, null = [
        np.stack([np.fromstring(r, dtype="i4", sep=" ") for r in rows[j::3]]) for j in (1, 2, 3)
    ]
    assert null.shape == (heads, d)
    q = np.column_stack(list(wq.reshape(heads, FEATURES, d)))
    k = np.column_stack(list(wk.reshape(heads, FEATURES, d)))
    return (q, k, null), cut


def choose(pool):
    # Reuse the earlier history and label. Compare widths from the previous
    # sweep plus a parameter-matched split of the original projection.
    widths = {int(r["d"]) for r in read(OLD / "screen.csv")}
    variants = [(h, d) for h in HEADS for d in sorted(widths | {ORIGINAL["d"] // h}) if d]
    jobs = [(h, d, rate) for (h, d), rate in product(variants, CFG["lr"])]
    rows = [r for batch in pool.map(screen, jobs) for r in batch]
    rows.sort(key=lambda r: (-r["f1"], r["macs"], r["epoch"]))
    write("screen", rows)
    config = [
        {"heads": 1, "dim": ORIGINAL["d"], "rate": ORIGINAL["rate"], "epoch": ORIGINAL["epoch"]}
    ]
    for h in HEADS:
        winner = next(r for r in rows if r["heads"] == h)
        config.append({k: winner[k] for k in ("heads", "dim", "rate", "epoch")})
    for r in config:
        r.update(history=HISTORY, label=LABEL)
    (OUT / "architecture.json").write_text(json.dumps(config, indent=2) + "\n")
    write("cost", [ledger(c["heads"], c["dim"]) for c in config])
    return config


def windows(later):
    data = read(OLD / "frames.csv")
    sizes = {r["window"]: int(r["sampled_eval"]) for r in data}
    start = 0
    for w in LATER if later else EARLY:
        end = start + sizes[w]
        yield w, slice(start, end)
        start = end
    yield "all", slice(0, start)


def baseline(f, count, seed):
    p, cut = read_image(image(1, seed))
    idx, margin = scores({"q": f["q"], "key": f["key"], "count": count}, p)
    margin[count == 0] = 0
    return idx, margin, cut


def report(job):
    spec, seed, later = job
    heads, dim = spec["heads"], spec["dim"]
    f = samples("test" if later else "eval")
    count = counts(f)
    old_idx, old_margin, old_cut = baseline(f, count, seed)
    old_sent = (count > 0) & (old_margin >= old_cut)
    path = image(heads, seed)
    if heads == 1:
        idx, margin, cut = old_idx, old_margin, old_cut
    else:
        if not later:
            ((_, model),) = fit(samples("train"), seed, heads, dim, spec["rate"], [spec["epoch"]])
            cut = threshold(f, count, *integer(f, model, count))
            export(path, seed, model, cut)
        restored, cut = read_image(path)
        if not later:
            for wanted, seen in zip(model, restored, strict=True):
                np.testing.assert_array_equal(wanted, seen)
        idx, margin = integer(f, restored, count)
    expected = np.column_stack((np.where((count > 0) & (margin >= cut), idx, -1), margin))
    cpp = subprocess.check_output([CHECK, path], input=f.tobytes())
    np.testing.assert_array_equal(np.frombuffer(cpp, "<i4").reshape(-1, 2), expected)
    stamp = {
        "heads": heads,
        "seed": seed,
        "cut": cut,
        "path": str(path.relative_to(ROOT)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "choices_sha256": hashlib.sha256(cpp).hexdigest(),
        "rows": len(f),
        "cpp_mismatches": 0,
    }
    rows = []
    for w, sl in windows(later):
        metric = measure(
            f[sl], count[sl], idx[sl], margin[sl], cut, heads, dim, (old_idx[sl], old_sent[sl])
        )
        rows.append(dict(heads=heads, seed=seed, scope=w, cut=cut, **metric))
    assert rows[-1]["n"] == len(f)
    if later and heads == 1:
        old = next(
            r for r in read(OLD / "heldout.csv") if r["omit"] == "full" and int(r["seed"]) == seed
        )
        for field in ("n", "positive", "sent", "hits", "ambiguous", "amb_hits", "macs"):
            assert rows[-1][field] == int(old[field]), (field, seed)
    print("checked", heads, seed, rows[-1]["f1"], flush=True)
    return stamp, rows


def aggregate(rows, later):
    result = []
    for h, (w, _) in product((1, *HEADS), windows(later)):
        data = [r for r in rows if r["heads"] == h and r["scope"] == w]
        assert {r["seed"] for r in data} == set(SEEDS)
        metrics = {"heads": h, "scope": w, "seeds": len(data)}
        for k in list(data[0])[4:]:
            values = [r[k] for r in data]
            metrics[k] = mean(values)
            metrics[k + "_sd"] = stdev(values)
        result.append(metrics)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--later", action="store_true")
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-O3",
            ROOT / "analysis/producer_check.cc",
            "-o",
            CHECK,
        ],
        check=True,
    )
    subprocess.run([CHECK], check=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        if args.later:
            config = json.loads((OUT / "architecture.json").read_text())
            for r in read(OUT / "early_images.csv"):
                path = image(int(r["heads"]), int(r["seed"]))
                assert hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"]
        else:
            config = choose(pool)
        jobs = product(config, SEEDS, [args.later])
        stamps, batches = zip(*pool.map(report, jobs), strict=True)
    rows = [r for batch in batches for r in batch]
    stage = "later" if args.later else "early"
    write(stage + "_images", stamps)
    write(stage, rows)
    write(stage + "_summary", aggregate(rows, args.later))


if __name__ == "__main__":
    main()
