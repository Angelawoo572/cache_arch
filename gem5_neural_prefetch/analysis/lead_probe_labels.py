"""Audit the integer choice of query distance at a fixed destination."""

import numpy as np
import qgate as q
from query_unique import Targets
from lead_probe import OUT, QUERY, SEEDS, read, online


def labels():
    validation = q.dataset("validation")
    target = Targets(validation)
    f, gain, cost, w = validation
    # Lead L targets position i+L. Compare all six actions at the *same*
    # target ordinal. A shorter lead has a different triggering context.
    valid = np.zeros((len(q.LEADS), len(target.ceiling)), dtype=bool)
    credits = np.zeros_like(valid, dtype=float)
    reads = np.zeros_like(credits)
    for j in range(len(q.LEADS)):
        ids = target.index[:, j]
        assert len(set(ids)) == len(ids)
        valid[j, ids] = True
        credits[j, ids] = gain[:, j]
        reads[j, ids] = cost[:, j]
    common = valid.all(axis=0)
    assert np.all(np.diff(credits[:, common], axis=0) >= 0)
    rows = []
    for j, lead in enumerate(q.LEADS):
        per_source = gain[:, j]
        selected = np.ones(len(w), dtype=bool)
        data, _ = target.measure(target.index[:, j], per_source, cost[:, j], w, selected)
        rows.append(dict(lead=lead, sources=len(f),
                         common_targets=common.sum(),
                         aligned_gain=credits[j, common].sum(), aligned_reads=reads[j, common].sum(),
                         at_ceiling=(credits[j, common] == target.ceiling[common]).sum(),
                         ceiling=target.ceiling[common].sum(),
                         source_strict_best=(per_source > np.sort(gain, axis=1)[:, -2]).sum(),
                         **data))
    online.write(OUT / "labels.csv", rows)


def margins():
    cases = []
    fits = [r for r in read(QUERY / "unique.csv") if int(r["chosen"])]
    assert len(fits) == len(SEEDS)
    for split in ("train", "validation"):
        f, gain, cost, w = q.dataset(split)
        distinct = len(np.unique(f, axis=0))
        for r in fits:
            seed = int(r["seed"])
            image = QUERY / "models" / str(seed) / "unique.txt"
            weights = np.loadtxt(image, skiprows=1, dtype=int, ndmin=2)
            net = (weights[:, 2:].T, weights[:, 0], weights[:, 1])
            cutoff = int(r["cut"])
            assert image.read_text() == q.pack(net, cutoff)
            z = q.score(net, q.expand(f)).reshape(gain.shape)
            selected = np.argmax(z, axis=1)
            fired = np.max(z, axis=1) >= cutoff
            margin = z[:, -1] - z[:, :-1].max(axis=1)
            # Test if context replacement with a single observed mode can
            # change the action. This does not alter the upstream detector.
            unique, count = np.unique(f, axis=0, return_counts=True)
            popular = q.score(net, q.expand(unique[[count.argmax()]]))
            const = int(q.LEADS[popular.argmax()]) if popular.max() >= cutoff else -1
            actions = np.where(fired, q.LEADS[selected], -1)
            d = dict(split=split, seed=seed, label=r["label"], width=len(weights),
                     contexts=distinct, queries=len(f), cutoff=cutoff,
                     n_fired=fired.sum(), n_skip=(~fired).sum(),
                     n_strictly_increasing=np.all(np.diff(z, axis=1) > 0, axis=1).sum(),
                     n_nondecreasing=np.all(np.diff(z, axis=1) >= 0, axis=1).sum(),
                     min_peak=int(z.max(axis=1).min()),
                     min_16_margin=int(margin.min()), median_16_margin=np.median(margin),
                     modal_context_lead=const, changes=(actions != const).sum())
            for lead in q.LEADS:
                k = "lead_" + str(lead)
                d[k] = int((actions == lead).sum())
                if split == "validation":
                    assert d[k] == int(r[k])
            cases.append(d)
    online.write(OUT / "margins.csv", cases)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    labels()
    margins()
