"""Describe value-to-address matches and available lead in intact NoPF windows."""

import json
from types import SimpleNamespace

import numpy as np
from np_join import run_info
from np_streams import EV_MISS, Capture, cache_fields
from transfer_inputs import ADDED, MICRO, OUT, ROOT, length, online

# Mirror Stream::generate in typed_b.hh. Keep the history of the frozen model.
HISTORY = json.loads((ROOT / "measurement/brain/b/architecture.json").read_text())["h"]
FORMS = (0, 1, 2, 3, -6, -5, -3)
HORIZON = 1024
PREVIOUS_LIMIT = 32 - 16  # Ring - History
KINDS = ("unmatched", "pointer_same", "pointer_other", "scaled", "base", "packed")
BLOCK = 262144


def load(window):
    """Stream the demand miss join of np_join.Arm without retaining S6."""
    run = ROOT / "raw/runs" / f"{window}__nopf"
    cap, info = Capture(run / "capture"), run_info(run)
    counts = cap.counts
    warm, roi = length(window)
    if (
        info["arm"] != "nopf"
        or info["warmup_instructions"] != warm
        or info["measured_instructions"] != roi
        or counts["instructions_before_window"] != warm
        or counts["instructions_at_finish"] != warm + roi
        or counts["finish_tick"] <= counts["enable_tick"]
    ):
        raise ValueError(f"{window} has inconsistent NoPF boundaries")
    s2, s4, s6 = (cap.stream(k) for k in ("load", "load_time", "cache"))
    n = counts["committed_loads"]
    if (
        not n
        or n != s2.rows
        or n != s4.rows
        or any(s.rows != counts["rows"][s.name] for s in (s2, s4, s6))
    ):
        raise ValueError(f"{window} has inconsistent stream sizes")

    pc, va, value, issue, ready, commit = (np.empty(n, "i8") for _ in range(6))
    width, seq = np.zeros(n, "u1"), np.empty(n, "u8")
    for lo in range(0, n, BLOCK):
        r = slice(lo, lo + BLOCK)
        a, b = s2.read(lo, r.stop), s4.read(lo, r.stop)
        pc[r], va[r], value[r] = a[:, 1], a[:, 2], a[:, 4]
        # A valid scalar has no split, wide or missing-data flag.
        flags = a[:, 3]
        width[r] = np.where(np.isin(flags, (1, 2, 4, 8)), flags, 0)
        seq[r], issue[r], commit[r] = b[:, 0], b[:, 4], b[:, 7]
        data = b[:, 5].astype("i8")
        good = ((b[:, 8] & 1) != 0) & (issue[r] > 0) & (data > issue[r]) & (data <= commit[r])
        ready[r] = np.where(good, data, 0)
    if np.any(seq[1:] <= seq[:-1]) or np.any(commit[1:] < commit[:-1]):
        raise ValueError(f"{window} has out-of-order retired loads")
    # No supported offset can map larger values into low x86 user VAs without wrap.
    value[(value < 0) | (value >= 1 << 50)] = -1

    miss = np.zeros(n, bool)
    for lo in range(0, s6.rows, BLOCK):
        events = s6.read(lo, lo + BLOCK)
        f = cache_fields(events[:, 1])
        demand = ~(f["inst"] | f["evict"] | f["hwpf"] | f["swpf"])
        who = events[demand & (f["level"] == 2) & (f["event"] == EV_MISS), 4]
        pos = np.minimum(np.searchsorted(seq, who), n - 1)
        miss[pos[seq[pos] == who]] = True
    return SimpleNamespace(
        pc=pc,
        va=va,
        value=value,
        width=width,
        miss=miss,
        issue=issue,
        ready=ready,
        commit=commit,
        period=info["clock_period_ticks"],
    )


def history(t):
    order = np.argsort(t.pc, kind="stable")
    prev = np.arange(len(order), dtype="i4")  # First observation points to itself.
    same = t.pc[order[1:]] == t.pc[order[:-1]]
    prev[order[1:][same]] = order[:-1][same]
    step = t.va - t.va[prev]
    regular = (
        (step != 0)
        & (np.abs(step) < 32767)
        & (step == step[prev])
        & (t.width > 0)
        & (t.width == t.width[prev])
        & (t.width == t.width[prev[prev]])
    )
    return prev, regular


def offset(value, form):
    return value << form if form >= 0 else (value >> -form) << (-form - 3)


def match(t):
    """Assign each target once. Prefer a direct address, then a repeated transform."""
    prev, regular = history(t)
    n = len(prev)
    lag, kind, shift = np.zeros((3, n), "i1")
    base = np.zeros(n, "i8")
    for lo in range(0, n, BLOCK):
        rows = np.arange(lo, min(lo + BLOCK, n), dtype="i4")
        rows = rows[t.width[rows] > 0]
        for k in range(1, HISTORY + 1):
            d = rows[(rows >= k) & (lag[rows] == 0)]
            p = d - k
            v = t.value[p]
            ok = (t.width[p] == 8) & (v >= 4096) & (v < 1 << 47) & (np.abs(t.va[d] - v) <= 63)
            d, p = d[ok], p[ok]
            kind[d] = 1 + (t.pc[d] != t.pc[p])
            lag[d], base[d] = k, t.va[d] - t.value[p]

        # Require two changing source addresses and values, and two target addresses.
        old = prev[rows]
        rows = rows[
            (lag[rows] == 0)
            & (rows - old <= PREVIOUS_LIMIT)
            & (t.width[rows] == t.width[old])
            & (t.va[rows] != t.va[old])
        ]
        for k in range(1, HISTORY + 1):
            d = rows[(lag[rows] == 0) & (prev[rows] >= k)]
            p, q = d - k, prev[d] - k
            ok = (
                (t.pc[p] == t.pc[q])
                & (t.width[p] > 0)
                & (t.width[p] == t.width[q])
                & (t.va[p] != t.va[q])
                & (t.value[p] >= 0)
                & (t.value[q] >= 0)
                & (t.value[p] != t.value[q])
            )
            d = d[ok]
            for form in FORMS:
                if not len(d):
                    break
                old = prev[d]
                b = t.va[d] - offset(t.value[d - k], form)
                prior = t.va[old] - offset(t.value[old - k], form)
                ok = (b >= 0) & (b < 1 << 47) & (b == prior)
                targets = d[ok]
                lag[targets], shift[targets], base[targets] = k, form, b[ok]
                kind[targets] = 3 if form > 0 else 4 if form == 0 else 5
                d = d[~ok]

    # Same dynamic source AND target line, including pairs with different PCs.
    line = t.va >> 6
    repeat, shared, sibling_miss = np.zeros((3, n), bool)
    for gap in range(1, HISTORY):
        left = np.flatnonzero(
            (lag[:-gap] > 0) & (lag[gap:] == lag[:-gap] + gap) & (line[gap:] == line[:-gap])
        )
        right = left + gap
        repeat[right] = True
        shared[left] = shared[right] = True
        sibling_miss[left] |= t.miss[right]
        sibling_miss[right] |= t.miss[left]
    return SimpleNamespace(
        lag=lag,
        kind=kind,
        shift=shift,
        base=base,
        regular=regular,
        repeat=repeat,
        shared=shared,
        sibling_miss=sibling_miss,
    )


def timing(t, d, p, prefix):
    good = (t.ready[d] > 0) & (t.ready[p] > 0)
    d, p = d[good], p[good]
    lead, service = t.issue[d] - t.ready[p], t.ready[d] - t.issue[d]
    med = lambda x: round(float(np.median(x)) / t.period, 3) if len(x) else ""
    stats = {
        "timed": len(d),
        "value_late": int((lead <= 0).sum()),
        "short": int(((lead > 0) & (lead <= service)).sum()),
        "fits": int((lead > service).sum()),
        "lead_p50": med(lead),
        "service_p50": med(service),
        "slack_p50": med(lead - service),
    }
    return {prefix + k: v for k, v in stats.items()}


def report(window):
    t = load(window)
    m = match(t)
    total = int(t.miss.sum())

    def summary(rows):
        misses = int(t.miss[rows].sum())
        d = rows[m.lag[rows] > 0]
        p = d - m.lag[d]
        own, reg, same = t.miss[d], m.regular[p], t.pc[p] == t.pc[d]
        recent = t.commit[d] - t.commit[p] <= HORIZON * t.period
        return dict(
            window=window,
            loads=len(rows),
            misses=misses,
            miss_pct=round(100 * misses / total, 5) if total else "",
            matched_loads=len(d),
            same_pc=int(same.sum()),
            same_pc_misses=int((same & own).sum()),
            regular=int(reg.sum()),
            regular_misses=int((reg & own).sum()),
            cross_regular_misses=int((reg & own & ~same & recent).sum()),
            source_no_miss_target_misses=int((~t.miss[p] & own).sum()),
            shared=int(m.shared[d].sum()),
            repeat=int(m.repeat[d].sum()),
            sibling_owns_miss=int((m.sibling_miss[d] & ~own).sum()),
            **timing(t, d, p, ""),
            **timing(t, d[own], p[own], "miss_"),
        )

    rows = np.arange(len(t.pc), dtype="i4")
    matched = rows[m.lag > 0]
    totals = [dict(kind="all", **summary(rows)), dict(kind="matched", **summary(matched))]
    for i, name in enumerate(KINDS):
        totals.append(dict(kind=name, **summary(rows[m.kind == i])))
    pairs = []
    if len(matched):
        p = matched - m.lag[matched]
        keys = (m.kind[matched], t.pc[p], t.pc[matched], t.width[p], t.width[matched])
        order = np.lexsort(keys)
        change = np.zeros(len(order) - 1, bool)
        for key in keys:
            change |= key[order[1:]] != key[order[:-1]]
        for d in np.split(matched[order], np.flatnonzero(change) + 1):
            i = d[0]
            j = i - int(m.lag[i])
            code = m.base[d] * 16 + m.shift[d] + 6
            forms, counts = np.unique(code, return_counts=True)
            base, shift = divmod(int(forms[counts.argmax()]), 16)
            pairs.append(
                dict(
                    producer=hex(t.pc[j]),
                    consumer=hex(t.pc[i]),
                    kind=KINDS[m.kind[i]],
                    producer_bytes=t.width[j],
                    consumer_bytes=t.width[i],
                    dominant_base=base,
                    dominant_shift=shift - 6,
                    dominant_count=counts.max(),
                    lag_mode=np.bincount(m.lag[d]).argmax(),
                    **summary(d),
                )
            )
    for key in ("loads", "misses"):
        assert sum(row[key] for row in totals[2:]) == totals[0][key]
        assert sum(row[key] for row in pairs) == totals[1][key]
    pairs.sort(key=lambda r: (-r["misses"], -r["loads"]))
    return totals, pairs


def main():
    totals, pairs = [], []
    for name in [*(f"micro_{k}" for k in MICRO), *ADDED]:
        window = f"{name}__o0"
        rows, detail = report(window)
        totals.extend(rows)
        pairs.extend(detail)
        print(window, rows[1]["misses"], "matched of", rows[0]["misses"], flush=True)
    online.write(OUT / "links.csv", totals)
    online.write(OUT / "link_pairs.csv", pairs)


if __name__ == "__main__":
    main()
