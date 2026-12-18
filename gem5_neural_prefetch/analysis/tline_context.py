"""Diagnose historical path reuse independently of fitting and hardware replay.

Every eligibility decision reads only the miss key and older committed visits.
Score exact-slot matches and unique timing-feasible loads separately.
"""
import csv

import numpy as np

from tline_data import HORIZON, OUT, SHAPES, TRACE, TRAIN, chosen


def pc_words(tags, ordered):
    """Pack four PC tags for collision-free equality and a bag-of-tags control."""
    tags = np.lib.stride_tricks.sliding_window_view(tags, 4)
    if not ordered:
        tags = np.sort(tags, axis=1)
    code = np.zeros(len(tags), np.uint64)
    for col in tags.T:
        code = (code << 16) | col
    return np.r_[np.zeros(4, np.uint64), code]


def key_windows(keys):
    """Full PC tag plus line, preserving multiplicity in the bag control."""
    paths = np.lib.stride_tricks.sliding_window_view(np.pad(keys, (4, 0)), 4)
    return {"path": (4, paths), "set": (4, np.sort(paths, axis=1))}


def predecessor_issue(line, issue):
    """Exclude targets already preceded by a demand after our trigger."""
    order = np.lexsort((issue, line))
    prev = np.zeros(len(line), np.int64)
    a, b = order[:-1], order[1:]
    prev[b] = np.where(line[a] == line[b], issue[a], 0)
    return prev


def inspect(name, delays):
    trace = np.memmap(TRACE / name / "trace.bin", mode="r", dtype="<u8").reshape(-1, 10)
    lines = trace[:, 1] >> 6
    visit = np.flatnonzero(np.r_[True, lines[1:] != lines[:-1]])
    n = len(visit)
    pc = trace[visit, 0] & 65535
    line = lines[visit]
    assert line.max() < 2**48
    key = (pc << 48) | line
    _, inverse = np.unique(key, return_inverse=True)
    lookup = inverse.reshape(-1) * (n + 1) + np.arange(n)
    order = lookup.argsort()
    index = lookup[order]
    commit = trace[visit, 4].astype(np.int64)
    callback = trace[visit, 2].astype(np.int64)
    miss = (trace[visit, 3] == 1) & (callback > 0)
    prev = predecessor_issue(lines, trace[:, 5])[visit]
    issue = trace[visit, 5].astype(np.int64)
    service = trace[visit, 6].astype(np.int64)
    residual = trace[visit, 7] == 1
    assert residual.sum() == trace[:, 7].sum()
    assert np.all(commit[1:] >= commit[:-1]) and np.all(callback <= commit)
    # Key contexts on write are the immediately preceding retired visits.
    # On read, use the visits already retired strictly before the callback.
    contexts = {
        "pc": (1, np.pad(pc, (1, 0))),
        "line": (1, np.pad(line, (1, 0))),
        "bag": (4, pc_words(pc, False)),
        "order": (4, pc_words(pc, True)),
        **key_windows(key),
    }
    # Also sample a saved context at the *historical* callback. This equalizes
    # the observation point for both visits wherever the old callback exists.
    at_miss = np.where(miss, np.searchsorted(commit, callback), 0)
    for k in ("order", "bag"):
        contexts["callback_" + k] = contexts[k]
    retired_loads = np.searchsorted(trace[:, 4], callback.astype(np.uint64))
    for first, spacing in SHAPES:
        steps = [first + i * spacing for i in range(4)]
        last = steps[-1]
        queries = np.flatnonzero(miss[:-last])
        lo = np.searchsorted(commit + 3, callback[queries]) - last
        pos = np.searchsorted(index, lookup[queries] - queries + np.maximum(lo, 0)) - 1
        # Skip visit zero as the hardware write path needs a predecessor.
        prefix = order[pos]
        seen = (pos >= 0) & (prefix > 0) & (key[prefix] == key[queries])
        q = queries[seen]
        pos = pos[seen]
        newest = prefix[seen]
        retired = at_miss[q]
        age = retired_loads[q] - (visit[newest + last] + 1)
        assert np.all(commit[newest + last] + 3 < callback[q])
        assert np.all(age >= 0)
        split = "development" if name in TRAIN else ("original tree" if name == "tree" else "evaluation")
        row = dict(name=name, split=split,
                   first=first, spacing=spacing, loads=len(trace), visits=n, triggers=len(queries),
                   residual=residual.sum(), published=len(q), old=(age > 65536).sum(),
                   multiple=0, different=0, exact_latest=0, exact_any8=0)
        methods = ("latest", *contexts, "any2", "any4", "any8")
        bounds = ("residual_exact", "any8_free", "any8_short", "any8_medium", "any8_long",
                  *(f"any8_delay_{d}" for d in delays))
        hits = {k: np.zeros(n, bool) for k in (*methods, *bounds)}
        for k in contexts:
            row[k + "_switch"] = 0
        # Bound temporary storage on longer inputs. No history resets at batch boundaries.
        for start in range(0, len(q), 65536):
            segment = slice(start, start + 65536)
            src = q[segment]
            time = callback[src]
            since = retired[segment]
            slots = pos[segment, None] - np.arange(8)
            prior = order[slots.clip(min=0)]
            valid = (slots >= 0) & (prior > 0) & (key[prior] == key[src, None])
            prior[~valid] = 0
            assert valid[:, 0].all()
            row["multiple"] += valid[:, 1].sum()
            offsets = np.arange(len(src))
            select = {}
            for k, (size, state) in contexts.items():
                context_index = at_miss[prior] if k.startswith("callback_") else prior
                same = state[context_index] == state[since, None]
                if state.ndim == 2:
                    same = same.all(axis=-1)
                same &= valid & (context_index >= size) & (since[:, None] >= size)
                select[k] = same.argmax(axis=1)  # fallback to latest if no context matches
                row[k + "_switch"] += np.count_nonzero(select[k])
            ambiguous = np.zeros(len(src), bool)
            ages = retired_loads[src, None] - (visit[prior + last] + 1)
            for d in steps:
                target = src + d
                destinations = line[prior + d]
                ambiguous |= (valid & (destinations != destinations[:, :1])).any(axis=1)
                match = valid & (destinations == line[target, None])
                newest_match = match[:, 0]
                any_match = match.any(axis=1)
                row["exact_latest"] += newest_match.sum()
                row["exact_any8"] += any_match.sum()
                # Compare the target visit against the first issue to that line after
                # the callback. Grant at most one credit per retired load.
                slack = issue[target] - time - service[target]
                allowed = (residual[target] & (service[target] > 0) & (prev[target] <= time)
                           & (line[target] != line[src]) & (issue[target] <= time + HORIZON))
                timely = allowed & (slack >= 21)
                hits["latest"][target] |= timely & newest_match
                for k, col in select.items():
                    hits[k][target] |= timely & match[offsets, col]
                for k in (2, 4, 8):
                    hits[f"any{k}"][target] |= timely & match[:, :k].any(axis=1)
                hits["residual_exact"][target] |= residual[target] & any_match
                hits["any8_free"][target] |= allowed & (slack >= 0) & any_match
                for delay in delays:
                    hits[f"any8_delay_{delay}"][target] |= allowed & (slack >= delay) & any_match
                hits["any8_short"][target] |= timely & (match & (ages <= 4096)).any(axis=1)
                hits["any8_medium"][target] |= timely & (match & (ages <= 65536)).any(axis=1)
                hits["any8_long"][target] |= timely & (match & (ages <= 262144)).any(axis=1)
            row["different"] += ambiguous.sum()
        row.update({k: int(v.sum()) for k, v in hits.items()})
        for k in contexts:
            row[k + "_gain"] = (hits[k] & ~hits["latest"]).sum()
            row[k + "_loss"] = (hits["latest"] & ~hits[k]).sum()
        assert row["latest"] <= row["any2"] <= row["any4"] <= row["any8"] <= row["residual"]
        assert row["any8_short"] <= row["any8_medium"] <= row["any8_long"] <= row["any8"]
        assert row["any8"] <= row["any8_free"] <= row["residual_exact"]
        assert all(row[f"any8_delay_{a}"] >= row[f"any8_delay_{b}"] for a, b in zip(delays, delays[1:]))
        assert all(np.all(~hits[k] | hits["any8"]) for k in methods)
        yield row


def measure():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with (OUT / "selected.csv").open() as f:
        delays = sorted({int(r["cycles"]) + 4 for r in csv.DictReader(f)})
    for path in sorted(TRACE.glob("*/trace.bin")):
        result = list(inspect(path.parent.name, delays))
        print(path.parent.name, [(r["published"], r["latest"], r["any8"]) for r in result], flush=True)
        rows.extend(result)
    with (OUT / "context.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def chart(rows):
    """Plot the shape selected separately by the hardware sweep on development data."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    shape = chosen()
    first, spacing = int(shape["first"]), int(shape["spacing"])
    by_name = {r["name"]: r for r in rows if (r["first"], r["spacing"]) == (first, spacing)}
    labels = {
        "unseen_walk": "Repeated list",
        "cold_test": "First traversal",
        "bucket_test": "Deeper hash",
        "hash": "Hash",
        "unseen_tree": "Search tree",
        "key_new2": "2-way trie",
        "radix4": "4-way trie",
        "index2": "Double index",
    }
    items = [by_name[k] for k in labels]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.7), sharey=True)
    fig.subplots_adjust(left=.123, bottom=.21, top=.73, right=.974, wspace=.11)
    ink, muted = "#18334B", "#4B6578"
    blue, pale, gold, teal = "#2956A2", "#b6cce4", "#dc8d38", "#067D73"
    y = np.arange(len(items))
    for ax, title, detail in zip(axes,
            ("A   Prior paths", "B   Feasible matches", "C   Retention cost"),
            ("Share of L1 miss triggers", "Share of residual loads", "Share of oracle reach lost at 65,536 loads")):
        ax.set_xlim(0, 121)
        ax.set_ylim(len(y) - .5, -.5)
        ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
        ax.tick_params(length=0, labelcolor=muted, labelsize=10, pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e4ebf0")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.text(0, 1.115, title, transform=ax.transAxes, fontsize=13, color=ink, weight="bold")
        ax.text(0, 1.032, detail, transform=ax.transAxes, fontsize=10, color=muted)
    axes[0].set_yticks(y, labels.values(), color=ink)
    for i, r in enumerate(items):
        seen = 100 * r["published"] / r["triggers"]
        varied = 100 * r["different"] / r["triggers"]
        latest = 100 * r["latest"] / r["residual"]
        ceiling = 100 * r["any8"] / r["residual"]
        loss = 100 * (1 - r["any8_medium"] / r["any8"]) if r["any8"] else 0
        axes[0].barh(i, seen, height=.56, color=gold)
        axes[0].barh(i, seen - varied, height=.56, color=pale)
        axes[1].barh(i, ceiling, height=.56, color=pale)
        axes[1].barh(i, latest, height=.56, color=blue)
        axes[2].barh(i, loss, height=.56, color=teal)
        for col, (ax, x) in enumerate(zip(axes, (seen, ceiling, loss))):
            fmt = "—" if col == 2 and not r["any8"] else ("<0.1" if 0 < x < .1 else f"{x:.1f}")
            ax.text(x + 2, i, fmt, ha="left", va="center", color=ink, fontsize=9)
    fig.text(.022, .93, "Repeated lists need long retention. Branches need a way to choose.",
             fontsize=17, weight="bold", color=ink)
    distances = ", ".join(str(first + i * spacing) for i in range(4))
    fig.text(.022, .874, f"Retired line visits +{distances}   •   Up to eight histories per PC and line"
             "   •   No capacity or queue conflicts", fontsize=11, color=muted)
    for ax, colors, keys in zip(axes, [(pale, gold), (blue, pale)],
                                [("One route", "Diverging routes"), ("Latest", "Extra with oracle")]):
        ax.legend(handles=[Patch(color=c, label=k) for c, k in zip(colors, keys)],
                  loc="upper left", bbox_to_anchor=(-.028, -.13), frameon=False,
                  fontsize=9, labelcolor=ink, ncol=2, handlelength=1.2)
    fig.text(.022, .031, "The oracle chooses an exact target for each slot with hindsight."
             " Timing uses measured service plus 21 cycles. A dash means no feasible targets.",
             fontsize=10, color=muted)
    fig.savefig(OUT / "context.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    chart(measure())
