"""Report the frozen lead experiment from published tables. No fitting or selection."""

import argparse
from math import isclose
from statistics import geometric_mean

from address_charts import AMBER, COBALT, DIM, GRID, INK, TEAL, plt, sheet
from brain_results import change, group, means, number
from list_charts import label
from list_results import exact, key
from matplotlib.ticker import PercentFormatter
from route_lead import baseline, choices, name
from route_results import scopes, summarize
from route_trials import BASE, CONTROLS, OUT, SEEDS, load, read, windows, write

REFERENCES = ("fast", "conventional", "original", "pooled_root")


def table(stem):
    return read(OUT / (stem + ".csv"))


def checked(phase, arms=None, early=False):
    """Bind every result to its raw-file audit and check the complete Cartesian product."""
    runs = exact(table(phase))
    audit = exact(table(phase + "_audit"))
    assert runs.keys() == audit.keys()
    assert len({r["executable"] for r in audit.values()}) == 1
    coverage = {} if early else exact(table(phase + "_coverage"))
    if not early:
        assert runs.keys() == coverage.keys()
    if arms is None:
        arms = {a for a, _, _ in runs}
    expected = {
        (arm, str(seed), w.split("__")[0] + "__o0" if early else w)
        for arm in arms
        for seed in ([0] if arm in CONTROLS else SEEDS[:1] if early else SEEDS)
        for w in windows()
    }
    assert runs.keys() == expected, (phase, runs.keys() ^ expected)
    for k, r in runs.items():
        a = audit[k]
        assert r["run"].split("/")[-1] == a["manifest"][:16]
        assert int(r["roi_insts"]) == BASE["measure"] and int(r["warmup"]) == BASE["warmup"]
        assert r["placement"] == "L2" and len(a["wait_sha256"]) == 64
        if not early:
            c = coverage[k]
            assert int(r["load_commits"]) == int(c["loads"])
            assert int(c["gained"]) - int(c["lost"]) == int(c["net"])
        r.update(a)
    return runs, coverage


def check_screen(phase):
    """The original lead and launch spacing must replay the selected observation arm."""
    lock = load(phase + ".json")
    reference = name(*baseline()) if phase == "lead" else "repeat_root"
    assert reference == lock["reference"]
    watch = load("observation.json")
    assert watch["settings"] == load("policy.json")["arms"]["pooled_root"]
    prior, _ = checked("watch", early=True)
    design = choices(phase + "_early")
    runs, _ = checked(phase + "_early", design, early=True)
    ranking = {r["arm"]: r for r in table(phase + "_early_ranking")}
    assert ranking.keys() == design.keys()
    fields = (
        "online_ticks",
        "dram_bytes",
        "issued_btu",
        "used_btu",
        "late_btu",
        "issued_stride",
        "issued_spp",
        "load_wait_roi_ticks",
        "l2_miss_service_ticks",
        "l2_miss_busy_ticks",
        "l2_miss_parallel_ticks",
        "xlat_hits",
        "xlat_misses",
        "xlat_rejected",
    )
    for (arm, seed, w), r in runs.items():
        assert all(int(r[k]) == v for k, v in design[arm].items())
        if arm == reference:
            old = prior[watch["arm"], seed, w]
            for k in (*fields, *(k for k in old if k.startswith("learned_"))):
                assert number(r, k) == number(old, k), (w, k)
            assert old["wait_sha256"] == r["wait_sha256"]
            if old["executable"] == r["executable"]:
                assert old["counters"] == r["counters"]
    for (arm,), rows in group(runs.values(), "arm").items():
        ratios = [float(r["ipc"]) / float(r["d32_ipc"]) for r in rows]
        assert isclose(geometric_mean(ratios), float(ranking[arm]["ipc_ratio"]))
        assert sum(x > 1 for x in ratios) == int(ranking[arm]["wins"])
    assert all(design[a] == p for a, p in lock["arms"].items())
    return next(iter(runs.values()))["executable"]


def paired(items, runs, coverage):
    """Count paired wins before averaging. A deterministic baseline has one seed."""
    result = summarize(items, coverage)
    seed = items[0]["seed"]
    bases = {a: a for a in REFERENCES}
    if items[0].get("advance") == "1":
        # Keep the same scaled lead and launch interval. Only the opportunity
        # to reuse a cached permission at producer completion has changed.
        commit = name(int(items[0]["scaled"]), int(items[0]["spacing"]))
        bases["commit"] = "pooled_root" if commit == name(*baseline()) else commit
        for k in ("events", "busy", "lookup", "plans", "skip", "disagree"):
            result["return_" + k] = sum(number(r, "learned_return_" + k) for r in items)
    for base, comparator in bases.items():
        if seed == "0" and comparator not in CONTROLS:
            continue
        refs = [
            runs[comparator, "0" if comparator in CONTROLS else seed, r["window"]] for r in items
        ]
        assert all(a["period"] == b["period"] for a, b in zip(items, refs, strict=True))
        result["ipc_vs_" + base] = change(items, refs, "ipc")
        result["dram_vs_" + base] = change(items, refs, "dram_bytes_per_ki")
        result["cycles_vs_" + base] = result["cycles"] - sum(float(r["cycles"]) for r in refs)
        result["wait_vs_" + base] = result["load_wait_roi_cycles"] - sum(
            int(r["load_wait_roi_ticks"]) / int(r["period"]) for r in refs
        )
        differences = [
            int(b["online_ticks"]) - int(a["online_ticks"])
            for a, b in zip(items, refs, strict=True)
        ]
        result["wins_vs_" + base] = sum(d > 0 for d in differences)
        result["ties_vs_" + base] = differences.count(0)
        result["win_pct_vs_" + base] = 100 * result["wins_vs_" + base] / len(items)
    return result


def report(advance):
    phases = ["control", "held", "lead"] + (["advance"] if advance else [])
    runs, coverage, settings = {}, {}, {}
    for phase in phases:
        arms = choices(phase) if phase in ("lead", "advance") else None
        data, cov = checked(phase, arms)
        if arms:
            build = check_screen(phase)
            assert all(r["executable"] == build for r in data.values())
        for k, row in data.items():
            arm = row["arm"]
            if phase in ("control", "held") and arm not in REFERENCES:
                continue
            if arm in ("pooled_root", "original"):
                scaled, spacing = baseline()
                params = {"scaled": scaled, "spacing": spacing}
            elif arms:
                params = arms[arm]
                assert all(int(row[tag]) == v for tag, v in params.items())
            else:
                params = {}
            assert k not in runs
            runs[k], coverage[k] = row, cov[k]
            settings[arm] = {"phase": phase, **params}
    records = []
    for (arm, seed), items in group(runs.values(), "arm", "seed").items():
        for r in items:
            fast = coverage["fast", "0", r["window"]]
            c = coverage[key(r)]
            for col in ("loads", "original_misses", "reference_residual", "reference_timely"):
                assert c[col] == fast[col]
        for scope, subset in scopes(items):
            records.append(
                {
                    "arm": arm,
                    "scope": scope,
                    "seed": seed,
                    "windows": len(subset),
                    **paired(subset, runs, coverage),
                }
            )

    measures = list(
        dict.fromkeys(k for r in records for k in r if k not in ("arm", "scope", "seed"))
    )
    groups = group(records, "arm", "scope")
    totals, by_window = [], []
    for r in means(records, ["arm", "scope"], measures):
        rows = groups[r["arm"], r["scope"]]
        r.update(settings[r["arm"]])
        r["pairs"] = sum(x["windows"] for x in rows)
        for base in (*REFERENCES, "commit"):
            if "ipc_vs_" + base in r:
                r["paired_wins_vs_" + base] = sum(x["wins_vs_" + base] for x in rows)
                r["positive_seeds_vs_" + base] = sum(x["ipc_vs_" + base] > 0 for x in rows)
        (by_window if r["scope"].startswith("gap_") else totals).append(r)
    write(OUT / "lead_seeds.csv", [{**r, **settings[r["arm"]]} for r in records])
    write(OUT / "lead_summary.csv", totals)
    write(OUT / "lead_windows.csv", by_window)


def lead(book=None):
    rank = table("lead_early_ranking")
    summary = {r["arm"]: r for r in table("lead_summary") if r["scope"] == "all"}
    data = {(r["arm"], r["scope"]): r for r in table("lead_windows")}
    arms = ["pooled_root", *load("lead.json")["arms"]]
    returns = [
        a for a, row in summary.items() if row["phase"] == "advance" and a.startswith("return_")
    ]
    arms += returns
    caption = "Columns show lead / spacing. The reference comes first."
    if returns:
        caption = "Lead / spacing. An R marks early reuse at producer return."
    f = sheet(
        "13   /   PRODUCER LEAD",
        "How far ahead should B read a scaled producer?",
        "Lead counts producer occurrences. Spacing sets the minimum cycles between learned launches before translation.",
        "IPC changes are relative to D32. The mean combines windows geometrically within each seed. Wins count faster runs across matched windows and seeds.",
    )
    f.texts[0].set_text("GEM5    /    NEURAL PREFETCHING")
    f.text(0.055, 0.708, "Early sweep", size=15, weight="bold")
    f.text(0.055, 0.664, f"Geometric mean IPC change, seed {SEEDS[0]}", size=11.5, color=DIM)
    ax = f.add_axes([0.09, 0.235, 0.315, 0.37])
    ax.axhline(0, color=DIM, linewidth=1)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.tick_params(length=0, pad=8, labelsize=11)
    for spacing, color, marker in zip(
        sorted({int(r["spacing"]) for r in rank}, reverse=True),
        (TEAL, COBALT),
        ("o", "s"),
        strict=True,
    ):
        points = sorted(
            (int(r["scaled"]), float(r["ipc_ratio"])) for r in rank if int(r["spacing"]) == spacing
        )
        x = [d for d, _ in points]
        y = [100 * (ratio - 1) for _, ratio in points]
        ax.plot(
            range(len(x)), y, marker=marker, color=color, lw=2.3, ms=7, label=f"Spacing {spacing}"
        )
    ax.set_xticks(range(len(x)), x)
    ax.set_xlabel("Scaled lead", labelpad=10)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.16), fontsize=11)

    f.text(0.48, 0.708, "Later IPC change by window", size=15, weight="bold")
    f.text(0.48, 0.664, caption, size=11.5, color=DIM)
    wl = windows()
    panel = f.add_axes([0.597, 0.157, 0.358, 0.488])
    panel.set(xlim=(0, len(arms)), ylim=(len(wl) + 2, -1))
    panel.axis("off")
    for j, a in enumerate(arms):
        row = summary[a]
        header = f"{row['scaled']} / {row['spacing']}" + (" R" if a in returns else "")
        panel.text(
            j + 0.5,
            -0.5,
            header,
            size=min(11.5, 64 / len(arms)),
            color=COBALT if not j else INK,
            ha="center",
            va="center",
            weight="bold",
        )
    for i, w in enumerate([*wl, "all", "wins"]):
        tag = {"all": "Mean", "wins": "Wins"}.get(w)
        panel.text(
            -0.1,
            i + 0.5,
            tag or label(w),
            ha="right",
            va="center",
            size=11.3,
            weight="bold" if tag else "normal",
        )
        if i == len(wl):
            panel.axhline(i, color=INK, lw=1)
        for j, a in enumerate(arms):
            row = summary[a] if tag else data[a, w]
            value = float(row["ipc_vs_conventional"])
            if w == "wins":
                text = f"{row['paired_wins_vs_conventional']} / {row['pairs']}"
                color = INK
            else:
                text = f"{value:+.2f}%"
                color = TEAL if value >= 0 else AMBER
                panel.add_patch(
                    plt.Rectangle(
                        (j, i), 1, 1, fc=color, ec="white", alpha=0.07 + min(abs(value) / 100, 0.18)
                    )
                )
            panel.text(
                j + 0.5,
                i + 0.5,
                text,
                ha="center",
                va="center",
                color=color,
                size=min(11.2, 65 / len(arms)),
                weight="bold" if tag else "normal",
            )
    f.savefig(OUT / "lead.png", dpi=144)
    if book:
        book.savefig(f)
    plt.close(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--advance",
        action="store_true",
        help="also include audited advance runs in the three tables",
    )
    report(parser.parse_args().advance)
    lead()
