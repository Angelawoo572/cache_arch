"""Account for elapsed cycles before intervening on individual loads."""

from statistics import geometric_mean, mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from admission_report import ARM, label
from group_trials import OUT as GROUPS
from group_trials import SEEDS, read, windows, write
from hold_trials import OUT, REPLICA
from list_results import exact

STALL = ("pending", "preissue", "returned", "nonload", "orphan")
CATEGORIES = ("cycles", *STALL, "retiring", "other")


def checked(folder, stem, arm):
    stamps = exact(read(folder / (stem + "_audit.csv")))
    selected = {}
    for r in read(folder / (stem + ".csv")):
        if r["arm"] != arm:
            continue
        s, w = r["seed"], r["window"]
        sig = stamps[arm, s, w]["manifest"]
        assert r["run"].endswith(sig[:16]) and (int(s), w) not in selected
        counts = {k: int(r["rob_" + k]) for k in STALL}
        zero = sum(counts.values())
        assert zero == int(r["rob_zero"])
        counts["retiring"] = int(r["rob_commit_cycles"])
        counts["cycles"] = int(float(r["cycles"]))
        counts["other"] = counts["cycles"] - zero - counts["retiring"]
        assert counts["other"] >= 0
        selected[int(s), w] = (r["roi_insts"], r["load_commits"], counts)
    return selected


def compare_hosts():
    """Compare IPC ratios within a host. Only the retired work crosses hosts."""
    rows = []
    for name, folder in (("Sacramento", OUT.parent), ("Tacoma", OUT)):
        fast = checked(folder, "observe", "fast")
        ml = checked(folder, "observe", ARM) | checked(folder, "repeat", ARM)
        for window in [*windows(), "all"]:
            ws = windows() if window == "all" else [window]
            ratios, savings, waits = [], [], []
            wins = 0
            for seed in SEEDS:
                speeds = []
                elapsed = pending = 0
                for w in ws:
                    a, b = fast[0, w], ml[seed, w]
                    assert a[:2] == b[:2]
                    speeds.append(a[2]["cycles"] / b[2]["cycles"])
                    wins += int(speeds[-1] > 1)
                    elapsed += a[2]["cycles"] - b[2]["cycles"]
                    pending += a[2]["pending"] - b[2]["pending"]
                ratios.append(geometric_mean(speeds))
                savings.append(elapsed)
                waits.append(pending)
            rows.append(dict(
                host=name, window=window, pairs=len(ws) * len(SEEDS), wins=wins,
                ipc_gain_pct=100 * (geometric_mean(ratios) - 1),
                ipc_gain_sd_pp=100 * stdev(ratios),
                fewer_cycles=mean(savings), fewer_cycles_sd=stdev(savings),
                fewer_pending=mean(waits), fewer_pending_sd=stdev(waits),
            ))
    write(OUT / "hosts.csv", rows)


def differences():
    if REPLICA:
        fast = checked(OUT, "observe", "fast")
        ml = checked(OUT, "observe", ARM) | checked(OUT, "repeat", ARM)
    else:
        fast = checked(GROUPS, "head", "fast")
        ml = checked(GROUPS.parent / "dual", "later", ARM)
    assert len(fast) == len(windows()) and len(ml) == len(SEEDS) * len(windows())
    detail = []
    for s in SEEDS:
        rows = []
        for w in windows():
            a, b = fast[0, w], ml[s, w]
            assert a[:2] == b[:2]
            diff = {k: a[2][k] - b[2][k] for k in CATEGORIES}
            assert diff["cycles"] == sum(diff[k] for k in CATEGORIES[1:])
            rows.append(dict(seed=s, window=w, **diff))
        detail.extend(rows)
        detail.append(
            dict(seed=s, window="all", **{k: sum(r[k] for r in rows) for k in CATEGORIES})
        )
    write(OUT / "accounting_by_seed.csv", detail)
    data = []
    for w in ["all", *windows()]:
        batch = [r for r in detail if r["window"] == w]
        r = {"window": w}
        for k in CATEGORIES:
            r[k] = mean(b[k] for b in batch)
            r[k + "_sd"] = stdev(b[k] for b in batch)
        r["other_than_pending"] = r["cycles"] - r["pending"]
        data.append(r)
    write(OUT / "accounting.csv", data)
    print(data[0])
    return data


def chart(data):
    ink, blue, orange, muted = "#142f49", "#235cad", "#be551d", "#49657a"
    fig, ax = plt.subplots(figsize=(11, 6.25))
    fig.subplots_adjust(left=0.19, right=0.956, bottom=0.19, top=0.735)
    fig.text(
        0.042,
        0.915,
        "When CPU time changes, ROB stalls usually move with it",
        fontsize=19,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.042,
        0.852,
        "Fast cycles minus neural cycles, in millions    /    Positive values favor the neural design",
        fontsize=12.3,
        color=muted,
    )
    windows = sorted(data[1:], key=lambda x: x["cycles"])
    y = range(len(windows))
    ax.set_axisbelow(True)
    ax.axvline(0, color=muted, lw=1)
    ax.grid(axis="x", lw=0.65, color="#e0e9ef")
    ax.set_yticks(list(y), [label(r["window"]) for r in windows])
    for k, c, offset, name in [
        ("cycles", blue, 0.16, "Total CPU cycles"),
        ("pending", orange, -0.16, "Nothing retired while an issued head load awaited data"),
    ]:
        ax.barh(
            [i + offset for i in y],
            [r[k] / 1e6 for r in windows],
            height=0.27,
            xerr=[r[k + "_sd"] / 1e6 for r in windows],
            error_kw={"ecolor": ink, "lw": 0.85, "capsize": 2},
            color=c,
            label=name,
        )
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(-0.012, 1.01), fontsize=10)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", labelcolor=ink, length=0, pad=7)
    fig.text(
        0.042,
        0.081,
        "Each window measures 20 million retired instructions per system. Error bars show one SD across five fits.",
        size=10.3,
        color=muted,
    )
    fig.text(
        0.042,
        0.04,
        "Each cycle belongs to one retirement category. A change in pending cycles measures one part of the total elapsed change.",
        size=10.3,
        color=muted,
    )
    fig.savefig(OUT / "accounting.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    chart(differences())
    if REPLICA:
        compare_hosts()
