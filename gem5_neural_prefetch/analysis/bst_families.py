"""Pair each complete system with Fast on the same instruction window."""
from statistics import geometric_mean
from bst_plots import plt, header, save, BLUE, JADE, PALE, RED, INK, MUTE, RULE, LIGHT
from bst_live import TREES, OUT, QUERY, SEEDS, read, online
from query_inputs import TEST

GROUPS = {
    "Branching keys": ("key_new4", "key_new2", "radix4", "radix_base"),
    "Binary search trees": TREES,
    "Repeated lists": ("walk_small", "walk64", "walk_test", "walk128", "unseen_walk"),
    "Cold lists": ("list", "cold_test"),
    "Chained hash": ("hash", "bucket_test"),
    "Single index": ("index1",),
    "Double index": ("index2",),
    "CSR gather": ("csr",),
    "Regular stride": ("stride",),
}
ARMS = ["b_only", "old", "q_cross", "q_joint", "cmp_all"]


def table():
    all_names = [n for group in GROUPS.values() for n in group]
    assert len(all_names) == len(set(all_names)) and set(all_names) == set(TEST)
    rows = read(OUT / "transfer_live.csv")
    expected = {(n, s) for n in TEST for s in SEEDS}
    assert len(rows) == len(expected) and {(r["name"], int(r["seed"])) for r in rows} == expected
    inputs = {(r["name"], int(r["seed"]), r["arm"]): r
              for r in read(QUERY / "joint_live.csv")}
    fields = dict(b_only="b_only_cycles", old="old_cycles", q_cross="q_cross_cycles",
                  q_joint="joint_cycles", cmp_all="cycles", fast="fast_cycles")
    for r in rows:
        for arm, key in fields.items():
            if arm == "cmp_all":
                continue
            base = inputs[r["name"], int(r["seed"]) if arm != "fast" else 0, arm]
            assert r["roi_insts"] == base["roi_insts"] and float(r[key]) == float(base["cycles"])
    for label, members in {**GROUPS, "All inputs": all_names}.items():
        batch = [r for r in rows if r["name"] in members]
        result = dict(group=label, inputs=len(members), pairs=len(batch))

        def ratio(a, b):
            return 100 * (geometric_mean(float(r[fields[b]]) / float(r[fields[a]])
                                         for r in batch) - 1)

        for arm in ARMS:
            result[arm + "_vs_fast_pct"] = ratio(arm, "fast")
        for a, b in [("q_joint", "b_only"), ("q_joint", "old"), ("q_joint", "q_cross"),
                     ("cmp_all", "b_only"), ("cmp_all", "q_joint")]:
            result[a + "_vs_" + b + "_pct"] = ratio(a, b)
        yield result


def label(x):
    if abs(x) < 1e-10:
        return "0%"
    return (f"{x:+.2f}%" if abs(x) >= .1 else f"{x:+.3f}%").replace("-", "−")


def figure(rows):
    fig = plt.figure(figsize=(14.9, 8.25))
    header(fig, "Which workloads benefit from A?",
           "Each column is a complete gem5 system. B and the conventional prefetchers stay active across the five designs.")
    ax = fig.add_axes([.042, .231, .917, .51])
    ax.set(xlim=(0, 1), ylim=(-.5, len(rows)-.5))
    ax.invert_yaxis()
    ax.axis("off")
    xs = [.281, .402, .523, .644, .765, .929]
    headers = ["Fast + B", "+ Temporal A", "Original gate\n+ cross-attn.", "Revised gate\n+ MLP", "Revised pair\n+ BST walk", "All of A\nvs Fast + B"]
    for x, h in zip(xs, headers):
        ax.text(x, 1.028, h, transform=ax.transAxes, va="bottom", ha="center", fontsize=10.8,
                color=JADE if x == xs[-1] else INK, weight="bold")
    ax.text(.008, 1.028, "Workload", transform=ax.transAxes, va="bottom", weight="bold")
    ax.text(.196, 1.028, "Inputs", transform=ax.transAxes, va="bottom", weight="bold", ha="center")
    ax.axvspan(.853, 1, fc=LIGHT, zorder=0)
    for j, row in enumerate(rows):
        weight = "bold" if j + 1 == len(rows) else "normal"
        if weight == "bold":
            ax.axhspan(j-.5, j+.5, fc=PALE, zorder=0)
        ax.axhline(j-.5, lw=1, color=RULE)
        ax.text(.008, j, row["group"], weight=weight, va="center", fontsize=11)
        ax.text(.196, j, row["inputs"], ha="center", va="center", weight=weight, color=MUTE)
        keys = [a + "_vs_fast_pct" for a in ARMS] + ["cmp_all_vs_b_only_pct"]
        for i, (k, x) in enumerate(zip(keys, xs)):
            v = row[k]
            color = RED if v < -1e-10 else MUTE if abs(v) < 1e-10 else JADE if i == 5 else INK
            ax.text(x, j, label(v), color=color, ha="center", va="center",
                    fontsize=11, weight="bold" if i >= 4 else weight)
    ax.axhline(len(rows)-.5, color=RULE)
    fig.text(.045, .15, "The first five columns give IPC change relative to Fast (Stride + SPP). The last column compares the full design with Fast + B.", color=INK, weight="bold")
    fig.text(.045, .098, "Each query design retains the temporal path. The last design enables comparison walks on every input. Only the field selector and lead gate differ between columns 3 and 4.", color=MUTE)
    save(fig, "families", "Each row uses a geometric mean over matched windows and five fits. The overall mean gives each of the 21 inputs equal weight. The inputs include variants of the same programs.")


if __name__ == "__main__":
    data = list(table())
    online.write(OUT / "families.csv", data)
    figure(data)
