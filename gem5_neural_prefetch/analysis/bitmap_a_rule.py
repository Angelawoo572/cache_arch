"""Fit a pure multi-line count control to the CNN's early proposal volume."""

from bitmap_a_data import WORK, read, save
from bitmap_a_fit import export
from bitmap_a_select import replay, summary


def run(reuse_dev=False):
    model = read("selected")[0]
    (target,) = [
        float(r["proposals"])
        for r in read("calibration")
        if r["tag"] == model["tag"] and r["scope"] == "all"
    ]
    tasks = []
    # Eight evenly spaced intervals over the positive Q7 range. A count-only
    # rule keeps both the same maximum degree and the exact same legal lines.
    for name in ("rule", "matched"):
        same = name == "matched"
        for cut in [1, *range(16, 127, 16), 127]:
            tag = f"{name}_{cut}"
            path = WORK / f"{tag}.txt"
            r = {
                **model,
                "tag": tag,
                "model": path.name,
                "kernel": 1,
                "cutoff": cut,
                "taps": "1",
                "context": "0 0 0",
                "macs": 0,
                "seed": "0",
                "ii": model["ii"] if same else 0,
                "latency": model["latency"] if same else 2 + int(model["degree"]) - 1,
            }
            export(r, path)
            tasks.append(r)
    if reuse_dev:
        dev = [
            {k: v if k in ("tag", "omitted", "window", "seed") else int(v) for k, v in r.items()}
            for r in read("rule_dev")
        ]
    else:
        dev = replay(tasks, True, 2)
        save("rule_dev", dev)
    by = {r["tag"]: r for r in tasks}
    calibration = []
    locked = []
    for name in ("rule", "matched"):
        options = [
            r for r in summary(dev) if r["scope"] == "all" and r["tag"].startswith(name + "_")
        ]
        winner = min(
            (r for r in options if r["feasible"]),
            key=lambda r: (abs(r["proposals"] - target), -r["net"]),
        )
        best = max((r for r in options if r["feasible"]), key=lambda r: (r["net"], -r["proposals"]))
        for r in options:
            calibration.append(
                {**r, "target": target, "selected": int(r is winner), "best_net": int(r is best)}
            )
        if name == "rule":
            chosen = by[best["tag"]]
            locked.append({**chosen, "model": WORK / chosen["model"], "tag": "counts4_best"})
        row = by[winner["tag"]]
        locked.append(
            {
                **row,
                "model": WORK / row["model"],
                "tag": "counts4" if name == "rule" else "counts4_paced",
            }
        )
    save("rule_calibration", calibration)
    later = replay(locked, False, 2)
    save("rule_windows", later)
    save("rule_summary", list(summary(later)))


if __name__ == "__main__":
    run()
