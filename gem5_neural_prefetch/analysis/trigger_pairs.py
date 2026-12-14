"""Compare complete dynamic demands across independent schedules."""

import numpy as np
from warning_extract import write_rows
from trigger_replay import RAW, REPORT, read


def compare(old, new, ticks):
    def count(mask):
        return int(np.count_nonzero(mask))

    gained, lost = new & ~old, old & ~new
    net = count(gained) - count(lost)
    assert net == count(new) - count(old)
    return {
        "prior": count(old),
        "current": count(new),
        "both": count(new & old),
        "gained": count(gained),
        "lost": count(lost),
        "net": net,
        "gained_ticks": int(ticks[gained].sum()),
        "lost_ticks": int(ticks[lost].sum()),
    }


def main():
    pairs = []
    for t in ("C", "P", "F", "all"):
        a, b, ab = [f"cap_{t}_{h}" for h in ("A", "B", "AB")]
        pairs.extend([(a, b), (a, ab), (b, ab)])
    pairs.extend(
        [
            ("cap_all_AB", r)
            for r in (
                "compact_4",
                "compact_8",
                "cap_routed",
                "cap_outputs_8",
                "cap_without_fast",
                "cap_periodic",
            )
        ]
    )
    pairs.append(("compact_4", "compact_8"))
    valid = {
        (r["window"], r["profile"]): int(r["hit_count"])
        for r in read("windows")
        if r["tap"] == "all"
    }
    rows = []
    for r in read("extraction"):
        win = r["window"]
        d = RAW / win
        loads = np.memmap(d / "load.bin", mode="r", dtype="<u8").reshape(-1, 10)
        ticks = loads[(loads[:, 9] & 3) != 0, 8]
        selected = {}
        for name in sorted({name for pair in pairs for name in pair}):
            mask = np.fromfile(d / (name + ".selected"), dtype=np.uint8)
            assert (
                len(mask) == len(ticks) and mask.max() <= 1 and int(mask.sum()) == valid[win, name]
            )
            selected[name] = mask.astype(bool)
        for u, v in pairs:
            rows.append(
                dict(
                    window=win, source=u, destination=v, **compare(selected[u], selected[v], ticks)
                )
            )
    pooled = []
    for u, v in pairs:
        group = [r for r in rows if (r["source"], r["destination"]) == (u, v)]
        pooled.append(
            dict(
                window="all",
                source=u,
                destination=v,
                **{k: sum(r[k] for r in group) for k in list(rows[0])[3:]},
            )
        )
    write_rows(REPORT / "paired.csv", pooled + rows)


if __name__ == "__main__":
    main()
