"""Select support and lead with early replays, then test the frozen integer images."""

import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from address_data import EARLY, LATER, SEEDS, WINDOWS, boundary
from typed_b_data import MODELS, WORK, build, dump

DELAY = 27  # M12/M14 one-hop timing assumption shared with the C labeler
SUPPORT = [2, 4, 8, 16]
LEAD = [2**i for i in range(8)]
FIELDS = [
    "window",
    "image",
    "mode",
    "support",
    "form",
    "lead",
    "loads",
    "mac",
    "queries",
    "dropped",
    "full",
    "rejected",
    "cached",
    "plans",
    "roots",
    "lines",
    "gaps",
    "timely",
    "exact",
]


def run(w, shared=False):
    dev = w in EARLY
    cut = boundary(w) if dev else int(WINDOWS[w]["enable_tick"])
    jobs = []
    if shared:
        jobs.extend((WORK / f"shared_{s}.txt", 0, 0) for s in SEEDS)
    elif dev:
        jobs.extend((WORK / f"full_{SEEDS[0]}.txt", s, 0) for s in SUPPORT)
    else:
        for s in SEEDS:
            jobs.extend((MODELS / f"full_{s}.txt", 0, m) for m in [0, 2])
            jobs.append((MODELS / f"{w.split('_')[1]}_{s}.txt", 0, 0))
        jobs.extend((MODELS / f"full_{SEEDS[0]}.txt", 0, m) for m in [1, 3])
    args = [WORK / "typed_b_eval", w, str(WINDOWS[w]["period"]), str(cut), str(DELAY)]
    out = subprocess.check_output(args + [str(y) for x in jobs for y in x], text=True)
    rows = []
    for line in out.splitlines():
        win, img, *values = line.split(",")
        rows.append(dict(zip(FIELDS, [win, Path(img).stem, *map(int, values)], strict=True)))
    print(w, len(rows), flush=True)
    return rows


def choose(rows, omit):
    relevant = [r for r in rows if r["window"].split("_")[1] != omit]
    totals = Counter()
    for r in relevant:
        totals[r["support"], r["form"], r["lead"]] += r["timely"]
    choice = {}
    for s in SUPPORT:
        fallback = max(LEAD, key=lambda lead: sum(totals[s, f, lead] for f in range(3)))
        leads = [
            max(LEAD, key=lambda lead: (totals[s, f, lead], lead == fallback)) for f in range(3)
        ]
        choice[s] = sum(totals[s, f, lead] for f, lead in enumerate(leads)), leads
    s = max(choice, key=lambda i: (choice[i][0], i))
    n, leads = choice[s]
    for seed in SEEDS:
        name = f"{omit}_{seed}.txt"
        lines = (WORK / name).read_text().splitlines()
        lines[0] = " ".join(lines[0].split()[:4] + list(map(str, [s, *leads])))
        (MODELS / name).write_text("\n".join(lines) + "\n")
    print(omit, s, leads, n, flush=True)
    return {
        "omit": omit,
        "support": s,
        "pointer": leads[0],
        "index": leads[1],
        "bitmap": leads[2],
        "total": n,
    }


def main():
    build("typed_b_eval")
    with ThreadPoolExecutor(3) as ex:
        rows = [r for a in ex.map(run, EARLY) for r in a]
        dump("lead", rows)
        dump(
            "selected",
            [choose(rows, k) for k in ["full", *sorted({w.split("_")[1] for w in EARLY})]],
        )
        dump("later", [r for a in ex.map(run, LATER) for r in a])


if __name__ == "__main__":
    main()
