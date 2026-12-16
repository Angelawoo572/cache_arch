"""Is a D32-only gap in the address range of any earlier local query?"""

import subprocess

import numpy as np
from brain_coverage import DATA, source
from brain_overlap import live
from brain_results import group, means
from list_results import exact
from route_trials import OUT, ROOT, SEEDS, STUDY, WORK, load, read, windows, write


def verify(ref, ids, leads, horizon, span):
    # Check evenly spaced targets against an independent vectorized query.
    for k in np.linspace(0, len(ids) - 1, 100, dtype=int):
        i = ids[k]
        issue = int(ref[i, 5])
        start, end = np.searchsorted(ref[:i, 6], [max(0, issue - horizon), issue])
        rows = ref[start:end]
        delta = int(ref[i, 1] >> 6) - (rows[:, 1] >> 6).astype(np.int64)
        pos = (delta > 0) & (delta <= span)
        for lane, mask in enumerate(
            (pos, pos & (rows[:, 0] == ref[i, 0]), (delta < 0) & (delta >= -span))
        ):
            expected = issue - int(rows[mask, 6].min()) + 1 if mask.any() else 0
            assert expected == leads[k, lane]


def main():
    arm = load("policy.json")["selected"]
    data = exact(read(OUT / "control.csv") + read(OUT / "held.csv"))
    checked = exact(read(OUT / "held_coverage.csv"))
    (schedule,) = [r for r in read(OUT / "timing.csv") if r["arm"] == arm and r["consumers"] == "0"]
    # local_ready includes dispatch. Allow three translation and one handoff cycle.
    local = int(schedule["local_ready"]) + 4
    heads = {r["family"]: int(r["latency"]) for r in read(OUT / "attention/selected.csv")}
    shapes = {
        tuple((ROOT / "a/models" / f"full_{s}.txt").read_text().splitlines()[0].split()[1:8])
        for s in SEEDS
    }
    (shape,) = shapes
    bins, width, stride, _, _, _, lifetime = map(int, shape)
    span = width + (bins - 1) * stride
    exe = WORK / "span"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "analysis/route_span.cc",
            "-o",
            exe,
        ],
        check=True,
    )
    sites = read(OUT / "control_sites.csv")
    events = []
    for w in windows():
        base = data["conventional", "0", w]
        ref = source(w, int(base["load_commits"]))
        d = live(base, ref)
        period = int(base["period"])
        horizon = lifetime * period
        path = DATA / (w + ".u8")
        f = np.fromfile(path, "u1")
        ids = np.flatnonzero(((f & 32) != 0) & np.isin(f & 3, [1, 2]))
        file = WORK / (w + ".leads")
        subprocess.run(
            [exe, STUDY / "raw/m11" / w / "load.bin", path, str(span), str(horizon), file],
            check=True,
        )
        leads = np.fromfile(file, "<u8").reshape(-1, 3)
        assert len(ids) == len(leads)
        verify(ref, ids, leads, horizon, span)
        ahead, same, back = leads.T
        service = ref[ids, 7]
        width = ref[ids, 4]
        valid = (ref[ids, 5] > 0) & (service > 0) & (width > 0) & ((ref[ids, 1] & 63) + width <= 64)
        required = service + period * local
        tests = {
            "valid": valid,
            "forward": valid & (ahead > 0),
            "service_only": valid & (ahead > service),
            "local": valid & (ahead > required),
            "same_pc": valid & (same > required),
            "either_direction": valid & (np.maximum(ahead, back) > required),
        }
        for family in ("attention1", "attention2"):
            extra = heads[family] - heads["cnn"]
            tests[family] = valid & (ahead > required + period * extra)
        pcs = sorted({r["pc"] for r in sites if r["window"] == w})
        where = {pc: np.flatnonzero(ref[ids, 0] == int(pc, 16)) for pc in pcs}
        for seed in SEEDS:
            key = arm, str(seed), w
            ml = live(data[key], ref)[ids] == 0
            conventional = d[ids] == 0
            for name, mask in (
                ("gaps", np.ones(len(ids), bool)),
                ("d32_only", conventional & ~ml),
                ("arm_only", ml & ~conventional),
                ("neither", ~ml & ~conventional),
            ):
                check = "reference_residual" if name == "gaps" else name
                assert mask.sum() == int(checked[key][check])

                def add(pc, m, ix):
                    events.append(
                        dict(
                            scope=w,
                            cohort=name,
                            pc=pc,
                            seed=seed,
                            loads=int(m.sum()),
                            **{k: int((m & v[ix]).sum()) for k, v in tests.items()},
                        )
                    )

                add("all", mask, slice(None))
                for pc, ix in where.items():
                    add(pc, mask[ix], ix)
        print(w, len(ids), span, lifetime, local, flush=True)
    fields = list(events[0])[4:]
    for (cohort, seed), rows in group(
        [r for r in events if r["pc"] == "all"], "cohort", "seed"
    ).items():
        events.append(
            dict(
                scope="all",
                cohort=cohort,
                pc="all",
                seed=seed,
                **{k: sum(r[k] for r in rows) for k in fields},
            )
        )
    write(OUT / "span_by_seed.csv", events)
    write(OUT / "span.csv", list(means(events, ["scope", "cohort", "pc"], fields)))


if __name__ == "__main__":
    main()
