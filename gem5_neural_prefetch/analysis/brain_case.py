"""Paired follow-up for the program where high B eligibility gave little speedup."""

import numpy as np
from brain_coverage import DATA, paired, references, source
from brain_results import ROOT, SEEDS, number, ratio, rows, write


def main():
    intervention = rows("bc_authorize.csv")
    (window,) = {r["window"] for r in intervention}
    group = intervention + [
        r for r in rows("full.csv") if r["window"] == window and r["arm"] in {"fast", "joint"}
    ]
    expected = {str(seed) for seed in SEEDS}
    for key in ("open_b", "joint"):
        selected = [r for r in group if r["arm"] == key]
        assert len(selected) == len(expected) and {r["seed"] for r in selected} == expected
    cases = {(r["arm"], r["seed"]): r for r in group}
    control = {r["arm"]: r for r in rows("control.csv") if r["window"] == window}
    check = references()[window]
    ref = source(window, int(check["loads"]))
    archive = np.fromfile(DATA / f"{window}.u8", "u1")
    out = []
    sites = []
    for result, detail, _ in paired(window, group, ref, archive, 10, check):
        arm, seed = result["arm"], result["seed"]
        if arm == "fast":
            continue
        r = cases[arm, seed]
        main = cases["joint", seed]
        assert r["warmup"] == main["warmup"] and r["roi_insts"] == main["roi_insts"]
        record = {"arm": arm, "seed": seed, "window": window}
        for target, base in [
            ("fast", control["fast"]),
            ("d32", control["conventional"]),
            ("joint", main),
        ]:
            for column, field in [("ipc", "ipc"), ("traffic", "dram_bytes_per_ki")]:
                record[column + "_vs_" + target] = ratio(float(r[field]), float(base[field]))
        for key in [
            "ipc",
            "dram_bytes_per_ki",
            "issued_btu",
            "used_btu",
            "late_btu",
            "xlat_misses",
            "jobs_full",
            "issue_full",
        ]:
            record[key] = r[key]
        for key in [
            "edges",
            "indicator_drops",
            "root_plans",
            "direct_plans",
            "scaled_plans",
            "two_link_plans",
            "roots_sent",
            "children_sent",
            "local_sent",
            "use_child",
        ]:
            record[key] = int(number(r, "learned_" + key))
        for key in [
            "gained",
            "lost",
            "net",
            "gained_from_residual",
            "residual_now",
            "residual_new",
            "miss",
            "late",
        ]:
            record[key] = result[key]
        out.append(record)
        sites.extend(detail)
    write(ROOT / "bc_pairs.csv", out)
    write(ROOT / "bc_sites.csv", sites)


if __name__ == "__main__":
    main()
