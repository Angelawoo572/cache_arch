#!/usr/bin/env python3
"""Validate and summarize complete comparisons from one or more M9 scorer folders.

    python analysis/traversal_rollup.py measurement/traversal/anchor measurement/traversal/sweep --out measurement/traversal/report

Each folder supplies windows.csv, optionally mechanisms.csv and lifecycle.csv.
A subset of windows or arms is OK. A scored arm needs its reference in the union.
No raw traces, gem5 environment, NumPy or simulator state are needed.
"""
import argparse
import csv
import hashlib
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean, geometric_mean

PATTERN = re.compile(r"m9_(fast|all|step|line|fill|return|plus)_d(\d+)_h(\d+)_w(\d+)_b(\d+)")
OLD = ("nopf", "stride", "fast", "bop", "ampm")
COUNTS = ("original_misses", "timely", "late", "miss", "other", "gained", "lost", "net",
          "gained_from_residual", "gained_from_other", "reference_residual",
          "residual_now", "residual_persistent", "residual_new")
UNITS = ("stride", "spp", "btu")
EVENTS = ("issued", "used", "late", "unused", "filled")
HOPS = tuple(f"hop_{i}" for i in range(4))
LEVELS = ("l1d", "l2", "l3")
TRAFFIC = ("dram_read_bursts", "dram_write_bursts", "dram_read_bytes", "dram_write_bytes",
           "dram_bytes", "controller_read_requests", "controller_write_requests",
           "controller_read_retries", "controller_write_retries", "dtb_rdAccesses", "dtb_rdMisses",
           "dtb_wrAccesses", "dtb_wrMisses", *(k + "_mshr_blocked_cycles" for k in LEVELS))
EVENT_COUNTS = (*HOPS, *(f"{e}_{u}" for u in UNITS for e in EVENTS),
                "budget_denied_polls", "xlat_hits", "xlat_misses", "xlat_faults", "xlat_rejected",
                "issue_full", "jobs_full", "trigger_drops", "expired", "duplicates", "untyped_fills")
GEO = ("ipc", "ipc_ratio_vs_fast", "ipc_ratio_vs_nopf", "ipc_ratio_vs_old_fast",
       "ipc_ratio_vs_stride", "ipc_ratio_vs_bop", "ipc_ratio_vs_ampm",
       "ipc_ratio_vs_one_link", "dram_bytes_ratio_vs_fast", "dram_read_bursts_ratio_vs_fast")
MEAN = ("gained_share", "lost_share", "net_share", "late_share", "timely_share",
        "residual_coverage", "residual_stall_share", "m5_top_stall_share_matched",
        "controller_avg_read_queue", "controller_avg_write_queue",
        *(k + "_mean" for k in ("stride_q", "spp_q", "btu_q")),
        *(f"in_service_{k}_mean" for k in LEVELS), *(f"full_{k}_share" for k in LEVELS),
        "xlat_miss_share", "dtb_rd_miss_share", "issues_per_16_cycles",
        *(k + "_per_ki" for k in TRAFFIC + EVENT_COUNTS))


def require(condition, why):
    if not condition:
        raise ValueError(str(why))


def num(row, key):
    val = row.get(key)
    if val in ("", None):
        return None
    v = float(val)
    require(math.isfinite(v), f"nonfinite {key}={val}")
    return v


def div(x, y, scale=1):
    return x / y * scale if x is not None and y else None


def aggregate(values, fn=sum):
    values = list(values)
    if not values or None in values or (fn == geometric_mean and min(values) <= 0):
        return None
    return fn(values)


def check(x, y, what):
    require(x is not None and y is not None and math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-8),
            f"{what}: {x} != {y}")


def arm_name(start="all", d=64, h=2, w=4, b=2):
    return f"m9_{start}_d{d}_h{h}_w{w}_b{b}"


def design(arm):
    if arm in OLD:
        return arm, None, None, None, 0
    m = PATTERN.fullmatch(arm)
    require(m, f"bad arm {arm}")
    return m[1], *map(int, m.groups()[1:])


def cohort(window):
    if window.startswith("micro_stride__"):
        return "stride_control"
    if window.startswith("micro_"):
        return "micro"
    require(window.startswith("gap_"), f"unknown cohort {window}")
    return "gap"


def rowkey(row):
    return f"{row['workload']}__o{int(row['offset'])}", row["arm"], row["reference"]


def read_inputs(paths):
    windows, slices, history, sources = {}, {}, {}, []
    for folder in paths:
        for name, dest in (("windows", windows), ("mechanisms", slices), ("lifecycle", history)):
            path = folder / (name + ".csv")
            if name != "windows" and not path.exists():
                continue
            with path.open(encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
                        f"missing or duplicate headers in {path}")
                n = 0
                for n, raw in enumerate(reader, 1):
                    require(None not in raw and None not in raw.values(), f"ragged {path} row {n}")
                    row = {k: v for k, v in raw.items() if v != ""}
                    if name == "lifecycle":
                        key = (row["window"], row["arm"], int(row["lookback_cycles"]), row["reason"])
                    else:
                        key = rowkey(row)
                        if name == "mechanisms":
                            key += (row["kind"], row["mechanism"])
                        else:
                            # These hindsight controls depend on the other rows in a single input file.
                            for field in ("matched_controls", "best_matched_control", "ipc_ratio_vs_best_matched"):
                                row.pop(field, None)
                    if key in dest:
                        require(dest[key] == row, f"conflicting observations for {key} in {path}")
                    dest[key] = row
            sources.append(dict(input_folder=folder.name, file=path.name, rows=n,
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    require(windows, "empty window table")
    return windows, slices, history, sources


def audit_counts(row, key):
    v = {k: num(row, k) for k in COUNTS}
    for k, n in v.items():
        require(n is not None and n.is_integer() and (k == "net" or n >= 0), f"{key} invalid {k}")
    check(sum(v[k] for k in ("timely", "late", "miss", "other")), v["original_misses"], key)
    check(v["gained"] - v["lost"], v["net"], f"{key} net")
    check(v["gained_from_residual"] + v["gained_from_other"], v["gained"], key)
    check(v["late"] + v["miss"], v["residual_now"], key)
    check(v["residual_persistent"] + v["residual_new"], v["residual_now"], key)
    require(v["gained"] <= v["timely"] and v["lost"] <= v["original_misses"] - v["timely"]
            and v["residual_persistent"] + v["gained_from_residual"] <= v["reference_residual"],
            f"{key} impossible intersection")


def audit(windows, slices, history):
    unique, partition, events = {}, defaultdict(list), defaultdict(list)
    for key, r in windows.items():
        win, arm, ref = key
        ctrl = windows.get((win, ref, ref))
        require(ctrl and design(ref)[0] == "fast", f"{key} missing fast reference")
        b = design(arm)[-1]
        if arm not in OLD:
            check(num(r, "budget"), b, f"{key} arm budget")
            check(design(ref)[-1], b, f"{key} matched budget")
            for param, val in zip(("distance", "depth", "width"), design(arm)[1:4]):
                if param in r:
                    check(num(r, param), val, f"{key} {param}")
            if "m9.roi_insts" in r:
                check(num(r, "m9.roi_insts"), num(r, "instructions"), f"{key} event ROI")
            if "m9.s10_rows" in r:
                check(num(r, "m9.s10_rows"), num(r, "m9.pressure_samples"), f"{key} pressure sampling")
        if "same_budget" in r and arm != "nopf":
            require(r["same_budget"] == str(b == design(ref)[-1]), f"{key} same_budget")
        require(r.get("same_address_hash") != "False", f"{key} V1 address mismatch")
        for col in ("original_misses", "instructions", "loads", "uops"):
            check(num(r, col), num(ctrl, col), f"{key} {col}")
        require(num(r, "cycles") > 0 and num(r, "instructions") > 0, f"{key} invalid ROI")
        check(num(r, "ipc"), num(r, "instructions") / num(r, "cycles"), f"{key} IPC")
        audit_counts(r, key)
        check(num(r, "timely") - num(ctrl, "timely"), num(r, "net"), f"{key} timely")
        check(num(r, "reference_residual"), num(ctrl, "residual_now"), f"{key} residual")
        if arm == ref:
            check(num(r, "gained") + num(r, "lost") + num(r, "residual_new"), 0, key)
        if any(f"m9.{k}" in r for k in HOPS):
            check(aggregate(num(r, "m9." + k) for k in HOPS), num(r, "m9.issued_btu"), f"{key} hops")
        old = unique.setdefault((win, arm), r)
        for col in ("instructions", "cycles", "original_misses", "timely", "late", "miss",
                    "residual_stall_cycles", *TRAFFIC):
            require(num(old, col) == num(r, col), f"{key} inconsistent {col} across references")
    for k, r in slices.items():
        key = k[:3]
        require(key in windows and r["kind"] in ("partition", "overlap"), f"unknown {k}")
        audit_counts(r, k)
        check(num(r, "now_late_stall") + num(r, "now_miss_stall"), num(r, "residual_stall"), k)
        if r["kind"] == "partition":
            partition[key].append(r)
    for key, rows in partition.items():
        for k in (*COUNTS, "residual_stall"):
            check(sum(num(x, k) for x in rows), num(windows[key], k if k in COUNTS else "residual_stall_cycles"),
                  f"{key} partition {k}")
        check(sum(num(x, "reference_residual_stall") for x in rows),
              num(windows[(key[0], key[2], key[2])], "residual_stall_cycles"),
              f"{key} partition reference stall")
    for k, r in history.items():
        require(k[:2] in unique and k[2] > 0, f"unmatched S7 {k}")
        for field in ("loads", "stall_cycles"):
            check(num(r, "late_" + field) + num(r, "miss_" + field),
                  num(r, "residual_loads" if field == "loads" else field), k)
        check(num(r, "btu_issues"), num(unique[k[:2]], "m9.issued_btu"), f"{k} S7 issues")
        check(num(r, "s7_rows"), num(unique[k[:2]], "m9.s7_rows"), f"{k} S7 rows")
        events[k[:3]].append(r)
    for k, rows in events.items():
        for field, total in (("residual_loads", "residual_now"), ("stall_cycles", "residual_stall_cycles"),
                             ("late_loads", "late"), ("miss_loads", "miss")):
            check(sum(num(x, field) for x in rows), num(unique[k[:2]], total), f"{k} S7 {field}")
    return unique


def enrich(k, row, windows, unique):
    win, arm, ref = k
    start, d, h, w, b = design(arm)
    ctrl = windows[win, ref, ref]
    ref_b = design(ref)[-1]
    result = dict(cohort=cohort(win), window=win, arm=arm, reference=ref, reference_budget=ref_b,
                  same_budget=None if arm == "nopf" else b == ref_b, start=start,
                  distance=d, depth=h, width=w, budget=b, instructions=row["instructions"],
                  cycles=row["cycles"], ipc=row["ipc"], reference_ipc=ctrl["ipc"])

    def put(name, value):
        if name in row:
            check(num(row, name), value, f"{k} {name}")
        result[name] = value


    one = arm_name("step", h=1, b=ref_b)
    for label, name in (("fast", ref), ("old_fast", "fast"), ("nopf", "nopf"), ("bop", "bop"),
                        ("ampm", "ampm"), ("stride", "stride"), ("one_link", one)):
        target = unique.get((win, name), {})
        if target:
            put("ipc_ratio_vs_" + label, div(num(row, "ipc"), num(target, "ipc")))
        else:
            result["ipc_ratio_vs_" + label] = None
    for field in ("dram_bytes", "dram_read_bursts"):
        put(field + "_ratio_vs_fast", div(num(row, field), num(ctrl, field)))
    for field in ("gained", "lost", "net", "late", "timely"):
        put(field + "_share", div(num(row, field), num(row, "original_misses")))
    put("residual_coverage", div(num(row, "gained_from_residual"), num(row, "reference_residual")))
    put("residual_stall_share", div(num(row, "residual_stall_cycles"), num(row, "cycles")))
    for field in TRAFFIC:
        result[field + "_per_ki"] = div(num(row, field), num(row, "stats_instructions"), 1000)
    for field in EVENT_COUNTS:
        result[field + "_per_ki"] = div(num(row, "m9." + field), num(row, "instructions"), 1000)

    def m(key):
        return num(row, "m9." + key)

    for field in ("stride_q", "spp_q", "btu_q", *("in_service_" + lev for lev in LEVELS)):
        result[field + "_mean"] = div(m(field + "_sum"), m("pressure_samples"))
    for lev in LEVELS:
        result[f"full_{lev}_share"] = div(m(f"full_{lev}_samples"), m("pressure_samples"))
    result["xlat_miss_share"] = div(m("xlat_misses"), aggregate([m("xlat_hits"), m("xlat_misses")]))
    result["dtb_rd_miss_share"] = div(num(row, "dtb_rdMisses"), num(row, "dtb_rdAccesses"))
    issued = aggregate(m("issued_" + u) for u in UNITS)
    result["issues_per_16_cycles"] = div(issued, num(row, "cycles"), 16)
    return {**result, **{key: v for key, v in row.items() if key not in result}}


def buckets(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    for k, batch in sorted(groups.items()):
        yield dict(zip(keys, k)), batch


def summarize(rows):
    result = dict(windows=len(rows), window_ids="|".join(sorted(r["window"] for r in rows)))
    for k in GEO:
        result[k + "_gmean"] = aggregate((num(r, k) for r in rows), geometric_mean)
    for k in COUNTS:
        result[k + "_total"] = sum(int(r[k]) for r in rows)
    for k in MEAN:
        result[k if k.endswith("_mean") else k + "_mean"] = aggregate((num(r, k) for r in rows), fmean)
    return result


def comparisons(rows):
    groups, axes, controls = [], [], []
    for key, batch in buckets(rows, ("cohort", "arm", "reference")):
        result = dict(key)
        for k in ("reference_budget", "same_budget", "start", "distance", "depth", "width", "budget"):
            result[k] = batch[0][k]
        result["ipc_wins"] = sum(num(r, "ipc_ratio_vs_fast") > 1 for r in batch)
        groups.append({**result, **summarize(batch)})
    # A conventional execution can appear under several reference budgets.
    distinct = {(r["window"], r["arm"]): r for r in rows if r["arm"] in OLD}
    for key, batch in buckets(distinct.values(), ("cohort", "arm")):
        info = summarize(batch)
        cols = ("windows", "window_ids", "ipc_gmean", "ipc_ratio_vs_nopf_gmean",
                "ipc_ratio_vs_old_fast_gmean", "timely_share_mean", "late_share_mean",
                "residual_stall_share_mean", "dram_bytes_per_ki_mean", "dram_read_bursts_per_ki_mean")
        controls.append({**key, **{c: info[c] for c in cols}})
    # Compare each point with the axis default on the very same windows.
    # Keep the historical uncapped fast separate from the metered wrapper at B=0.
    index = {(r["window"], r["arm"], r["reference"]): r for r in rows}
    groups_by_axis = defaultdict(list)
    for r in rows:
        if r["arm"] in OLD or r["start"] == "fast":
            continue
        start, d, h, w, b = design(r["arm"])
        axes_for_row = []
        if d == 64 and w == 4 and b == 2 and (h == 2 or (start == "step" and h == 1)):
            axes_for_row.append(("starts", "one_link" if h == 1 else start, arm_name()))
        if start == "all" or (start == "step" and h == 1):
            default = [64, 2 if start == "all" else 1, 4, 2]
            values = [d, h, w, b]
            for i, axis in enumerate(("distance", "depth", "width", "budget")):
                if start == "step" and i in (1, 2):
                    continue
                if all(values[j] == default[j] for j in range(4) if i != j):
                    axis = ("all_" if start == "all" else "one_link_") + axis
                    axes_for_row.append((axis, values[i], arm_name(start, *default)))
        for axis, value, base in axes_for_row:
            groups_by_axis[(r["cohort"], axis, value, base, r["arm"], r["reference"])].append(r)
    for (suite, axis, point, base, arm, ref), batch in sorted(groups_by_axis.items()):
        ref2 = re.sub(r"_b\d+$", "_b2", ref) if ref != "fast" else arm_name("fast")
        pairs = [(r, index.get((r["window"], base, ref2))) for r in batch]
        pairs = [(r, a) for r, a in pairs if a is not None]
        ratio = aggregate((num(r, "ipc") / num(a, "ipc") for r, a in pairs), geometric_mean)
        axes.append(dict(cohort=suite, axis=axis, point=point, arm=arm, reference=ref,
                         baseline_arm=base, paired_windows=len(pairs),
                         paired_window_ids="|".join(sorted(r["window"] for r, _ in pairs)),
                         ipc_ratio_vs_axis_default_gmean=ratio, **summarize(batch)))
    return groups, controls, axes


def diagnostics(windows, slices, history, unique):
    rows = []
    for key, r in sorted(slices.items()):
        window, arm, ref, kind, reason = key
        rows.append(dict(cohort=cohort(window), window=window, arm=arm, reference=ref, kind=kind,
                         reason=reason, lookback_cycles=None, loads=num(r, "residual_now"),
                         stall=num(r, "residual_stall"), total=num(windows[key[:3]], "residual_stall_cycles")))
    for key, r in sorted(history.items()):
        win, arm, back, reason = key
        rows.append(dict(cohort=cohort(win), window=win, arm=arm, reference="", kind="S7",
                         reason=reason, lookback_cycles=back, loads=num(r, "residual_loads"),
                         stall=num(r, "stall_cycles"), total=num(unique[win, arm], "residual_stall_cycles")))
    result = []
    for key, batch in buckets(rows, ("cohort", "arm", "reference", "kind", "lookback_cycles", "reason")):
        result.append(dict(key, windows=len(batch), window_ids="|".join(sorted(r["window"] for r in batch)),
                           residual_loads_total=int(sum(r["loads"] for r in batch)),
                           residual_stall_cycles_total=sum(r["stall"] for r in batch),
                           stall_share_mean=aggregate((div(r["stall"], r["total"]) for r in batch), fmean)))
    return result


def fmt(v, spec=".4f"):
    return "—" if v is None else format(float(v), spec)


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    for row in rows:
        require(len(row) == len(header), "table column mismatch")
        out.append("| " + " | ".join(map(str, row)) + " |")
    return "\n".join(out)


def markdown(rows, groups, controls, axes, reasons, slices, history):
    links = ["[逐窗口](per_window.csv)", "[同配置汇总](grouped.csv)", "[输入校验和](inputs.csv)"]
    if controls:
        links.append("[原始对照](controls.csv)")
    if axes:
        links.append("[单轴配对](axes.csv)")
    text = ["# M9 实测对照与参数敏感度", " · ".join(links),
            "只汇总本次输入中已有的结果。GAP、结构微基准和 stride 负对照分开。"
            "不同参数可能覆盖不同窗口，窗口标识见各表的 window_ids。"
            "同一窗口、配置和参照只计一次。破折号与 CSV 空白表示未记录、分母为零或组内有缺值。"]
    if reasons:
        links = ["[停顿归因汇总](diagnostics.csv)"]
        if slices:
            links.append("[逐窗口机制](mechanisms.csv)")
        if history:
            links.append("[逐窗口 S7](lifecycle.csv)")
        text.append(" · ".join(links))
    axes_zh = {"all_distance": "联合 D", "all_depth": "联合 H", "all_width": "联合 W",
               "all_budget": "联合 B", "one_link_distance": "单跳 D", "one_link_budget": "单跳 B",
               "starts": "启动方式"}
    labels = {"gap": "GAP", "micro": "结构微基准", "stride_control": "Stride 负对照"}
    for name, label in labels.items():
        batch = [r for r in rows if r["cohort"] == name]
        if not batch:
            continue
        text.append(f"## {label} · {len(set(r['window'] for r in batch))} 个窗口")
        anchor = [r for r in batch if r["arm"] == arm_name()]
        if anchor:
            for g in groups:
                if g["cohort"] == name and g["arm"] == arm_name():
                    n = g["windows"]
                    text.append(f"联合启动 D64、H2、W4、B2 与 `{g['reference']}` 同窗比较。"
                                f"{g['ipc_wins']}/{n} 个窗口 IPC 提高，IPC 几何平均比 "
                                f"{fmt(g['ipc_ratio_vs_fast_gmean'])}，DRAM 总字节几何平均比 "
                                f"{fmt(g['dram_bytes_ratio_vs_fast_gmean'])}。"
                                f"及时首次使用共新增 {g['gained_total']:,}、丢失 {g['lost_total']:,}、"
                                f"净变化 {g['net_total']:+,}。各窗净变化除以各自原始 miss 数后等权平均为 "
                                f"{fmt(g['net_share_mean'], '+.2%')}。")
            text.append(table(
                ("窗口", "参照 IPC", "联合 IPC", "原始 miss", "新增", "丢失", "净值", "晚到",
                 "剩余停顿 / 周期", "DRAM 字节比", "BTU 发射 / 千指令"),
                [(r["window"], fmt(r["reference_ipc"]), fmt(r["ipc"]), r["original_misses"],
                  r["gained"], r["lost"], r["net"], r["late"], fmt(r["residual_stall_share"], ".2%"),
                  fmt(r["dram_bytes_ratio_vs_fast"]), fmt(r["issued_btu_per_ki"], ".2f")) for r in anchor]))
            text.append(table(
                ("窗口", "BTU 平均队长", "L2 服务中 MSHR", "L2 满表率", "L3 满表率",
                 "BTU 预查 miss 率", "翻译完成拒绝 / 千指令", "共享发射 / 16 周期"),
                [(r["window"], fmt(r["btu_q_mean"]), fmt(r["in_service_l2_mean"]),
                  fmt(r["full_l2_share"], ".2%"), fmt(r["full_l3_share"], ".2%"),
                  fmt(r["xlat_miss_share"], ".2%"), fmt(r["xlat_rejected_per_ki"]),
                  fmt(r["issues_per_16_cycles"])) for r in anchor]))
        else:
            text.append("本组尚无 D64、H2、W4、B2 联合启动结果。")
        old = [g for g in controls if g["cohort"] == name]
        if old:
            text.append("### 未额外限流的历史对照")
            text.append(table(
                ("配置", "窗数", "IPC 几何均值", "IPC / NoPF", "及时率", "晚到率", "DRAM 字节 / 千指令"),
                [(g["arm"], g["windows"], fmt(g["ipc_gmean"]), fmt(g["ipc_ratio_vs_nopf_gmean"]),
                  fmt(g["timely_share_mean"], ".2%"), fmt(g["late_share_mean"], ".2%"),
                  fmt(g["dram_bytes_per_ki_mean"], ".1f")) for g in old]))
        fast0 = [r for r in batch if r["arm"] == r["reference"] and r["start"] == "fast"
                 and r["budget"] == 0 and r["arm"] != "fast" and r["ipc_ratio_vs_old_fast"] is not None]
        if fast0:
            old_by_win = {r["window"]: r for r in batch if r["arm"] == "fast"}

            def identical(fields):
                return sum(all(num(r, k) is not None and num(r, k) == num(old_by_win[r["window"]], k)
                               for k in fields) for r in fast0)

            text.append(f"关闭附加限额后，{len(fast0)} 个窗口可与历史 Fast 核对。"
                        f"其中 {identical(['cycles'])} 个精确周期数相同，"
                        f"{identical(['timely', 'late', 'miss'])} 个及时、晚到和再 miss 总数均相同。"
                        "计数一致仅能验证这些汇总项。")
        strip = [a for a in axes if a["cohort"] == name]
        if strip:
            text.append("### 启动方式与单轴变化")
            text.append("每点以同预算 Fast 为参照。末两列只取该点与轴默认配置共有的窗口，"
                        "直接比较两次 IPC。若两列窗数不同，不宜跨行比较未配对的汇总值。")
            text.append(table(
                ("轴", "取值", "窗数", "IPC / 参照", "新增率", "丢失率", "净变化", "DRAM 字节比",
                 "配对窗数", "IPC / 轴默认"),
                [(axes_zh[a["axis"]], a["point"], a["windows"], fmt(a["ipc_ratio_vs_fast_gmean"]),
                  fmt(a["gained_share_mean"], ".2%"), fmt(a["lost_share_mean"], ".2%"),
                  fmt(a["net_share_mean"], "+.2%"), fmt(a["dram_bytes_ratio_vs_fast_gmean"]),
                  a["paired_windows"], fmt(a["ipc_ratio_vs_axis_default_gmean"])) for a in strip]))
        focus = [r for r in reasons if r["cohort"] == name and r["arm"] == arm_name()
                 and r["residual_loads_total"]]
        if focus:
            text.append("### 联合启动的剩余停顿")
            text.append(table(
                ("分类", "证据", "S7 回看周期", "窗数", "剩余 load 合计", "平均停顿份额"),
                [(r["kind"], r["reason"], r["lookback_cycles"] or "—", r["windows"],
                  r["residual_loads_total"], fmt(r["stall_share_mean"], ".2%")) for r in focus]))
    text.extend(["## 统计口径与限制",
        "- IPC 比按相同窗口、固定指令数计算，跨窗取几何平均。DRAM 比也用几何平均。"
        "缺失值和非正的几何平均项使该组对应结果留空。其余比例与强度在各窗口内计算后取算术平均。"
        "带 total 的列为原始数量之和。旧 fast 为无额外限流的 Stride + SPP，"
        "新配置的 reference 指明实际参照。same_budget 为 False 的历史对照只作背景。",
        "- 新增、丢失、净值、及时、晚到的分母都是 NoPF 拥有 L2 miss 的已提交 load。"
        "及时首次使用允许 L1D 或 L2 命中，晚到合并与再次 miss 排除在外。"
        "新增可能来自原先的其他命中，gained_from_residual 单列原先晚到或再次 miss 的目标。"
        "ROB 队首等待时间无法直接换算为可节省的周期。",
        "- D 为同 PC 步进实例数，H 为最多跟随的关系数，W 为每次启动的宽度上限，B 为每对齐 16 周期的共享发射上限，"
        "0 关闭附加限额。联合和启动消融以 all D64 H2 W4 B2 为轴默认，单跳以 step D64 H1 W4 B2 为轴默认。"
        "同预算的实际流量仍可能不同。交互组合另见 grouped.csv。",
        "- 每千指令列以 per_ki 结尾。M9 事件使用精确 ROI 指令数，gem5 原生控制器、DRAM、MSHR 阻塞周期和 "
        "dTLB 使用 stats_instructions，原生统计多约 2,000 条指令。DRAM 字节比使用原始读写总量。"
        "issued、used、late、unused 是各自在窗口内发生的事件，可能跨越窗口边界。",
        "- 队长、服务中 MSHR 和满表率在 L2 需求访问时采样。BTU 翻译 miss 率只含预查 hit 与 miss。"
        "入口拒绝和完成时拒绝另列。SE 模式不模拟真实页表遍历流量。"
        "共享发射为窗口内三条路径交付总数乘 16 再除以周期，边界可能跨帧。",
        "- partition 是互斥机制，overlap 可重叠。S7 表示需求发射前同物理行的最近事件，"
        "不匹配可能包含尚未翻译的候选。归因仅描述观察到的相关性。"
        "每组的停顿份额按有相应诊断的窗口统计，零停顿窗口使该组比例留空。"])
    return "\n\n".join(text) + "\n"


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        cols = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True, help="fresh directory")
    args = ap.parse_args(argv)
    windows, slices, history, sources = read_inputs(args.inputs)
    unique = audit(windows, slices, history)
    rows = [enrich(k, r, windows, unique) for k, r in sorted(windows.items())]
    groups, controls, axes = comparisons(rows)
    reasons = diagnostics(windows, slices, history, unique)
    report = markdown(rows, groups, controls, axes, reasons, slices, history)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in (("inputs", sources), ("per_window", rows), ("grouped", groups),
                       ("controls", controls), ("axes", axes), ("diagnostics", reasons),
                       ("mechanisms", list(slices.values())), ("lifecycle", list(history.values()))):
        if data:
            write_csv(args.out / (name + ".csv"), data)
    (args.out / "README.md").write_text(report, encoding="utf-8")
    print(f"{len(unique)} executions, {len(rows)} comparison rows, {len(groups)} arm groups. {args.out}")


if __name__ == "__main__":
    main()
