#!/usr/bin/env python3
"""Summarize only the published M1–M8 windows. No simulator or raw traces needed.

Run from gem5_neural_prefetch with python3 analysis/traversal_evidence.py.
Use --check for a read-only reproducibility check. No M9 measurements are imputed.
"""
import argparse
import csv
import io
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import geometric_mean, median

HERE = Path(__file__).resolve().parents[1]
TABLES = HERE / "measurement" / "tables"
OUT = HERE / "measurement" / "traversal"
ARMS = ("stride", "fast", "bop", "ampm")
DIST = (1, 2, 4, 8, 16, 32, 64)
MECHANISMS = ("same_pc_delta", "value_depth_1", "value_depth_2_plus",
              "offset_on_known_page", "temporal_repeat", "none")


def rows(name):
    with (TABLES / (name + ".csv")).open(encoding="utf-8", newline="") as src:
        yield from csv.DictReader(src)


def key(row):
    return row["workload"], int(row["offset"])


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def index(name, all_arms=False):
    out = {}
    for row in rows(name):
        arm = row.get("arm", "fast")
        if arm not in (ARMS if all_arms else ("fast",)):
            continue
        k = (*key(row), arm) if all_arms else key(row)
        checked(k not in out, f"{name}: duplicate {k}")
        out[k] = row
    return out


def conventional():
    windows = index("windows", all_arms=True)
    residual = index("m1_residual", all_arms=True)
    valid = index("validation_windows")
    micro = {r["program"]: r for r in rows("validation")}
    checked(len(valid) == 16 and len(micro) == 5, "Expected the original GAP and micro panels")
    panel = {}
    for k in sorted(set(valid) | {(name, 0) for name in micro}):
        gap = k in valid
        validation = valid[k] if gap else micro[k[0]]
        checked(all(v == "pass" for field, v in validation.items()
                    if field.startswith(("V1_", "V4_reconciliation", "V5_"))), f"validation {k}")
        fast = windows[k + ("fast",)]
        checked(fast["loads"] == validation["committed_loads"], f"load count {k}")
        checked(int(fast["instructions"]) == (20_000_000 if gap else 2_000_000), f"work {k}")
        original = int(residual[k + ("fast",)]["beyond_l2.original_misses"])
        ref = int(residual[k + ("fast",)]["beyond_l2.timely"])
        panel[k] = {}
        for arm in ARMS if gap else ARMS[:2]:
            w, m = windows[k + (arm,)], residual[k + (arm,)]
            checked(all(fast[c] == w[c] for c in ("loads", "uops", "instructions", "cycles_nopf",
                                                  "ipc_nopf")), f"window mismatch {k} {arm}")
            checked(int(m["beyond_l2.original_misses"]) == original, f"denominator {k} {arm}")
            counts = {s: int(m["beyond_l2." + s]) for s in ("timely", "late", "miss", "other")}
            checked(sum(counts.values()) == original, f"partition {k} {arm}")
            checked(int(m["beyond_l2.other_found_in_l1"]) + int(m["beyond_l2.other_found_in_l2"])
                    == counts["other"], f"other {k} {arm}")
            # The published marginals give the net exactly, but not the intersection.
            a = counts["timely"]
            overlap_min, overlap_max = max(0, a + ref - original), min(a, ref)
            if arm == "fast":
                overlap_min = overlap_max = ref
            panel[k][arm] = {
                "workload": k[0], "offset": k[1], "arm": arm, "instructions": int(w["instructions"]),
                "loads": int(w["loads"]), "cycles_nopf": float(w["cycles_nopf"]),
                "cycles_arm": float(w["cycles_fast"]), "ipc_nopf": float(w["ipc_nopf"]),
                "ipc_arm": float(w["ipc_fast"]),
                "speedup_vs_nopf": float(w["ipc_fast"]) / float(w["ipc_nopf"]),
                "original_l2_misses": original, **counts,
                "timely_share": a / original, "late_share": counts["late"] / original,
                "net_vs_fast": a - ref, "net_share_vs_fast": (a - ref) / original,
                "gained_min_vs_fast": a - overlap_max, "gained_max_vs_fast": a - overlap_min,
                "lost_min_vs_fast": ref - overlap_max, "lost_max_vs_fast": ref - overlap_min,
            }
    return panel


def diagnostics(panel):
    names = ("m2_mechanism", "m3_lead", "m4_entropy", "m5_relation_reuse",
             "m6_trigger_rate", "m7_operand_age", "m8_translation", "m3_walker_bound")
    tables = [index(n) for n in names]
    relations = defaultdict(list)
    for row in rows("m5_top_relations"):
        if row["arm"] == "fast":
            relations[key(row)].append(row)
    out = {}
    for k, arms in panel.items():
        a = arms["fast"]
        m, lead, entropy, reuse, rates, age, tlb = (tab[k] for tab in tables[:-1])
        stall = float(m["stall"])
        value = float(m["membership.value.stall"])
        cycles = a["cycles_arm"]
        residual = int(m["targets"])
        checked(residual == a["late"] + a["miss"], f"residual {k}")
        checked(residual == sum(int(m[t + ".targets"]) for t in MECHANISMS), f"classes {k}")
        checked(lead["targets"] == m["membership.value.targets"], f"value loads {k}")
        checked(float(lead["stall"]) == value, f"value stall {k}")
        d = {
            "workload": k[0], "offset": k[1], "residual_loads": residual, "residual_stall": stall,
            "residual_over_cycles": stall / cycles, "value_over_residual": value / stall,
            "bit_vector_over_residual": float(m["value_through_bit_vector.stall"]) / stall,
            **{t + "_over_residual": float(m[t + ".stall"]) / stall for t in MECHANISMS},
            "l1d_blocked_no_mshr_over_cycles": lead["l1d_blocked_no_miss_register_share_of_cycles"],
            "l2_fills_per_kcycle": rates["fast.l2_fills_per_kilocycle"],
            "origin_loads_per_kcycle": rates["loads_at_origin_pcs_per_kilocycle"],
            "slack_p50": lead["slack_cycles.p50"], "latency_p50": lead["target_latency_cycles.p50"],
            "slack_ge_latency": lead["stall_share_slack_at_least_100pct_of_latency"],
            "pc_choice_bits": entropy["relation_bits_given_origin_pc.online"],
            "gate_prior_bits": entropy["instance_gate_bits_prior.online"],
            "gate_relation_bits": entropy["instance_gate_bits_given_relation.online"],
            "gate_history_bits": entropy["instance_gate_bits_given_relation_producer_level_last_2.online"],
            "origin_missed_l1d": entropy["residual_stall_whose_origin_missed_l1d"],
            "static_relations": reuse["static_relations_all_loads"],
            "relations_99": reuse["relations_for_99pct_of_stall"],
            "nearest_load_distance_p99": age["loads_between_nearest_producer_and_consumer.p99"],
            "path_uops_p99": age["micro_ops_on_path.p99"],
            "cross_page": tlb["target_on_other_page_than_producer"],
            "page_in_last_64_misses": tlb["target_page_among_last_64_miss_pages"],
        }
        if value:
            top = min(relations[k], key=lambda r: int(r["rank"]))
            d.update({"top_" + c: top[c] for c in ("producer_pc", "consumer_pc", "shift", "base",
                                                     "depth", "stall_share")})
        if k[0].startswith("gap_"):
            bound = tables[-1][k]
            checked(float(bound["stall"]) == value and float(bound["residual_stall_all_mechanisms"])
                    == stall, f"walker stall {k}")
            for h in (1, 2, 3):
                for name in ("any", "same_line", "fill_tap"):
                    d[f"{name}_h{h}"] = float(bound[f"{name}.hops_{h}"])
                curve = [float(bound[f"stepped.hops_{h}.distance_{i}"]) for i in DIST]
                checked(sorted(curve) == curve and max(curve) <= d[f"any_h{h}"], f"step bound {k}")
                d.update({f"step_h{h}_d{i}": v for i, v in zip(DIST, curve)})
            checked(0 <= d["any_h1"] <= d["any_h2"] <= d["any_h3"] <= 1, f"depth {k}")
            for name in ("stepped", "same_line"):
                d[name + "_fanout_p99"] = bound[f"targets_per_start.{name}.p99"]
            everything = float(bound["share_of_all_residual_stall.any.hops_3"])
            checked(isclose(d["any_h3"] * value / stall, everything, rel_tol=2e-5), f"identity {k}")
            d.update({
                "bound_over_all_residual": everything,
                "non_value_over_cycles": (stall - value) / cycles,
                "value_not_reached_over_cycles": (1 - d["any_h3"]) * value / cycles,
                "outside_bound_over_cycles": (1 - everything) * stall / cycles,
            })
        out[k] = d
    return out


def csv_text(data):
    fp = io.StringIO()
    cols = list(dict.fromkeys(c for row in data for c in row))
    writer = csv.DictWriter(fp, fieldnames=cols, lineterminator="\n")
    writer.writeheader()
    for row in data:
        writer.writerow({c: f"{v:.9g}" if isinstance(v, float) else v for c, v in row.items()})
    return fp.getvalue()


def table(header, data):
    lines = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    for row in data:
        checked(len(row) == len(header), str(row))
        lines.append("| " + " | ".join(map(str, row)) + " |")
    return "\n".join(lines)


def pct(value):
    return "—" if value == "" else f"{float(value):.1%}"


def label(k):
    if k[0].startswith("micro_"):
        return k[0][6:]
    _, algo, graph = k[0].split("_")
    return f"{algo.upper()} {graph[0].upper()} +{k[1] // 1_000_000}M"


def report(p, d):
    gap = [k for k in p if k[0].startswith("gap_")]
    micro = [k for k in p if k[0].startswith("micro_")]
    fg = [p[k]["fast"] for k in gap]
    dg = [d[k] for k in gap]

    def total(field):
        return sum(a[field] for a in fg)

    def series(field):
        return [float(r[field]) for r in dg]

    def span(field):
        return f"{min(series(field)):.1%}–{max(series(field)):.1%}"

    winners = {k: max(p[k], key=lambda arm: p[k][arm]["ipc_arm"]) for k in gap}
    wins = Counter(winners.values())
    geo = {arm: geometric_mean(p[k][arm]["speedup_vs_nopf"] for k in gap) for arm in ARMS}
    hdr = ("窗口", "NoPF", "Stride", "Fast", "BOP", "AMPM", "最高 IPC")
    ipc = table(hdr, [[label(k), f'{p[k]["fast"]["ipc_nopf"]:.4f}',
                       *(f'{p[k][arm]["ipc_arm"]:.4f}' for arm in ARMS), winners[k]] for k in gap])
    outcomes = table(("窗口", "原始 miss", "及时", "晚到", "再 miss", "其他", "残余停顿 / 周期"),
                     [[label(k), *(f'{r[col]:,}' for col in ("original_l2_misses", "timely", "late",
                                                               "miss", "other")),
                       pct(d[k]["residual_over_cycles"])] for k in gap + micro for r in [p[k]["fast"]]])
    reach = table(("窗口", "步进 8 / 16 / 64", "同线", "填充", "联合 1 / 2 / 3 跳", "联合 3 跳 / 全部残余",
                   "步进 / 同线 p99"),
                  [[label(k), " / ".join(pct(r[f"step_h3_d{i}"]) for i in (8, 16, 64)),
                    pct(r["same_line_h3"]), pct(r["fill_tap_h3"]),
                    " / ".join(pct(r[f"any_h{i}"]) for i in (1, 2, 3)),
                    pct(r["bound_over_all_residual"]), f'{r["stepped_fanout_p99"]} / {r["same_line_fanout_p99"]}']
                   for k, r in zip(gap, dg)])
    costs = table(("窗口", "值依赖", "最强 PC 对", "占值依赖", "间隔 / 延迟", "跨页", "MSHR 阻塞",
                   "未拟合 / 拟合但未及时触达"),
                  [[label(k), pct(r["value_over_residual"]),
                    r["top_producer_pc"] + " → " + r["top_consumer_pc"], pct(r["top_stall_share"]),
                    f'{float(r["slack_p50"]):.0f} / {float(r["latency_p50"]):.0f}',
                    pct(r["cross_page"]), pct(r["l1d_blocked_no_mshr_over_cycles"]),
                    f'{r["non_value_over_cycles"]:.2%} / {r["value_not_reached_over_cycles"]:.2%}']
                   for k, r in zip(gap, dg)])
    probes = table(("程序", "NoPF IPC", "Stride IPC", "Fast IPC", "值依赖", "无解释",
                    "间隔 / 延迟", "MSHR 阻塞"),
                   [[label(k), f'{p[k]["fast"]["ipc_nopf"]:.5f}',
                     *(f'{p[k][arm]["ipc_arm"]:.5f}' for arm in ARMS[:2]),
                     pct(r["value_over_residual"]), pct(r["none_over_residual"]),
                     f'{float(r["slack_p50"]):.0f} / {float(r["latency_p50"]):.0f}' if r["slack_p50"] else "—",
                     pct(r["l1d_blocked_no_mshr_over_cycles"])] for k in micro for r in [d[k]]])
    diff_bits = median(float(r["gate_relation_bits"]) - float(r["gate_history_bits"]) for r in dg)
    return f"""# 哪些访问值得提前启动

**这是既有 gem5 M1–M8 数据的复核。** 表中 IPC 是已经在 gem5 运行的 conventional 配置。遍历覆盖来自开环推算。这里没有新的 M9 闭环结果、ML 训练或线上加速比。

[逐配置计数](evidence_conventional.csv) · [逐窗口诊断](evidence_windows.csv) · [原始测量说明](../FINDINGS.md) · [复现脚本](../../analysis/traversal_evidence.py)

## 最值得验证的三件事

1. **给根地址争取时间。** 在 [16 个 GAP 窗口](../tables/m3_lead.csv)中，{sum(x <= 9 for x in series("slack_p50"))} 个窗口的生产者数据返回到消费者发射的中位间隔不超过 9 周期。能算出地址不代表来得及取回数据。
2. **分开测距离、深度和宽度。** [开环表](../tables/m3_walker_bound.csv)显示，PR K 的步进分支受距离限制，CC 主要从第二跳获益，BFS K 后窗依赖提前看见填充行。三者的瓶颈不同。填充与步进能触达同一目标，单独的覆盖率不能相加。
3. **先排除简单解释。** [M2](../tables/m2_mechanism.csv) 中 BFS K 后窗约 {d[("gap_bfs_kron20", 30000000)]["bit_vector_over_residual"]:.1%} 的残余停顿来自位图寻址，只测左移会漏掉。PR K 首窗约 {d[("gap_pr_kron20", 0)]["same_pc_delta_over_residual"]:.1%} 的残余停顿符合重复步长。优先比较位图变换和有资源限制的步进控制，再判断哪些选择需要学习。

## 实验范围及实际收集的数据

[配置和窗口](../../sim/README.md)使用 x86 O3 单核、经典缓存、SE 模式。[GAP](../FINDINGS.md) 的 K 为 kron20，U 为 urand20，均为 2²⁰ 个顶点、平均度 16。BC、BFS、CC、PR、SSSP 分别是介数中心性、广度优先搜索、连通分量、PageRank 和单源最短路径。窗口偏移相对 kernel 标记，每窗预热 5M、测量 20M 条指令。另有 5 个结构已知的 2M 指令微基准。GAP 在每窗只计一次，共 {total("loads"):,} 条已提交 load。

[捕获定义](../../DATA_COLLECTION.md)中，NoPF 的 S1–S3 含已提交微操作、操作类别、部分整数寄存器、load/store 地址和数据。各配置的 S4 包含 load 的取指、重命名、发射、返回、ROB 队首及提交时间。S6 包含各级 cache 事件，省略普通 L1D 命中。S8 包含 L2 填充行的到达时间和内容。这些是捕获文件的字段，本报告只读取导出的 CSV。既有测量没有 S5 错路访问、S7 完整请求生命周期、S9 DTLB miss 和 S10 逐事件占用，也未对 S8 的每个字段做 M4 判别。

[逐窗校验](../tables/validation_windows.csv)确认所有配置的已提交 load 地址一致。四个 BFS 窗口和 SSSP 首窗存在跨配置的值差异，已有分析指向读取时钟。不要直接把 NoPF 的值当成另一配置在该时刻可见的输入。[微基准校验](../tables/validation.csv)与 [SPP 上限校验](../tables/validation_spp_bound.csv)只验证原有构建。

## 各 conventional 配置 IPC

[原表](../tables/windows.csv)中的 ipc_fast 和 cycles_fast 指本行 arm。Fast 为 L1D stride 加 L2 有界 SPPv2，BOP 和 AMPM 分别用 best offset 和 access map 替换 L2 算法。下表按窗口等权，对比相同工作量。最后一列是事后观察，不能选择它作为可部署的逐窗策略。

{ipc}

| 统计量 | Stride | Fast | BOP | AMPM |
|---|---:|---:|---:|---:|
| 相对 NoPF 的 IPC 几何平均比 | {" | ".join(f"{geo[a]:.4f}×" for a in ARMS)} |
| 最高 IPC 的窗口数 | {" | ".join(str(wins[a]) for a in ARMS)} |

Fast 在 {wins["fast"]}/{len(gap)} 窗最高。评估增量时保留 Fast 作为固定对照，同时单列其他配置。同一 kernel 的不同窗口复用二进制及相近输入，这些差异不能给出跨程序泛化结论。

## Fast 对原始 L2 miss 的处理

[原表](../tables/m1_residual.csv)按 NoPF 的动态 load 行号对齐。[旧版 fast_outcome(…, 2)](../../analysis/np_join.py)把 L1D 预取首次命中且未晚到、无更深 miss 的 load 算作及时。仅在 L2 首次命中的 load 可能归入“其他”。晚到由 demand miss 之后同一行的下一次预取填充推定。评估新 L2 单元时，要另报包含 L2 首次命中的口径，并对双方重算。残余为晚到加再 miss，停顿是这些 load 在 ROB 队首等数据的周期和。

{outcomes}

GAP 合计 {total("original_l2_misses"):,} 次原始 miss。其中及时 {total("timely"):,}（{total("timely")/total("original_l2_misses"):.2%}），晚到 {total("late"):,}（{total("late")/total("original_l2_misses"):.2%}），再 miss {total("miss"):,}，其他 {total("other"):,}。[逐配置 CSV](evidence_conventional.csv) 还给出旧口径的净差和集合边界。若某臂及时数为 A，Fast 及时数为 B，原始 miss 数为 N，净差是 A − B，共同及时数介于 max(0, A+B−N) 与 min(A,B)。用 A 或 B 减去交集即可得到 gained 或 lost 的范围。**区间端点并非实测 gained、lost**，精确拆分需要逐 load 结果。

## 开环能提前到什么程度

[M3 walker](../../analysis/np_walker.py)使用 Fast 的发射节奏、NoPF 的单次取数延迟和离线已知的依赖关系。步进距离是同一 PC 的动态实例数。步进根从同一 PC 的历史步长外推，同线从已读入行的其他字段出发，填充从先行到达 L2 的行出发。列中距离 D 表示允许 1 到 D 中任一距离，不能当作固定 D 的硬件测量。步进、同线、填充均允许最多三跳。填充包括所有 L2 数据填充，范围大于只看预取行。联合列依次允许一、二、三跳。除“全部残余”外，百分比均以值依赖的残余停顿为分母。

{reach}

[原表](../tables/m3_walker_bound.csv)的 p99 是按离线根分组后，对应的目标 load 数，并未按唯一 cache line 去重。它不能直接决定单周期发射宽度。估算假设字段选对、无端口或带宽竞争，忽略推理、翻译、排队和污染，也没有执行提速后的反馈。

- **PR** 在 K 首窗，步进上限从 16 提高至 64，三跳触达从 {pct(d[("gap_pr_kron20", 0)]["step_h3_d16"])} 升至 {pct(d[("gap_pr_kron20", 0)]["step_h3_d64"])}。真实系统须验证较大距离会不会提前驱逐目标。
- **CC** 在 K 后窗，联合一跳 {pct(d[("gap_cc_kron20", 40000000)]["any_h1"])}，二跳 {pct(d[("gap_cc_kron20", 40000000)]["any_h2"])}。应分别测第二跳等待和补发，核对前一跳返回后还剩多少时间。
- **BFS** 在 U 首窗，联合二跳 {pct(d[("gap_bfs_urand20", 0)]["any_h2"])}，第三跳仍有空间。同一输入后窗只看填充行已接近全部值依赖停顿。等宽展开会掩盖 phase 的差别。
- **BC、SSSP** 的[主导 PC 对](../tables/m5_top_relations.csv)都随窗口改变。SSSP 步进 8 的三跳上界从 {pct(d[("gap_sssp_kron20", 0)]["step_h3_d8"])} 降至 {pct(d[("gap_sssp_kron20", 300000000)]["step_h3_d8"])}。相同 kernel 名无法决定最优距离。

## 哪些访问留在上界之外

“值依赖”占全部残余停顿，使用 [M2 的 membership.value](../tables/m2_mechanism.csv)，允许与 stride 等重叠。最强单条关系的 PC 对及其占比来自 [M5](../tables/m5_top_relations.csv)。该占比和[跨页](../tables/m8_translation.csv)均以值依赖停顿为分母。[间隔与延迟](../tables/m3_lead.csv)分别为生产者返回至消费者发射、消费者发射至返回的中位周期。MSHR 阻塞是已有的 L1D 无空闲 miss 寄存器时的阻塞周期占比。最后两项是未被既定值关系拟合的停顿，以及拟合后仍在三跳联合上界之外的停顿，均除以 Fast 总周期。表内数值经过四舍五入，精确到输入表的数值见[逐窗 CSV](evidence_windows.csv)。

{costs}

[分解结果](evidence_windows.csv)区分了两类问题。PR K 首窗的三跳联合上界触达 {pct(d[("gap_pr_kron20", 0)]["any_h3"])} 的值依赖停顿，却只触达全部残余停顿的 {pct(d[("gap_pr_kron20", 0)]["bound_over_all_residual"])}。BFS K 后窗的损失更多来自地址能解释但无法足够早地触达。汇总表无法再区分根地址断流、字段被写入、缺少先行填充或链路时间不够，需要逐目标重放。上界内的请求也可能在真实机器上失败。这些停顿都不能直接换算成可获得的 IPC。

## 从数据决定输入

| 可观测信息 | 能解决的问题 | 还需验证的限制 |
|---|---|---|
| PC 及短地址历史 | [M4](../tables/m4_entropy.csv) 在已知值依赖目标中，仅给起点 PC 时，选择关系的窗口中位编码长度为 {median(series("pc_choice_bits")):.3f} bit。连续步长可预取将来的根行 | 该统计以目标存在为条件，无法判定这次是否该发射。PC 可能随重新编译改变 |
| 指令语义与跨 PC 数据流 | [M5](../tables/m5_top_relations.csv) 里 CC 的 0x4047ac → 0x4047cb → 0x40415d 提供链式依赖线索。区分索引、指针和位图能缩小变换范围 | [离线切片](../../analysis/np_slice.cc)最多保留四个生产者、深度 24。相同 PC 对可有不同基址，静态串联也不保证是同一次动态链 |
| 已返回的动态值与已到达的行 | PR 的主导关系在这次二进制里为 0x82bc50 + 4 × value。BFS 中位图的 64 位字偏移为 8 × (value >> 6) | [关系拟合](../../analysis/np_relations.py)用整窗数据，在线必须重新确认基址及字段宽度。行未到达时不可见，写入后需重新验证 |
| 近期已结算反馈 | [M4](../tables/m4_entropy.csv) 的逐实例问题加入生产者服务层级和过去两次结果后，相对单用关系，窗口内编码长度降幅的中位数仅 {diff_bits:.3f} bit | 原统计按 load 顺序评分，未证明反馈在预测时已经结算。还须用时间戳、有限表和延迟更新重测 |
| 端口与翻译压力 | [M6](../tables/m6_trigger_rate.csv) 起点 PC 的 load 速率为每千周期 {min(series("origin_loads_per_kcycle")):.1f}–{max(series("origin_loads_per_kcycle")):.1f}，L2 数据填充为 {min(series("l2_fills_per_kcycle")):.1f}–{max(series("l2_fills_per_kcycle")):.1f}。可据此设置吞吐实验 | [M8](../tables/m8_translation.csv) 跨页占 {span("cross_page")}，这只是地址分布，不能给出 TLB miss 率、page walk 延迟或排队时间 |

[M5](../tables/m5_relation_reuse.csv)中，覆盖 99% 值依赖停顿只需 {min(series("relations_99")):.0f}–{max(series("relations_99")):.0f} 条关系，但所有 load 竞争的静态关系有 {min(series("static_relations")):.0f}–{max(series("static_relations")):.0f} 条。[M7](../tables/m7_operand_age.csv) 最近生产者至消费者相隔 load 数的逐窗 p99 最大为 {max(series("nearest_load_distance_p99")):g}，路径微操作数 p99 最大为 {max(series("path_uops_p99")):g}。p99 不能保证没有更长的尾部。

## 微基准的反例

[微基准代码](../../workloads/micro/)与[对应诊断](evidence_windows.csv)中，“无解释”为按顺序排除重复步长、值依赖、近期页面和重复转移后剩余的停顿占比。

{probes}

- [list](../../workloads/micro/list.c) 的下一指针确实给出目标，但没有领先时间。缺少可早取的根时，单纯扩大网络很难改变这个约束。
- [tree](../../workloads/micro/tree.c) 有左右两个指针，选择依赖查询键与节点键的比较。重放时应区分比较结果是否已可见，不能泄漏真实分支方向。
- [hash](../../workloads/micro/hash.c) 的桶地址来自计算出的键和混合函数，链中指针则可跟随。这两段要分别计分。
- [csr](../../workloads/micro/csr.c) 中索引数组可提前读，后续 gather 需要刚取回的值。[stride](../../workloads/micro/stride.c) 没有值依赖，作为额外取数和晚到风险的对照。

## 下一次实验要回答的学习问题

- **输入**只用决策时刻前真正到达的 PC、步长历史、依赖标签、已确认关系、已返回字段、已结算结果和可见压力。全窗拟合和未来 load 仅用于离线诊断与构造标签。预测路径不接触 conventional 内部候选。
- **标签**在固定预测时域内，以执行计划的时刻为起点，列出窗口内首次使用且仍需预取的不同 cache line、最迟发射时刻及其停顿权重。按同一动态 load 分别记录相对 Fast 和相对 Fast 加表设计的增量。记录无收益、重复、迟到和丢失的及时命中。截止时刻只能借助回放估计，真实争用需闭环核对。
- **待比较的输出**为去重后的多地址集合，以及可执行的根、距离、字段、关系、深度、宽度和停止条件。先测各自可表达的目标上限，再与固定策略、逐关系计数器和可见压力启发式做同成本对照。若主要损失来自不可见的数据或翻译排队，先修正触发和资源分配。
- **泛化**至少分离时间窗口、图输入和整类 kernel。相同二进制的跨窗口测试不能证明适用于新 PC。每个配置同时检查 IPC、及时 gains/losses、DRAM、MSHR、翻译和存储/延迟开销。

## 复现

在 gem5_neural_prefetch 目录运行 `python3 analysis/traversal_evidence.py --check` 可核对三份输出。去掉 `--check` 重新生成。脚本读取 [measurement/tables](../tables/) 的原始 conventional 行，核对窗口、load 数、计数分区及开环分母。原始浮点数只保留约六位有效数字，推导比率的可信精度受输入限制。
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="verify the checked-in files without writing")
    args = ap.parse_args()
    p = conventional()
    d = diagnostics(p)
    outputs = {
        "evidence_conventional.csv": csv_text([r for group in p.values() for r in group.values()]),
        "evidence_windows.csv": csv_text(list(d.values())),
        "evidence.md": report(p, d),
    }
    if not args.check:
        OUT.mkdir(exist_ok=True, parents=True)
    for filename, contents in outputs.items():
        path = OUT / filename
        if args.check:
            checked(path.read_bytes() == contents.encode("utf-8"), f"stale output {path}")
        else:
            path.write_bytes(contents.encode("utf-8"))
    print(f"Validated {len(p)} windows, {sum(len(a) for a in p.values())} prefetch arms and all outputs.")


if __name__ == "__main__":
    main()
