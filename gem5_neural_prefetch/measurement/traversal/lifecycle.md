# 从 S7 追查残余访问

[诊断脚本](../../analysis/traversal_lifecycle.py)对每条残余 load 回答一个问题。它首次发射前，遍历单元 BTU 最近一次对同一物理行记录了什么事件？[合成测试](../../analysis/test_traversal_lifecycle.py)覆盖时序、分块、异常输入与配对评分。实测进度见[入口](README.md)。

## 运行

从 Sacramento 的 `gem5_neural_prefetch` 目录运行。需要同一窗口的 NoPF 和开启 S7 的 M9 捕获。

```bash
source sim/env.sh
python -Werror analysis/test_traversal_lifecycle.py -v
nice -n 19 python analysis/traversal_lifecycle.py \
  --runs raw/m9/pcid_v1/runs --window gap_bc_kron20__o0 \
  --arm m9_all_d64_h2_w4_b0 --lookback 1024 \
  --out measurement/traversal/bc_kron20_start_lifecycle.csv
```

`--out` 接受新 CSV，已有文件受保护。每次分析一个窗口和配置。比较不同预算或起点时，保持观察长度一致，并与[同预算评分表](scoring.md)一起看。脚本复用配对检查，逐块核对 S7 索引、gzip 长度、时间单调性、总行数和 BTU 发射数。S4/S6 仍需按窗口读取。S7 每个 gzip 块最多 32768 条，跨块只保留残余物理行的最新事件，内存随残余访问数增长，无需一次载入完整 S7。

## 分母和时间

- 分母沿用 [M9 评分](../../analysis/traversal_score.py)的 `residual_now`。同一已提交 load 在 NoPF 有 L2 miss，并且在当前配置晚到或再次 miss。包含本次新增的残余和一直未覆盖的残余。只统计当前配置中的访问时序。
- 连接 [S4](../../DATA_COLLECTION.md) 的 `paddr >> 6` 与 [S7](../../sim/np_ext/np_m9.cc) 的物理行号，过滤到 unit 16 且行号最高位标明物理地址的事件。截点是 load 在核心的 `t_issue`，早于它到达 L2 的时间。只保留严格早于截点的记录。同 tick 的多个历史事件取最后写入的那一条。截点同 tick 的记录全部排除，避免把当前需求导致的合并当成先行证据。
- 默认回看 1024 个周期，等于[当前 BTU](../../sim/np_ext/m9_engine.hh)任务期限。恰好 1024 周期仍计入。期限从任务启动计，回看长度从需求发射倒推，两者不能互相替代。可用 `--lookback` 检查时间范围敏感性。

## 读表

每一行是一类互斥的历史证据。`residual_loads` 和 `stall_cycles` 分别统计数量与这些 load 在 ROB 队首等数据的周期。两者各自的占比为 `load_share`、`stall_share`。另外拆分 late 与 miss 的数量和停顿。`age_p50_cycles` 和 `age_p90_cycles` 是历史事件到发射的时间差，按 load 计分位数。分母为零或时间不可用时留空。四个日志审计量 `s7_rows`、`physical_btu_rows`、`virtual_btu_rows`、`btu_issues` 在各行重复，不能相加。

| S7 stage / why | 最近可见证据 |
|---|---|
| 2 / 1 | 探测时行已在缓存 |
| 2 / 2 | 在途或写回冲突，现有编码无法进一步区分 |
| 2 / 3 | BTU 已有同一行排队，重复请求被丢弃 |
| 2 / 4 | BTU 发射队列已满。尚未完成翻译时的调度失败只有虚拟地址，本表不据此归因 |
| 2 / 8 | 从队列取出时已经过期 |
| 3、4、5 | 最近分别为入队、交付发射、填充 |
| 6 / 1、6 / 2 | 较早访问已首次使用，或较早需求已经晚到合并 |
| 7 | 未用即驱逐 |
| 8 / 0、8 / 3 | 跟踪记录被替换或窗口结束时未决、结束时仍在队列。结束事件通常晚于所有可评估发射 |
| 9 / 1、9 / 2、9 / 3 | 窗口开始时已有在途、已填充、已排队请求。年龄只能从窗口边界算起 |
| 10 / 1、10 / 2 | 发射后取消、非需求访问消耗预取标记或命中时标记已消失 |
| `older_than_lookback` | 有更早的物理行匹配，超出观察区间 |
| `no_prior_physical_match` | 到发射前没有符合条件的物理行事件 |
| `issue_outside_capture` | 发射时刻缺失或在测量窗口外 |

**归因边界**　同一物理行可能有多次独立请求。较新的 duplicate 可以遮住仍在途的旧请求，较早的使用也可能属于另一轮访问。这里没有证明哪个请求造成了停顿，更不能把停顿直接换算成可回收周期。跨行 load 只用 S4 的起始行。尚未完成翻译、翻译失败、尚未产生物理事件的调度和被抑制的触发均可能没有匹配。未写入 S7 的预热历史，以及在发射同 tick 或之后才可见的事件也无法归入先行证据。应把无匹配与翻译故障、触发丢弃、关系检测、队列压力及实际的保留和丢失及时命中数交叉核对，再决定需要增加哪些观测。
