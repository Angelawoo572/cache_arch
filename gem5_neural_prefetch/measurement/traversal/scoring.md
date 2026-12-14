# M9 配对评分

[评分器](../../analysis/traversal_score.py)只读取 gem5 capture，按同一窗口内的已提交 load 序号配对。这里说明判定方法和复现步骤。合成测试与实测检查分开，实测进度见[入口](README.md)。

## 复现

在 Sacramento 的 `gem5_neural_prefetch/` 下执行。完整矩阵用 [traversal_matrix.py](../../sim/traversal_matrix.py) 的 `score`，先完成验证。下面单独展示已验证窗口的评分方式。

```sh
source sim/env.sh
nice -n 19 python analysis/traversal_score.py \
    --only gap_bfs_kron20__o30000000 \
    --fast m9_fast_d64_h2_w4_b2 \
    --arms fast,stride,bop,ampm,m9_all_d64_h2_w4_b2,m9_step_d64_h1_w4_b2 \
    --out measurement/traversal/bfs_kron20_late_b2
```

- `--out` 必须是新目录。`--only` 按工作负载及窗口名的前缀匹配。省略后会要求 [注册表](../../sim/workloads.json) 的全部窗口都有指定配置。微基准只保留了 nopf、fast、stride 三种原始配置。
- `nopf` 和 `--fast` 自动加入。每次选一个预算，`b0` 表示不设共享发射上限。有上限时指定同预算的 `m9_fast_...`。不设上限时也可用原始 `--fast fast`。不同预算的 M9 配对会报错。原始 conventional 仍能并列展示，无上限配置不能算作有上限的对照。
- 读取已有 `capture/edges.u64le`。若缺失，使用 `raw/tools/np_slice` 将临时切片写入新输出目录，随后清除。不改原始 capture。`--skip-mechanisms` 可跳过切片和依赖分析。
- 按 [原计划](../../sim/run_matrix.sh) 检查 GAP 5M 预热、20M 测量和 micro 0.5M 预热、2M 测量。逐对核对二进制路径、参数、checkpoint、核心、时钟和 cache 配置、微操作数、load 数和每条 load 的物理地址。两边均有单独地址哈希时还核对 PC、虚拟地址和大小。时钟读取可能使值不同，另记 `same_value_hash`。旧哈希无法拆分时留空。单独执行评分不替代矩阵的构建与输入校验、V2、V4 和 V5。

## 如何读表

**windows.csv** 每个窗口和配置各一行。后缀 `_vs_fast` 指向本次 `reference`。令 O 为 NoPF 中拥有 L2 demand miss 事件的已提交 load 集合，F 和 A 为参考配置和被测配置在 O 上及时首次使用的集合。先跨配置用 load 序号配对，单次运行中的 S4 与 S6 用该次运行的动态序号关联。

| 列 | 判定 |
|---|---|
| timely | L1D 或 L2 有首次使用预取行的 demand hit，且本 load 没有 L1D/L2 晚到合并，也没有 L2 或更深层 miss。分行访问仍按一条 load 判定 |
| late | 按 [S6 原判定](../../analysis/np_join.py)，L1D 或 L2 的 demand miss 之后同层、同行的下一次 fill 回答的是预取。优先于 miss 和 timely |
| miss / other | 排除 late 后，L2 或更深处再次 miss 归入 miss。其余没有首次使用证据的归入 other，包含此前已被使用过的行 |
| gained / lost / net | A 去掉 F 的数量、F 去掉 A 的数量、前者减去后者。对应 `_share` 分母都是 O 的大小。允许负净值 |
| reference_residual / residual_now | 各自的 late 加 miss。`residual_persistent` 在两边都属于残余，`residual_new` 只在被测配置属于残余 |
| residual_coverage | 参考残余中转为及时首次使用的比例。`gained_from_other` 另列，防止把首次使用者变换当作消除原有 miss |
| late_share / late_share_of_prefetch_uses | 前者除以 O 的大小，后者除以 late 加 timely。两项都以 load 为单位，不等于发出请求中的晚到比例 |
| legacy_* | 保留 [M1](../tables/m1_residual.csv) 的 `fast_outcome(arm, 2)` 口径，仅 L1D 预取首次命中计 timely。L2 首次命中在旧口径下归 other。两种定义不改变 late 和 miss |
| cycles / ipc | S4 所在 capture 的起止 tick 差除以核心周期，IPC 为精确提交指令数除以该周期数。比值大于 1 表示该窗口 IPC 提高 |
| matched_controls / best_matched_control | 本次传入且预算相同的 conventional 对照和其中实测 IPC 最高者。它是事后上界，不能作为可部署的选型。相同发射上限不保证 DRAM 流量相同 |
| dram_read_bursts / dram_bytes | DRAM 设备上实际读 burst 及读写字节之和。控制器收到的请求数另列，不用它替代 DRAM 读数。比较 `dram_bytes_ratio_vs_fast` 时同时查看 IPC |
| *_mshr_blocked_cycles / controller_* / dtb_* | 各级因 MSHR 耗尽而受阻的周期、控制器平均队列与重试、整个 dTLB 的统计。整体翻译量与遍历单元自身的翻译应分开报告 |
| *_pfIssued / *_pfUseful / *_pfUnused | gem5 本身各层预取器计数。它们与已提交 load 的首次使用定义不同。有限窗口末尾的未决请求不能直接计入浪费 |
| m9.* | 原样保留 `m5out/m9.json` 中的窗口计数，包括额外的发射和压力观测。原有 conventional 缺少相应日志时留空 |

gem5 原生计数读取最后一个 stats dump。根据 [run.py](../../sim/configs/run.py)，它在约 2,000 条额外指令后结束，`stats_instructions` 提供实际分母。这些计数与严格对齐的 IPC 窗口有边界差。分母为零、未报告或非有限值留空。不要用零填补缺失计数，也不要把 gem5 的 `pfLate` 当成需求合并。

**mechanisms.csv** 的 `partition` 复用 [M2](../../analysis/np_measure.py) 的优先级。关系由 NoPF 的依赖切片及重复基址拟合，深链用参考配置的长延迟判定，所有对比共用分类。时间重复使用前后两条完整虚拟行号，避免截断高位。`value_cross_pc` 对照直接生产者，`value_origin_cross_pc` 对照最早的同值来源。`overlap` 标记值依赖、跨 PC、跨页、位图、没有精确值关系等，可重叠，不能相加。`residual_stall` 是各配置剩余目标阻塞 ROB 队首的周期，不等同于可节省的执行时间。

**sites.csv** 列出每个配置按当前残余停顿排序的前 16 组访问。按消费 PC 和拟合的生产 PC、移位、基址、依赖微操作深度分组，未拟合的只按消费 PC 分组。用 `lost_to_residual` 定位原本及时而现在晚到或未命中的访问。`detected` 表明日志中是否有该离线关系键。跨页、连续步长和已知页的统计可重叠。对有有效时间的值依赖，slack 取当前消费者发射减最早同值来源返回，`stall_slack_below_latency` 统计这个间隔短于该次 load 延迟的停顿。这是归因线索，不能据此断言预取必然失败，也不能把离线拟合关系送给在线预测器。

**relations.csv** 逐条核对 [M5 原始 fast 的高停顿关系](../tables/m5_top_relations.csv) 与 `m5out/m9_relations.csv`。按两端 PC、移位和模 2⁶⁴ 的基址匹配，另列在线字段宽度。在线集合包含测量开始时仍有效或窗口中确认过的关系。`m5_top_stall_share_matched` 是这些键命中的原始 fast 值依赖残余停顿份额。它不说明每次调用时已经有表项，也不说明及时发出，未列入 M5 前排的在线键也不能判作误报。没有 M5 对应行或没有日志时不生成该对比。

[定向测试](../../analysis/test_traversal_score.py) 可用 `python analysis/test_traversal_score.py -v` 运行。它构造短小的 gzip 流，检查 M1 与 M9 语义、晚到、负净值、空分母、跨配置地址不一致、混合预算、拟合关系、逐站点归因及文件保护。
