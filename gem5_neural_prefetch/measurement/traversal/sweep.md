# M9 闭环实验设计与复现

**状态**　[调度脚本](../../sim/traversal_matrix.py) 和 [合成测试](../../sim/tests/test_traversal_matrix.py) 可以在本地检查。下表是预定任务数和资源估算，实测进度及结果见[入口](README.md)。既有 [M1–M8 结果](../FINDINGS.md) 中的 M3 是开放环上界，不能代替这次比较。

## 固定工作量和对照组

沿用 [workloads.json](../../sim/workloads.json) 中的 checkpoint 和 [既有窗口长度](../../sim/run_matrix.sh)。每个 GAP 程序与图输入组合各取两个窗口，合计 16 个窗口，每次预热 5M 条、测量 20M 条 committed instructions。另测 list、tree、hash、CSR，各预热 0.5M 条、测量 2M 条。smoke 额外包含 stride 负对照。各窗口独立报告，避免把 micro 和 GAP 的时间或百分比直接平均。

每个发行预算 B 都运行同一条 L1D Stride + L2 SPP 路径的受限对照 `m9_fast_d64_h2_w4_bB`。B 是每个对齐的 16 周期内所有路径合计允许向 cache 交付的请求数，0 代表无额外限额。统一比较同一窗口、同一 B 的增益和损失。旧 `nopf` 定义原始 miss 集合，旧 `fast`、`stride` 以及 GAP 的 `bop`、`ampm` 另列为参考。旧数据没有等额限流。检查 B=0 的新旧 fast 的 IPC、流量、及时命中与统计差异，再解释有限预算下的结果。相同额度仍可能对应不同 DRAM 流量，需同时列出实际带宽开销。对等流量的结论只在观测的流量范围重叠时报告。

| 对照 | 解释 |
|---|---|
| `step` 且 H=1 | 提前推一个步进根，再沿一条关系取目标。作为 one-link indirect 基线，独立于会触发 gem5 错误的 stock IMP |
| `step` 且 H=2 | 单独测步进根能否从第二跳获益 |
| `line` | 只读 demand 打开的同一行的其他字段 |
| `fill` | 只从符合类型条件的 L2 到达行启动，不消费常规预取器候选 |
| `return` | 生产者值返回后才出发，量化没有提前量的代价 |
| `all` | 合用 step、line、fill 三种提前启动 |
| `plus` | 在 all 的基础上加入 return，比较该路径的边际收益 |

## 参数与实验量

[参数定义及枚举](../../sim/traversal_matrix.py) 以 D=64 个同 PC 实例、H=2 条关系、W=4 个字段或并行分支、B=2 为固定参照点。D 只改变步进根。W 限制单个启动展开的宽度，实际可用的字段、匹配关系和空闲槽位均可能更少。采用 [M3 的 1 至 64 档位](../FINDINGS.md#5-how-early-the-address-can-be-known-m3)，增加 128 检查是否因执行加速或多跳导致原先的提前量不够。默认不根据评测窗口反选最优配置。

| profile | 覆盖 | 带捕获 | 另跑 V2 |
|---|---|---:|---:|
| smoke | stride 和 CSR 各跑 matched fast 与 all | 4 | 4 |
| anchor | 20 个窗口各跑上表 7 个设计和 matched fast | 160 | 32 |
| sweep | 20 个窗口各跑 56 个设置，含 anchor | 1,120 | 32 |
| grid | 20 个窗口各跑 650 个设置，含 sweep | 13,000 | 32 |

sweep 预先固定以下比较，可通过 `plan --profile sweep --list` 查看逐项清单。

- all 逐一改变 D∈{1,2,4,8,16,32,64,128}、H∈{1,2,3}、W∈{1,2,4,8,16}、B∈{1,2,4,8,0}，其他参数保持参照值。去重后有 18 个设置。
- all 补充 D∈{8,64} × H∈{1,3} × W∈{1,8} × B∈{1,4}，共 16 个设置，检查短距离和长距离在不同并发、带宽下的交互。
- one-link indirect 在 B=2 下扫全部 D，在 D=64 下扫全部 B，去重后 12 个设置。另有 5 个 matched fast 和 5 个单独或附加触发的设置。
- grid 额外提供 all 全因子 8×3×5×5，另含 one-link 的 D×B、matched fast 和启动消融。其存储规模应先依据 smoke 结果评估。

按[既有运行速率](../../sim/README.md#cost)每个 GAP 窗口 10–25 分钟、micro 暂按十分之一估算，sweep 约需 153.6–384 CPU 小时，14 路完美并行时约 11–27.4 小时。新增模拟开销、共享服务器负载、验证与评分会增加耗时。plan 用每组带捕获运行 2 GiB 的**预留假设**提示容量，实际 S7、S10 体积需看 smoke，不能据此声称测得存储或运行速度。

## 运行与恢复

在 Sacramento 的 `/home/qianruw/cache/gem5_neural_prefetch` 中执行，先确认旧 checkpoints、捕获、编译工具和可用内存都在。plan 只读，也可在本地用 Python 3.11+ 检查。score 会先执行同范围的 validate，输出目录名必须是新的。

```bash
source sim/env.sh
bash sim/build_gem5.sh 12
python sim/traversal_matrix.py plan --profile smoke --list
python sim/traversal_matrix.py run --profile smoke -j 2
python sim/traversal_matrix.py score --profile smoke --report smoke01
python sim/traversal_matrix.py plan --profile sweep -j 14
```

在 smoke 通过并确认资源可用后，先跑少量窗口，继续执行相同的 run 命令会跳过已经完成且指纹相符的项目。下面是按阶段执行的命令。根据实际资源选择并发度和单批规模。

```bash
python sim/traversal_matrix.py run --profile anchor --only gap_pr_kron20__o0 --limit 8 -j 4
python sim/traversal_matrix.py validate --profile anchor --only gap_pr_kron20__o0
python sim/traversal_matrix.py run --profile anchor -j 8
python sim/traversal_matrix.py run --profile sweep -j 8
python sim/traversal_matrix.py score --profile sweep --report sweep01
```

- `--only` 精确选择一个注册的 workload 或单个 `workload__oOFFSET`，`--budget 0` 只选无限额组，`--limit N` 按调度顺序只启动当前选择范围内前 N 个待跑作业。单次最多 14 路，复用 [np_runs.launch](../../sim/np_runs.py) 的 nice 19 和每个 gem5 进程 4 GiB 地址空间限制。调度器持有项目内互斥锁，每批和分析前检查可用内存、磁盘。请勿在运行中更换构建、输入或同时启动其他 gem5 批次。
- 每次尝试使用独立的 `raw/m9/` 暂存目录。退出成功、指令数和输出清单检查通过后，才整目录转入 `raw/m9/pcid_v1/runs/`。该目录的旧基线通过相对链接只读访问 `raw/runs/`。早期 PCID 预查错误的试跑保留在后者，不能当作正式 M9 数据。按空闲槽补充任务，优先测量各工作负载的 fast 和 all，再测其余启动和灵敏度。中断或失败的尝试留在暂存目录，重试开新目录。已有目标目录若缺少必需文件或构建、实验输入 SHA-256 不一致，脚本停止并保留原样。旧捕获和 checkpoint 仅读取。
- 单独运行 `python -m unittest discover -s sim/tests -p 'test_traversal_matrix.py'` 可检查枚举、限额匹配、模拟失败重试、拒绝覆盖、S7/S10 损坏检测和验证调用。测试中的伪造数据只验证程序行为。

## 检查与读表

[原验证器](../../analysis/np_validate.py) 做 V1 跨臂物理地址、uop 数对齐，另在可用时对照 PC 和虚拟地址散列。时钟读数的值差异单列。V2 对 micro 的各 anchor 臂比较开关 capture 前后所有非 host 统计和 M9 计数，排除记录行数。V4 核对 cache 事件与 gem5 统计，另对照 S7 的各单元交付记录和 S10 的采样总数。按绝对 tick 和时钟周期将 S7 交付记录合并到同一个 16 周期窗口，检查 Stride、SPP、BTU 总量是否超过 B。V5 验证捕获与 S7/S10 的 gzip、行宽、索引和总量。新流的 V4 是日志与计数器的一致性检查，不能证明请求都到达 DRAM。

[评分脚本](../../analysis/traversal_score.py) 对每个窗口和 B 写表，再由调度器合并到 `measurement/traversal/<report>/`。保留 `reference` 列，同一个旧基线可出现在多个预算比较中。主口径在原始 L2 miss 上计入 L1D 或 L2 的及时首次命中，晚到合并和再次 miss 保持各自类别，`legacy_*` 留作与 M1 的对照。先看 gained、lost、net 和实际 IPC，再看流量、队列、MSHR 和翻译。按 `mechanisms.csv` 和 `sites.csv` 分析剩余 stall，另用 `relations.csv` 检查 M5 的主要关系是否被在线发现。不同阶段或不同输入之间的变化要逐窗核对，逐窗最优结果只能作为诊断上界。

## 长批次的增量检查

[增量分析器](../../sim/traversal_campaign.py)在每个完整窗口和比较组通过检查后才发布到 `raw/m9/pcid_v1/scored/`。它只读调度器已关闭并更名的完整目录。可在另一个已加载相同环境的终端运行。缺少可用内存时等候，最多两组并行是默认设置。若分析进程中断，重新运行会跳过已经验证的组。失败尝试的 analysis.log 随暂存目录保留。验证器不改原捕获。

```bash
source sim/env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nice -n 19 python sim/traversal_campaign.py watch --workers 2
nice -n 19 python sim/traversal_campaign.py export --out measurement/traversal/results
```

每窗先处理 fast 与 all，再处理其余消融，最后处理每个预算的灵敏度组。完整矩阵共 140 组。跨组重复的 B2 对照按窗口、实验臂和参考臂去重，验证计数可能多次包含同一对照。导出时检查输入与表格散列、覆盖集合、分母和汇总恒等式。只需已有组可用 `ready` 替代 `watch`，仅导出部分组需明确加 `--partial`。另可传 `--through pair` 或 `--through anchor` 在完整阶段结束时导出。每次指定新路径。
