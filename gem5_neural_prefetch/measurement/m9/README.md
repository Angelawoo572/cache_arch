# M9 · Closed-loop measurements and design discussion

**[Full English results](results/README.md)** · **[ML design discussion](ML_DISCUSSION.md)** · **[Model and hardware appendix](architecture_review.md)** · [Per-window data](results/report/per_window.csv) · [Validation](results/validation.csv)

Sacramento completed the planned 1,152 runs and 140 validation groups. On 16 GAP windows the preselected D64 configuration improved IPC by 34.45% over matched Fast. The best measured fixed configuration, D32 H2 W4 B2, improved it by 38.71% at 8.96% more DRAM bytes. The ML proposal awaits discussion.

## 实验结果与资料索引

[完整参数扫描](results/report/README.md) · [启动方式逐窗图](results/starts.png) · [四个参数的敏感度](results/sensitivity.png) · [八档步距下持续晚到或再次 miss 的访问](results/persistence.csv)

D32 相比 D64 少了 327,424 次及时命中，IPC 却高 3.16%。BFS 中八档均未命中的访问占 D32 残余停顿的 70.76%，PR 只有 17.34%。[英文讨论稿](ML_DISCUSSION.md)据此分别提出恢复地址来源、选择启动时机和多地址输出的实验。

**[固定配置的结论、逐窗图与学习机会](paired/README.md)**　[16 个 GAP 窗口](paired/report/README.md)中，联合启动相对同预算 Fast 的 IPC 几何平均比为 1.3445，DRAM 总字节比为 1.1015。15 窗 IPC 提升，BFS urand 首窗下降。该配置预先选定，其他参数单独比较。

**M9 表驱动实验。** 已在 Sacramento 的 x86 gem5 中实现三种提前启动、在线关系检测、有界遍历、共享发射和 S7/S10 采集。已分析 [Fast 的 S8 到达行](fields.md)。最早的试跑因 PCID 查询错误隔离，新的测量使用 pcid_v1。只把验证通过的窗口列入正式结果。没有训练或部署神经网络。

[模型和硬件调研补篇](architecture_review_zh.md)比较计算、状态读写、输出编码和动态触发成本，作为后续讨论的依据。

[CSR 和 stride 闭环检查](smoke_pcid/README.md) · [PC、历史、语义、动态值与依赖边探针](context.md) · [相同目标的输出表达上限](frontier.md) · [批量验证和汇总](sweep.md#长批次的增量检查)

[一次需要输出几个地址](slots.md)对比关系建表时机和可用填充来源。PR 四个窗口贡献了从一地址扩至四地址时新增字段机会的约 93%。

## 先看什么

| 需要回答的问题 | 证据和方法 |
|---|---|
| 工作负载中还慢在哪里，各个 PC 什么关系 | [已有窗口、IPC、原始 miss、数据流及可达上界](evidence.md) · [逐配置](evidence_conventional.csv) · [逐窗口](evidence_windows.csv) |
| 没有真实寄存器标签，相关性检测能恢复多少条边 | [检测器规则与反例](detector.md) · [在线与 M5 对照](scoring.md) |
| 什么已进入模拟，哪些只能估算 | [延迟、计数和存储清单](hardware.md) · [位宽分解](hardware.csv) |
| 距离、深度、宽度和发射上限如何比较 | [实验矩阵与检查步骤](sweep.md) · [配对评分](scoring.md) |
| 是没算出、算晚、排队，还是太早被逐出 | [S7 同行事件追溯](lifecycle.md) · [S8 到达字段判别](fields.md) |
| 输入、监督目标和输出怎么定，哪些模型能承担 | [模型对照、计算成本与最小实验](models.md) |

## 闭环实验前的判断

最值得先测的是**哪一行能提早看到、当时哪些字段值得读、能否负担下一跳**。整窗离线切片可以知道某个索引最终指向哪里，硬件看到的是刚到达的几十个字节。给定生产者 PC，选择关系的编码长度很低，只说明在最终形成依赖的正例中，地址变换通常明确。实际每到一行就要面对大量根本没用的字段，还可能没有该页的生产者记录。

- **PageRank** 的连续索引适合先测针对单跳的提前启动。对于 PR kron20 首窗，[已有结果](evidence.md)显示三种启动合计最多触达约 98.9% 的值依赖停顿，但它只占全部残余停顿的约 77.2%。应把其余访问拆开，先排查可用简单步长提前的部分。
- **BFS** 有间断的根访问和位图。kron20 后窗的一跳步进上界约 4.7%，从 L2 到达行出发约 70.4%。应测能否在 fill 时准确识别页和字段，特别是没有近期页记录的冷启动。
- **CC** 的第二跳可能提供最大的增量。kron20 首窗的理想一跳和两跳可达比例约 45.8% 和 98.0%。应先确认在线检测器能否同时保住链的两端，再判断深度控制是否值得学习。
- **BC、SSSP 和微基准** 分开测。BC 的扇出、SSSP 的阶段变化、tree 的分支方向、hash 的桶定位、list 的串行取值是不同的限制。若真实信息到得太晚，训练目标应改成提早定位根。若没有任何因果线索，允许输出空集。

这些比例来自 [M3](../tables/m3_walker_bound.csv) 的开环可达上界，均未扣除竞争、错误字段和执行加速造成的时间缩短。不能相加，也不能视为 IPC 增益。

## 哪些结果会改变 ML 方案

1. 固定匹配预算，以 fast + table 作参照。在每个动态目标上把“没有可用地址”“有地址但没有提前量”“排队或翻译拖慢”“挤掉原有及时预取”分开。S7 只给出同一物理行的历史证据，缺少一条事件不足以认定根本原因。
2. 在相同触发点逐组添加 PC、短地址历史、指令与操作数角色、已返回值、跨 PC 边、已结算反馈与压力。保留无用途字段、无动作和截尾样本。只在预留的后续窗口衡量增量，再换图、换程序和重编译版本检验迁移。已有窗口全部用于探索，最终要另留未参与选型的数据。
3. 若剩余目标可从有限页槽和偏移中直接生成，测多地址集合。若目标需要尚未到达的索引，测能独立生成根、字段、关系和停止条件的结构化计划。两者均要允许不发，不能读 Stride 或 SPP 的候选。若同成本计数器已覆盖收益，就记录这个结果。
4. 监督标签按未来不同的行去重，含首次需求时刻、预计最晚可发时刻和停顿权重。真正的新增及时命中、被挤掉的及时命中、流量和 IPC 需靠配对闭环测量。详细的模型成本与可否决条件见[讨论稿](models.md)。

直接地址与字段计划的表达上限已在同一批目标上测量，见[触发和时延比较](frontier.md)及[输出数量](slots.md)。下一步的选择、触发率、标签边界和硬件约束在 [ML 设计讨论](ML_DISCUSSION.md) 中。网络尚未选定。
