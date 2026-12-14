# Which MLP should we freeze?

**Use the scalar MLP with 21 inputs, four hidden units and two outputs.** It reaches the most timely opportunities with the 32-lane schedule. The eight-unit scalar network ranks actions better on omitted algorithms. Four steps of flat history give the best ranking within familiar algorithms. Both cost enough query cycles to miss useful triggers.

[Run the frozen indicator](../frozen/README.md) · [Figures with and without PageRank](Flat-MLP.pdf) · [Method and commands](methods.md) · [Earlier TCN and tree results](../README.md)

![Action ranking and timely reach on the eight later windows](all.png)

## What changed?

The original scalar MLP reads current features and summaries of past accesses. A flat MLP also reads each of the last H published steps in order. Both use a single hidden layer. The earlier flat screen used one seed and different targets. We repeated the comparison with two heads, five seeds and the same samples as the scalar model. The original eight-unit weights matched byte for byte for all five seeds. Its 320 replay rows also matched.

We screened [324 flat settings](search.csv) and took the best one that met the throughput limit into full replay. It used just one step and four hidden units. After its early replay beat the eight-unit scalar network, we added a four-unit scalar control. This isolates the extra eight inputs at fixed width. Both narrow networks used the same learning rate, epoch, state, precision and target.

## Which comparison decides the choice?

The early triggers were 7.248 cycles apart on average. Each design had 32 multiply-accumulate lanes and the same issuer limits. Within that throughput budget, we selected the largest [early share of stall time attached to reachable loads](selection.csv), averaged across two service assumptions and five seeds. The four-unit scalar reached **27.66%**, the one-step flat reached **26.52%** and the eight-unit scalar reached **25.02%**. These percentages count recorded ROB-head stall ticks associated with timely opportunities. Actual stall reduction requires closed-loop execution.

The following [later measurements](summary.csv) use recorded service. AP measures the ranking of actionable triggers. The omitted-algorithm column uses separate fits that exclude the algorithm under test. Reach counts whole loads that Stride and SPP missed or served late, summed across the eight windows. The ideal picker knows future line identities, while the fixed picker uses the existing address rules. Both get exactly the same slots for each gate.

| Model | Later AP | Omitted AP | MACs per query | Decision / interval, cycles | Bytes | Ideal reach | Fixed reach |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Scalar, 21 → 4 → 2** | 0.220 | 0.181 | 92 | 6 / 4 | 2,697 | **17.55%** | **10.64%** |
| Flat 1, 29 → 4 → 2 | 0.208 | 0.180 | 124 | 7 / 5 | 2,809 | 16.76% | 9.93% |
| Scalar, 21 → 8 → 2 | 0.250 | **0.214** | 184 | 9 / 7 | 2,821 | 15.91% | 9.07% |
| Flat 4, 53 → 8 → 2 | **0.260** | 0.201 | 440 | 17 / 15 | 3,397 | 10.72% | 5.07% |
| Flat 8, 85 → 8 → 2 | 0.242 | 0.193 | 696 | 25 / 23 | 3,973 | 8.91% | 3.79% |
| Flat 16, 149 → 8 → 2 | 0.249 | 0.170 | 1,208 | 41 / 39 | 5,125 | 6.86% | 2.44% |

**The main difference comes from throughput.** At a common one query per cycle and a 16-cycle decision delay, ideal reach spans only 17.63–17.82%. With the 32-lane schedule the four-unit scalar can query 30.30% of eligible events. The four-step flat can query 14.00%. The smaller model also reserves more slots, averaging 12.05 million versus 6.43 million. This is a comparison at equal hardware limits. Actual slot consumption differs.

[Storage estimates](cost.csv) include the model, feedback table, queue and working registers, excluding the shared address engine. They assume sufficient bandwidth. For the chosen network, the 92 weights and six biases are only part of the 21,570 bits. The state alone costs 16,898 bits. These are logical storage and timing estimates.

![Action ranking and timely reach excluding PageRank](nonPR.png)

## What stays fixed for the next experiment?

Use the [single saved fit](../frozen/indicator.json) and its existing handoff slots. The reference seed was 811 before this comparison. The five-seed mean above describes the design. The next address experiment uses only that one fit.

| Later windows, seed 811 | Fast gaps | Reserved slots | Ideal reach | Fixed reach | Fixed net vs. unfiltered |
|---|---:|---:|---:|---:|---:|
| All eight | 7,036,964 | 12,664,216 | 1,234,919 (17.55%) | 749,118 (10.65%) | +47,487 |
| Six without PageRank | 1,684,336 | 6,548,534 | 381,951 (22.68%) | 39,250 (2.33%) | +1,631 |

The unfiltered reference uses the same port and timing, allowing every queried event to compete for slots. Outside PageRank the ideal picker gains 12,432 loads and loses 12,432 against this reference. The gate changes which loads are reachable, with zero net increase in that comparison. Under fixed address rules the net benefit is small. The sizeable remaining gap between ideal and fixed choices motivates a controlled address experiment. No IPC gain follows from these replay counts.

[Per-window counts](windows.csv) · [Thresholds](thresholds.csv) · [Training inputs and settings](settings.json) · [Frozen weights](../frozen/weights.txt)
