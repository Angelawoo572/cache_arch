# Why compare three trigger times?

M11 asks when a direct address **A** or a traversal plan **B** could first name the same uncovered demand with enough time left. Earlier work gives us two reasons to check both. A producer can reveal the right value too late. A conventional prefetch can bring several useful fields into L2 before the core reads any of them.

## What the first measurements established

The [initial study](../FINDINGS.md) used 16 GAP windows. Its residuals were loads that missed L2 without prefetching and still missed or merged late with L1D Stride and L2 SPP. Stall weight counts cycles spent waiting for data at the reorder buffer head. Ranges below describe variation across windows.

| Evidence | Implication for M11 |
|---|---|
| [M0 · Capture validation](../tables/validation_windows.csv) aligned committed loads across five configurations. Values differed across runs in five windows. | Match the dynamic load by ordinal after checking identity. Read values and timestamps from the execution being studied. |
| [M1 · Residuals](../tables/m1_residual.csv) occupied 18–92% of run time. [M2 · Address construction](../tables/m2_mechanism.csv) attributed 78–100% of residual stall weight to loaded values after giving repeated same-PC steps first credit. | Count distinct demands and their stall weight. Measure A and B independently so an arbitrary priority cannot hide overlap. |
| [M3 · Lead time](../tables/m3_lead.csv) found just 1–9 cycles from producer return to consumer issue at the median in 12 windows. | Compare consumer commit, an earlier linked producer and a conventional fill. Check when the necessary bytes actually become visible. |
| [M4 · Online prediction](../tables/m4_entropy.csv) took a median 0.03 bits to identify the relation given its starting PC. [M5 · Reuse](../tables/m5_relation_reuse.csv) found 1–6 relations carried 99% of value-derived residual stall weight. | A small relation table is a strong control. Count what its published entries can express before crediting a learned selector. |
| [M6 · Starting PCs](../tables/m6_trigger_rate.csv) saw 9.0–95.6 loads per thousand cycles. [M7 · Operand age](../tables/m7_operand_age.csv) ranged from 1 to 34 loads at the 99th percentile for the nearest producer. | Budget the rate of queries separately from their latency. Charge storage for recent values and tags. |
| [M8 · Page crossings](../tables/m8_translation.csv) accounted for 87–100% of value-derived residual stall weight. | Include translation delay. A page crossing alone cannot establish a TLB miss. |

## What changed in M9 and M10

**M9 showed how much the output matters.** On 2,219,722 second-half D64 residuals, [ideal matching](../traversal/paired/slots_summary.csv) with first-half relation profiles and conventional fills found 697,828 targets beyond direct reach. One output per fill could reach 185,889 of those, four could reach 523,670. That experiment granted perfect choices. The [architecture review](../traversal/architecture_review.md) estimated 256 versus 8,320 MACs per event for the same MLP with a field mask versus independent line scores across 16 pages. The [M9 hardware estimate](../traversal/hardware.csv) budgets 9,292 bytes for the entire table engine.

**The reference execution matters too.** The [M9 sweep](../traversal/ML_DISCUSSION.md) found fewer net timely uses at D32 than D64, yet D32 raised IPC by 3.16% over D64. A Fast gap that also persisted at D32 deserves a separate count. An offline reach estimate cannot establish a speedup.

**M10 broadened the denominator.** The [Fast B2 census](../warnings/fast_state.csv) found 11,309,996 joint gaps among 92,796,399 committed loads, with no NoPF filter. In a separate [first-gap timing sample](../warnings/fast_timing.csv), 135,785 of 267,694 demands had issued by the earliest eligible sampled commit. For gaps 9–16 same-PC loads ahead, median lead ranged from −341.5 cycles on PageRank urand to +3,349.5 on BFS urand. A single lookahead distance cannot tell us how much time remains.
