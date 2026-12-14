# M9 results · Early starts for dependent memory accesses

**GAP IPC increased 34.45% at the preselected setting and 38.71% at the best fixed setting found in the sweep.** The corresponding increases in DRAM bytes were 10.15% and 8.96% against Stride + SPP under the same issue cap. A stepped root followed by a single indirect load already delivered most of the speedup. Any learned design should be tested against that inexpensive control and the complete table engine.

[Per-window measurements](report/per_window.csv) · [All configurations](report/grouped.csv) · [Validation ledger](validation.csv) · [Dynamic load intersections](persistence.csv) · [English ML discussion](../ML_DISCUSSION.md)

## Scope and interpretation

The [registered workloads](../../../sim/workloads.json) cover betweenness centrality (BC), breadth-first search (BFS), connected components (CC), PageRank (PR) and single-source shortest paths (SSSP). Each of eight program and graph pairs has two windows. The graphs have 2²⁰ vertices and average degree 16. The [machine](../../../sim/README.md) is a single 4 GHz x86 O3 core with a 48 KiB L1D, 512 KiB L2, 2 MiB L3 and DDR4 in gem5 SE mode. Each GAP run warms for 5M and measures 20M committed instructions. The four structural microbenchmarks use 0.5M and 2M and are reported separately.

- [Execution ledger](validation.csv) covers **1,120 captures and 32 capture-off checks** on Sacramento. Each window has 56 configurations, including five matched Fast controls. The [design](../sweep.md) includes single-factor sweeps, 16 interaction points and start ablations. The optional 650-setting full grid was outside this sweep.
- All 140 groups passed validation. V1 checks work and load alignment, V2 checks capture on/off behavior on the micros, V4 reconciles cache counters and meters all issuers together, V5 checks compressed streams and indexes. Repeated B2 controls account for 1,160 capture checks and 40 on/off checks. The [1,580 comparison rows](windows.csv) include 92 historical executions repeated against five budgets. There are 1,212 distinct measured executions, plus the 32 checks.
- [Uncapped Fast](comparisons/uncapped.csv) reproduced historical Fast cycles, timely uses, late merges, misses, DRAM bytes and read bursts on all 20 windows. The earlier pilot with an incorrect PCID lookup is excluded. This study uses one deterministic run per setting. The two phases within an input are related observations.
- IPC uses the exact capture interval. Native gem5 counters include roughly 2,000 additional instructions at the end. Counts are summed, ratios are geometric means of within-window ratios, and rates and sampled occupancies are arithmetic means across windows unless explicitly pooled. See the [measurement definitions](../scoring.md) and [input hashes](report/inputs.csv).

## What ran in gem5

The [online detector](../../../sim/np_ext/m9_detector.hh) tests changing producer values against consumer addresses at bounded load distances. It validates exact scaled-index or bitmap transforms and bases, ages the counters and retains a small set of relations. It can miss irregular distances and alias unrelated streams. The table sees committed observations. Offline dependency slices supply diagnostics only.

The [traversal unit](../../../sim/np_ext/m9_engine.hh) can step ahead in a stable same-PC stream, read other fields from a line opened by demand, or follow a conventional hardware prefetch response at L2. A separate return arm waits for the producer. Later hops read valid resident data. Jobs expire after 1,024 cycles. The [shared issuer](../../../sim/np_ext/np_m9.cc) meters L1D Stride, L2 SPP and traversal together. SPP and traversal alternate when both are ready. A prefetcher never consumes the other engine’s candidate list.

D counts future same-PC instances. H limits links, W limits initial fields or branches, and B caps total cache deliveries per aligned 16 cycles. B0 removes the extra cap. The preselected anchor is **D64 H2 W4 B2**. The in-sample winner is **D32 H2 W4 B2**. Only root distance differs.

## Where the performance came from

![Measured change in IPC and DRAM bytes for each start in each window](starts.png)

[Start ablations](report/axes.csv) hold the cap at B2. With D64 and W4, one stepped link raises IPC by 27.46% for 3.13% more DRAM bytes. Adding a second possible link to that start gives 27.98%. Line alone gives 7.63%, conventional fills alone 6.60% and return alone 13.21%. The three early starts together give 34.45%. Adding return raises the mean gain to 36.95% and traffic to +13.28%. Relative to Fast, that extra path moves the second BC window from +75.7% to +101.2%, while the first CC kron window falls from +80.1% to +60.2%. Marginal effects depend on what is already enabled.

### D32 versus each reference

[Matched comparisons](comparisons/reference_summary.csv) use the same windows and committed work in both arms. The historical controls have no extra cap. BOP and AMPM retain L1D Stride and replace L2 SPP.

| Reference | IPC change | DRAM byte change | IPC wins / 16 |
|---|---:|---:|---:|
| No prefetching | +100.17% | +23.72% | 16 |
| Stride | +40.80% | +16.01% | 16 |
| Historical Stride + SPP | +40.00% | +8.92% | 16 |
| Stride + BOP | +40.82% | −7.83% | 14 |
| Stride + AMPM | +39.52% | +2.32% | 13 |
| Fast B2 | +38.71% | +8.96% | 16 |
| Stepped one-link indirect, D32 B2 | +6.92% | +6.05% | 16 |
| Preselected D64 H2 W4 B2 | +3.16% | −1.08% | 15 |

The one-link control is the same online detector and metered hardware limited to the stepped root and one link. The generic grouped table also contains a one-link comparison at D64. Use [same_distance_one_link](comparisons/contrasts.csv) to hold D fixed.

### Timely coverage and actual cost

The denominator is [12,928,522 committed loads](report/grouped.csv) with an L2 demand miss in NoPF. Timely means a prefetched first use at L1D or L2 without a late merge or a deeper miss. Late and miss are separate residual classes. Other outcomes include a line used earlier. Gained and lost compare the sets of dynamic loads, using the same ordinal in each arm.

| GAP metric | Fast B2 | D64 | D32 |
|---|---:|---:|---:|
| IPC, geometric mean | 0.4060 | 0.5459 | 0.5632 |
| Timely first uses | 1,397,377 | 8,252,424 | 7,925,000 |
| Gained vs Fast | — | 7,017,560 | 6,688,512 |
| Lost vs Fast | — | 162,513 | 160,889 |
| Net vs Fast | — | +6,855,047 | +6,527,623 |
| Mean timely share | 17.46% | 55.47% | 54.30% |
| Late merges | 554,138 | 1,083,745 | 1,774,990 |
| Misses again | 10,249,574 | 2,867,837 | 2,468,486 |
| Residual ROB-head stall / cycles, mean | 59.72% | 50.01% | 48.54% |
| DRAM read burst ratio | 1.0000 | 1.1216 | 1.1086 |
| L1D / L2 / L3 in-service MSHRs | 5.02 / 4.40 / 3.13 | 4.63 / 9.57 / 8.04 | 4.90 / 10.19 / 8.66 |
| L2 full at sample | 0% | 0.208% | 0.107% |
| L2 MSHR blocked cycles / kinst | 0 | 4.36 | 3.65 |
| Controller read queue | 5.19 | 8.65 | 9.03 |
| Stride / SPP / traversal queue | 0.30 / 0.13 / 0 | 0.64 / 0.09 / 2.21 | 0.65 / 0.11 / 2.20 |
| Deliveries per 16 cycles | 0.185 | 0.602 | 0.633 |
| Traversal precheck miss rate | — | 25.37% | 22.84% |
| DTLB read accesses / kinst | 469.3 | 712.0 | 733.0 |
| DTLB read misses / kinst | 38.0 | 77.5 | 68.3 |
| Translation completion rejections / kinst | — | 0.486 | 0.275 |

D32 adds 36.84 percentage points of timely coverage on an equal-window basis. Of its gains, 6,491,110 come from Fast residuals and 197,402 from other outcomes. It introduces 140,520 residuals outside the original Fast residual set. Against D64 it gains 1,504,571 but loses 1,831,995 timely uses. It runs faster while recording 327,424 fewer timely uses, more late merges and fewer repeat misses. The total [residual head-stall weight](persistence_summary.csv) falls from 322.15M to 304.27M cycles. These observations motivate valuing timing and contention separately from coverage.

[Issuer counts](report/per_window.csv) at D32 average 48.48 traversal deliveries, 27.68 uses, 5.48 late and 13.37 unused per thousand measured instructions. Window boundaries and lifecycle states prevent these counters from forming a closed partition. Of 15,513,314 traversal deliveries, 166,089 were root requests, 14,662,424 first-hop and 684,801 second-hop. Queue-full rejections averaged 0.89 and job-capacity rejections 19.55 per thousand instructions. A delivery can still be squashed. Occupancy is sampled at demand arrivals. Equal issue caps allow different traffic and burst timing.

## Sweep and interaction effects

![GAP sensitivity to distance, depth, width and the total issue cap](sensitivity.png)

The [single-axis data](report/axes.csv) change one variable around D64 H2 W4 B2. Each IPC ratio uses the Fast control at that budget.

| Axis | Settings in order | IPC ratios in the same order |
|---|---|---|
| D | 1, 2, 4, 8, 16, 32, 64, 128 | 1.215, 1.230, 1.252, 1.289, 1.377, 1.387, 1.345, 1.306 |
| H | 1, 2, 3 | 1.308, 1.345, 1.341 |
| W | 1, 2, 4, 8, 16 | 1.263, 1.348, 1.345, 1.343, 1.368 |
| B | 1, 2, 4, 8, unlimited | 1.303, 1.345, 1.351, 1.355, 1.355 |

- **Distance** has a broad high point at 16–32 for the mean. In the first BFS urand window, D8, D32 and D64 give +19.69%, +0.74% and −2.72% IPC, with +8.75%, +41.24% and +44.81% DRAM bytes. Their [unused traversal counts](windows.csv) are 133,755, 502,299 and 544,384.
- **Depth and width** interact. At D64, W2 has a marginally higher mean IPC than W4 and less traffic. W16 improves mean IPC over W4 but increases bytes by 26.33% over Fast. On the first CC urand window at W16, a net gain of 286,206 timely uses accompanies **−6.35% IPC and 2.835× traffic**. W2 yields +64.79% IPC at 1.307× traffic.
- **Budget** changes both arms. The absolute D64 IPC means for B1, B2, B4, B8 and unlimited are 0.52970, 0.54590, 0.54448, 0.54525 and 0.54502. B2 has the highest absolute mean in this slice. From B1 to B2, denied polls per kinst fall from 18.80 to 2.52 and traversal queue occupancy from 5.58 to 2.21. This counter counts polls, including repeated checks.
- **Interactions** use [16 fixed combinations](comparisons/contrasts.csv) of D8/64, H1/3, W1/8 and B1/4. Each comparison holds the other three settings and window fixed. At D8, W8 over W1 gives +11.47% IPC and +7.93% bytes. At D64 it gives +3.48% and +12.56%. H3 over H1 gives +0.13% IPC at D8 and +2.39% at D64. These are conditional means, with no interpolation to unmeasured combinations.

## Which loads resist distance changes?

The [cross-distance analysis](../../../analysis/traversal_persistence.py) holds H2 W4 B2 fixed and checks each NoPF load ordinal across all eight distances. It recomputes each arm’s four outcome counts and cycle count before pairing. The [per-window table](persistence.csv) retains both the PC pair carrying the largest persistent stall and overlap slices for data dependencies. Only the row with subset “all” spans the entire target set.

Of D32’s 4,243,476 residuals, **2,737,609** were timely at some other distance, **1,448,628** were late or missed at every distance and **57,239** had another outcome somewhere without a timely first use. The first group is an observed union over separate executions. A policy cannot see these future outcomes. The second group includes 657,160 loads that missed at all eight settings. Those account for 15.49% of residual loads and 31.82% of their stall weight.

| [Kernel](comparisons/residual_by_kernel.csv) | D32 residuals | Stall weight on targets timely at another D | Stall weight on persistent residuals | Subset that missed at every D |
|---|---:|---:|---:|---:|
| BC | 192,010 | 80.39% | 13.04% | 10.06% |
| BFS | 516,584 | 11.73% | 80.40% | 70.76% |
| CC | 368,651 | 66.21% | 30.00% | 28.05% |
| PR | 2,894,639 | 53.18% | 46.79% | 17.34% |
| SSSP | 271,592 | 73.46% | 25.72% | 16.95% |

The last column uses all D32 residual stall in that kernel as denominator and overlaps the previous column. Stall weights are pooled within each kernel. The remaining weight falls into the other-outcome group. Of the all-eight-miss stall, 97.18% has an offline exact value relation whose earliest same-value source is on another page. See [mechanisms](mechanisms.csv), [top sites](sites.csv) and [relations](relations.csv). A relation found by the offline slicer need not be identifiable by a finite online detector, especially early in a phase.

### Generalization and negative controls

[Selection experiments](comparisons/tuning.csv) use 28 B2 candidates and optimize IPC only. The best common in-sample setting was D32. Choosing separately after seeing each window gives 6.33% more IPC over that fixed point. Choosing on each input’s first window before evaluating its second gives +2.40% over D32 on eight later windows. Excluding a whole kernel during selection gives **−4.53% IPC and +15.16% traffic** relative to D32 across the 16 windows. These [post-hoc comparisons](comparisons/reference_summary.csv) illustrate sensitivity to selection. Fresh graphs, binaries and stages remain necessary for ML evaluation.

[Microbenchmarks](report/per_window.csv) at D32 show +46.54% IPC on CSR, no change on list, −2.79% on hash and −6.80% on tree. Hash and tree add 67.41% and 113.95% DRAM bytes. All 500,000 list misses persist at every D. A sequential pointer chain can expose the right address after its useful issue deadline.

## Implementation cost and checks

The [field-level storage estimate](../hardware.csv) is 74,336 bits per core, or **9,292 B**. This includes 1,940 B for detection, 868 B for roots, 4,824 B for 96 scheduled jobs, 764 B for a 32-entry FIFO, 816 B for feedback and 80 B for arbitration and control. The [timing model](../hardware.md) charges 4 cycles for relation training, 2 for lookup, 10 for a field read, 2 for the transform, and a translation entry cycle plus 2 cycles on a PCID-aware DTLB precheck hit or 32 on a miss. Translation state is checked again before use. SE omits physical page-walk traffic. Dedicated ports, SRAM packing, area, energy, frequency closure and any neural logic require separate accounting.

Reproduce on Sacramento from the study directory using the [campaign commands](../sweep.md). Use new output paths in a fresh run. Existing exports and per-window joins are deliberately protected from overwrite. After the sweep export, run [matched contrasts](../../../analysis/traversal_tradeoffs.py), [sensitivity charts](../../../analysis/traversal_charts.py) and [start ablations](../../../analysis/traversal_start_chart.py). Run the distance join once per registered window, then merge and summarize.

~~~bash
source sim/env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl"
export REPORT=measurement/traversal/results
nice -n 19 python analysis/traversal_tradeoffs.py "$REPORT"
nice -n 19 python analysis/traversal_charts.py sensitivity "$REPORT"
nice -n 19 python analysis/traversal_start_chart.py "$REPORT" "$REPORT/starts.png"
mkdir -p raw/m9/pcid_v1/persistence
python -c 'import sys; sys.path.insert(0,"sim"); import traversal_matrix as m; print(*(w.key for w in m.windows("sweep")), sep="\n")' |
while read -r WINDOW; do
  nice -n 19 python analysis/traversal_persistence.py --window "$WINDOW" --out "raw/m9/pcid_v1/persistence/$WINDOW.csv" || exit 1
done
nice -n 19 python analysis/traversal_persistence.py --merge raw/m9/pcid_v1/persistence --out "$REPORT"
python analysis/traversal_breakdown.py "$REPORT"
python analysis/traversal_trigger_load.py "$REPORT" --arm m9_all_d32_h2_w4_b2
~~~

The scoring and simulation test suites passed, including 42 analysis tests, 9 orchestration tests, the C++ detector tests and 600 synthetic scheduling and traversal settings. The final audit rechecked all 600 scored input-table digests. The [validation ledger](validation.csv) records one common simulator fingerprint and per-window inputs. Raw captures, builds and checkpoints remain on Sacramento.
