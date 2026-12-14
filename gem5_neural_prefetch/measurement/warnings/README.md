# When will conventional prefetching fall behind?

**Keep Level 3. Give it a timing question.** At a committed load, which upcoming demand is likely to miss or merge late under the running conventional prefetchers? How much time remains before that demand issues? A change in stride is one clue. A gap can also appear without any change in stride.

[Level 3 design discussion](level3.md) · [Results by input set](fast_levels.csv) · [Results by window](fast_windows.csv) · [Timing by distance](fast_timing.csv) · [Stride diagnostic and four more figures](stride_study.md) · [M9 results](../traversal/results/README.md)

## What we measured on Sacramento

The conventional pair in this experiment is **Fast B2**. L1D Stride and L2 SPP share two cache handoffs per aligned 16 cycles. We restored 16 GAP windows on a 4 GHz x86 O3 core in gem5. The [capture checks](captures.csv) match M9 Fast timing, load identities and retained streams. The two [micro controls](micro.csv) check Stride observations separately. The learned probes ran offline.

We checked all **92,796,399 committed Fast loads**. A gap means a demand L2 miss or a late merge attributed to either prefetcher, visible by commit. We joined S6 and S7 to the Fast load sequence and rejected feedback after commit. The [counts](fast_state.csv) give 10,791,843 demand misses and 560,325 late merges. The two sets overlap on 42,172 loads, leaving **11,309,996 distinct gaps**. A gap describes the demand's outcome. It does not identify which candidate was wrong or whether prefetching caused the delay.

The [earlier diagnostic](stride_study.md) restricted demands to loads that missed L2 with prefetching disabled. First breaks after confident native Stride matches accounted for 2.00% of that cohort's remaining stall weight. SPP supplied 6,086 of 16,345 timely first uses at program-order stable breaks. The main study removes the NoPF filter and evaluates the joint outcome. Only Stride + SPP has been evaluated with this new label.

## Can we warn while the current load still has no gap?

![First-gap warnings at equal selection rates, with changes by workload](conventional.png)

We sampled 5,799,766 positions uniformly before labeling, one sixteenth of each window rounded down, with seed 811. In the eight later windows, 2,684,924 sampled commits had no current gap and at least 32 later loads at their PC. We looked for the first gap within those 32 loads. Several commits can point to one demand. We credit the earliest selected warning once per demand.

| Available information | Inputs | Distinct demands warned at least 144 cycles early | Share of first-gap stall weight |
|---|---:|---:|---:|
| Random | 0 | 12,379 | 7.91% |
| Local PC, address, timing and history | 11 | 44,569 | 26.13% |
| Level 2 with joint feedback and pressure | 25 | 49,724 | 31.57% |
| Level 2 plus published M9 relations | 35 | 52,561 | **34.54%** |
| Also include instruction semantics | 39 | 50,768 | 32.23% |
| Also include generic values, PC context and writer signatures | 50 | 47,802 | 29.82% |

The equal-budget comparison takes the highest-scoring 10% of eligible queries in each test window, 268,492 alerts in total. The denominator includes all 267,694 distinct first gaps, even those already issued. We weight each demand by its Fast cycles waiting for data at the head of the reorder buffer, clipped at zero. The share measures **advance warning**. An alert still needs a valid address, translation, issue credit and timely delivery. No neural IPC gain has been measured.

The relation inputs added 2,837 early warnings on balance. Connected components (CC) supplied 93% of the net increase in warned stall weight. The change was +14.23 percentage points on CC urand and −1.36 on BC kron. At eight loads of lookahead the pooled change was smaller, from 28.48% to 28.80%.

## How much time is actually left?

![Lead by distance to first gap and median cycles for the same range on different workloads](timing.png)

For each target we took the earliest eligible **sampled** commit, before applying any score. At that point 135,785 demands had already issued or issued in the same tick. Another 48,645 had positive lead below 144 cycles. The remaining 83,264 had at least 144 cycles. These are opportunities under this sampling rule. Looking at every commit or an earlier producer could change the counts.

With 9–16 same-PC loads to go, median lead was **+3,349.5 cycles on BFS urand and −341.5 cycles on PageRank urand**. An out-of-order core can issue a consumer before an older load commits. We need a forecast in cycles alongside program distance. The 144-cycle screen reserves 16 decision cycles and 128 service cycles as a sensitivity point. Actual service and contention vary.

## Does the result transfer?

| First gap within 32 loads | Level 2 activation | With relations | Level 2 stall share | With relations |
|---|---:|---:|---:|---:|
| Later phase, equal ranking budget | 10.00% | 10.00% | 31.57% | 34.54% |
| Later phase, frozen training threshold | 7.18% | 6.89% | 32.73% | 33.80% |
| Unseen algorithm, equal ranking budget | 10.00% | 10.00% | 35.91% | 36.18% |
| Unseen algorithm, frozen training threshold | 7.58% | 4.12% | 31.53% | 30.28% |

Ranking needs the entire test window. The frozen threshold uses training scores alone, calibrated to 10%. Both activation and the workload mix drift. On a held-out algorithm the relation advantage falls to 0.27 percentage points at equal budget and reverses under the frozen threshold. This argues for measuring the cost and value of the relation lookup separately.

**A continuing gap is a different task.** When we allow a current gap and ask about exactly the 32nd later load, Level 1 reacts on 14.06% of sampled queries and warns on 59.63% of that task's stall weight. Capping reactive alerts at 10% per window without adding any healthy triggers gives 6.32% activation and 40.02% share. At equal 10% ranking, Level 2 reaches 58.81% and adding relations gives 58.78%. With the algorithm held out those figures become 59.45% and 43.13%. Level 1 is silent by construction on the first-gap task.

## Protocol and reproduction

[Input definitions, state costs and next questions](level3.md) · [Collection and extraction](methods.md) · [Outcome labels](../../analysis/warning_fast.py) · [History replay](../../analysis/warning_history.cc) · [Scoring](../../analysis/warning_levels.py) · [Lead distributions](../../analysis/warning_timing.py)

For both tasks we exclude incomplete horizons uniformly. Training positives require a gap and positive lead from query commit to demand issue. Fit up to 40,000 queries per earlier window using 32 rounds of histogram gradient boosting with seven leaves, 128 bins and learning rate 0.12. Test the eight later windows. For algorithm transfer, remove every early window of the target algorithm. The two regions of a program and graph are related observations. Future issue times, target IDs, stalls and eventual outcomes stay on the label side.

After the [Fast extraction](methods.md#reproduction), run from the gem5 study directory on Sacramento.

```sh
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl"
c++ -std=c++17 -O3 -I sim/np_ext -shared -fPIC analysis/warning_history.cc -o raw/m10/history.so
nice -n 18 python analysis/warning_fast.py --jobs 8
nice -n 18 python analysis/warning_levels.py --jobs 14
python analysis/warning_timing.py
python analysis/test_warning_fast.py
python analysis/warning_charts.py --pdf raw/m10/M10-Conventional.pdf
```
