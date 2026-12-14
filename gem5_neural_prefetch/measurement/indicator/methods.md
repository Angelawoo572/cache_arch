# M12 protocol and reproduction

[Discussion](README.md) · [Settings](design.json) · [Event labels](labels.md) · [Lead and service](timing.md) · [Time distributions](bins.md) · [Issuer](replay.md)

## Population and prior evidence

We reused the [M11 extraction](../triggers/extraction.csv) of 16 Fast executions, two phases of each of eight GAP algorithm and graph pairs. Each window measures 20 million committed instructions on the 4 GHz x86 O3 model. Conventional means the **combined** Fast path with L1D Stride and L2 SPP. A Fast gap is a committed demand with an L2 miss or a late merge. It can be a split load. An onset follows a healthy committed load at the same PC. D32 identifies the intersection with a measured M9 residual by dynamic load ordinal. All clocks and payloads here are from Fast. The [M0–M10 evidence ledger](../triggers/evidence.md) links the preceding experiments.

- M0–M2 motivate identity checks, actual payloads, per-demand accounting and ROB-head stall weight.
- M3–M5 found short producer lead times and concentrated relations. We keep published integer transforms and test service separately from arrival time.
- M6–M8 motivate measuring update loss, trigger throughput and translation cost. M12 retains M11's three translation cycles. The [M11 latency sweep](../triggers/README.md) covers slower translation.
- M9 supplies the detector, the D32 control and a reason to bound width. M10 supplies joint Fast feedback, pressure and the first-gap question. M11 narrows the implementable vocabulary to offsets at C, scalar transforms at P and typed fields at F.

## Event clock and state

[Anchor construction](../../analysis/indicator_anchors.cc) replays all commits, valid linked producer returns and conventional L2 fills. At equal ticks, fill precedes return and return precedes commit. Every event gets a row, even if no projected line is useful. Untyped fills have no action. A published M9 relation has already passed the four-cycle observation delay. The first matching active relation supplies the consumer tag at P and F. The offline label can credit any active relation. This deliberate mismatch makes the stream-risk task different from the action task. The recorded execution omits squashed producers. It cannot fully price speculative pressure.

[State](../../analysis/indicator_state.cc) never opens the future labels. Begin each window cold. Use one direct-mapped table indexed by the low bits of PC xor (PC >> 5) xor (PC >> 11), checking the full consumer tag. A conflict replaces the entry on a committed update. A cold read returns no history and the neutral delta. A commit sees its own outcome through a bypass. A return sees its own elapsed service. A fill sees no future consumer service. S10 supplies only the last strictly older sample of L2 and L3 in-service counts and queue occupancy. Those counts differ from total allocated MSHRs.

1. Publish queued writes whose ready cycle is **strictly before** the current cycle. Query before scheduling the current commit. Time is in whole core cycles. Deadline tests round the trigger upward.
2. Enqueue at most eight waiting or in-flight commits in the reference design, with one update start per cycle and a one-cycle delay. A full FIFO loses the new history update. It never stalls the core. The detector has its own M11 observation pipeline.
3. At publication, shift the 16-bit gap, late, timely Stride and timely SPP masks. Record the last virtual line, signed clipped step, repeated-step count, times of last commit and gap, previous service and interval, latest gap service and integer moving averages. The update adds the signed difference divided by the power of two specified by the shift, truncating towards zero. Zero initializes from the new sample. Age and latency features saturate at 4,095 cycles.
4. Update histories on the full timeline regardless of gate score, even for controls with a single query port. The one-port control keeps only the earliest eligible tap per aligned core cycle. No waiting for a second score. State is still read from the full committed stream. The common calendar is evaluated in trigger order with equal decision delay. Reservation accounting starts at the trigger and therefore charges in-flight work early.

The [32 inputs](inputs.csv) include low 16-bit source and consumer PC identifiers, line index in page, data width, a low value byte and bit length, feedback, elapsed times, eight-times service divided by mean interval (saturated to 255), relation count and first shift code, and pressure. Value summaries at fill use the first field under the first relation. Raw identifiers are diagnostic inputs. Removing them preserves tagged history. The 28-input probe excludes raw PC and value summaries. The [17-input follow-up](../../analysis/indicator_ablation.py) additionally removes the previous line and step machinery, last-sample features, service ratio, relation form and pressure. It retains event service, smoothed interval and service, ages, outcome history and relation count.

## Learning and evaluation

[State sampling](../../analysis/indicator_state.py) selects positions uniformly without replacement among eligible anchors with a complete 1,024-cycle horizon. Sample selection uses event position and time only. Eight early phases supply 60,000 examples each. Eight later phases supply 120,000 each for prediction diagnostics. The [separate first-gap study](timing.md) uses 60,000 per window. The capacity experiments replay **every event**, including the short censored tails. All data stay in simulated time order within each window. The early and later phases can share code and graph. For algorithm transfer, hold out all graphs of one algorithm from the early fit and score its later windows. The folds cover BC, BFS, CC, PageRank and SSSP. These are correlated research samples, with no independent deployment test.

[Tree probes](../../analysis/indicator_train.py) use CART regression with squared loss, a minimum of 128 samples per leaf and seed 811. The reference allows six comparisons. This gives a readable control with integer splits and a leaf table. It tests the information in the inputs before committing to a neural architecture. A single-input deletion or group deletion refits the tree. Correlated inputs can substitute for each other, and small changes can alter the first split. The results measure the behavior of this learner. Removing the service or interval group also removes the derived ratio. The feedback-mask ablation leaves historical gap timing features in place. The 13-input timing ablation drops age, mean interval, mean service, event service and gap age together.

| Training target | Meaning at this event |
|---|---|
| Gap | Any strictly later Fast gap issued at the selected consumer within the horizon |
| Name | Any addressable contribution before charging latency |
| Fixed / observed | At least one contribution after charging 128 cycles or the target demand's observed service |
| Robust / blended | Intersection or equal-weight mean of those two binary tests |
| Shared credit | Split a dynamic demand's unit credit equally across its timely anchors, sum at the anchor, average the two service screens, cap at one |
| Stall | log(1 + total fixed-screen ROB-head cycles) divided by log(4096), with final prediction clipped |
| Joint | One tree fits gap, fixed, observed, multiple fixed targets and min(4, fixed target count) / 4 |

Scores are rounded to a byte after clipping to [0,1]. The joint score is the rounded-up mean of its two quantized timing scores. The width estimate divides the capped-count prediction by predicted fixed-screen probability, rounded to 1–4. A zero denominator uses one byte unit. The final width can be precomputed at each leaf. The by-trigger control rounds the average capped count among training positives separately at C, P and F. Counts refer to demands, which can differ from the number of distinct missing lines. Other controls use every eligible tap, the current gap at C or last published gap at P/F, and the fraction of gaps in the last 16 updates.

Average precision (AP) groups equal byte scores at one threshold and averages precision over increases in recall. [Probe summaries](probes.csv) average the eight window metrics equally. Brier scores measure squared error against each binary outcome. For targets such as shared credit, a high rank need not mean calibrated probability. [Time bins](bins.md) separately show pooled and mean-window ranks. The timing pass rounds lead and service individually to diagnose the first gap. The action replay compares integer handoff cycles directly with tick deadlines.

For [capacity replay](../../analysis/indicator_sweep.py), first score each early window using weights trained without its algorithm. For each gate and width independently, sweep the byte thresholds in [design.json](design.json). Maximize the mean of the two pooled shares of Fast stall ticks reached with ideal line choice after reservations. Break ties by fewer reserved slots, then higher cutoff. Freeze this setting before scoring later phases with weights fitted to all early data. This objective puts no explicit price on unused energy or traffic. It often prefers permissive cutoffs. Show the full sweep and never set a target selection rate. The separate unseen dense control uses the common calibrated cutoff, so only its weights exclude the algorithm. The transfer AP test needs no threshold.

The second pass tests a smaller feature set, shared credit, gap risk and widths across the same phases. The [paired pass](../../analysis/indicator_compare.py) matches one-port decisions, deadlines and the same exact dynamic loads against unconditional one-port admission. One-tap widening is exploratory. These follow-ups were motivated by earlier diagnostics on these windows. They do not supply another independent test set. A fixed trace cannot measure displaced conventional hits, feedback from new requests, IPC or energy.

## Hardware accounting

[Cost model](../../analysis/indicator_cost.py) · [Logical bits by component](hardware.csv) · [State loss](state.csv)

Start with the M11 compact K = 4 envelope of 39,887 bits. It already contains the M9 detector, observation pipeline, producer tags, eight pending outputs, eight fill snapshots and control. We retain this allowance even at K = 1. A full entry adds 327 bits, including a 64-bit tag, 58-bit line, two 32-bit timestamps, count, step, run, four masks and five 12-bit measurements. The lean entry uses 221 bits. The full feedback FIFO uses 203 bits per update plus pointers. Charge 96 load-queue entries for issue time, measured service, four outcome bits and validity. This size comes from the captured configs. Every measured window fits a 32-bit cycle clock. A continuously running implementation must handle wraparound.

The [exported gate images](gates.json) store left and right child indices, feature index, integer threshold, then output bytes in tree order. Negative child indices denote leaves. A left branch means less than or equal to the threshold. The tree uses a uniform node word with a branch bit, two pointer fields, a five-bit feature index and a 16-bit split threshold, or one byte of score and optional two width bits. The one-port pipeline holds all used feature fields as 16-bit values, one node pointer and valid bit per comparison stage. Each lookup and tree stage retains space for a complete triggering line, address, relation mask, type and validity. A relation snapshot would need revalidation if the detector changes during execution. Unrestricted simultaneous query results are a sensitivity study. Their extra ports and replication are outside the single-port estimates.

A level per cycle gives a six-cycle comparison path after lookup, leaving two cycles inside an eight-cycle decision for feature and output work. This is an assumption. The service ratio in the 28-input probe would require extra arithmetic or an equivalent threshold comparison. The lean path avoids it. The separate with_fixed_step_bytes column adds 516 bytes for 32 last virtual addresses, strides and stability bits on the existing M11 producer tags. The F4 width control needs six more configuration bits if stored explicitly. Additional A/B generation logic, physical bank layout, timing closure, port area and power remain unpriced. The gate does not implement a neural generator.

## Reproduce on Sacramento

Use the recorded M10 capture and [M11 raw graph and issuer](../triggers/methods.md). Temporary streams, sample indices and trained tree images stay in the ignored raw directory. The M10 Python dependency directory used here supplied NumPy 2.4.6 and scikit-learn 1.9.0. The figures can be rebuilt on a workstation using only the result tables.

```sh
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p raw/m12
for name in anchors labels credit state replay infer
do
    c++ -std=c++17 -O3 -Wall -Wextra -Werror -I sim/np_ext "analysis/indicator_$name.cc" -o "raw/m12/$name"
done
python analysis/indicator_data.py --jobs 8
python analysis/indicator_labels.py --jobs 4
python analysis/indicator_state.py --jobs 6
python analysis/indicator_credit.py --jobs 4
python analysis/indicator_train.py --jobs 10
python analysis/indicator_timing.py --jobs 3 --queries 60000
python analysis/indicator_bins.py
python analysis/indicator_sweep.py --jobs 8
python analysis/indicator_ablation.py --jobs 8
python analysis/indicator_compare.py
python analysis/indicator_cost.py
python analysis/indicator_charts.py
for name in labels state replay
do
    c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=undefined -fsanitize-undefined-trap-on-error -D_GLIBCXX_ASSERTIONS -I sim/np_ext "analysis/test_indicator_$name.cc" -o "raw/m12/test_$name"
    "raw/m12/test_$name"
done
python -m unittest discover -s analysis -p 'test_*.py'
python -m unittest discover -s sim/tests -p 'test_*.py'
```
