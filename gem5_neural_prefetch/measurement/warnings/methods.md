# Measuring advance warning in gem5

[Combined Conventional study and Level 3 protocol](README.md) · [Stride diagnostic and original figures](stride_study.md) · [Demand patterns](failures.md) · [M9 reference](../traversal/results/README.md)

## What the processor could see

We restored the same 16 GAP checkpoints on Sacramento. Each Fast B2 execution warms up for 5M instructions and measures the following 20M. Fast uses L1D Stride and L2 SPP with at most two combined handoffs per aligned 16 cycles. The two structural checks use a 0.5M warmup and 2M measured instructions. The simulator is the same 4 GHz x86 O3 machine as in M9.

The new [Stride tap](../../sim/np_ext/np_m9.cc) observes the native calculation at the L1D prefetcher, before its queue drops or merges addresses. A lookup reads the old entry without touching replacement state. The simulator performs the ordinary calculation once. We record the resulting step, confidence, count and first candidate. The tap has no issue authority. The optional flag defaults to off. No upstream gem5 file changes.

Each row of `m5out/stride.u64le.gz` has thirteen 64-bit little-endian words in this order.

| Fields | Meaning |
|---|---|
| tick, seq, PC, address | Observation tick, native request sequence if present, PC, line-aligned physical byte address |
| last, step, confidence, flags | Previous address, signed stride in bytes, prior confidence and four flags. Bits 0–3 denote resident, write, above threshold and line mode. |
| new step, new confidence, degree emitted, first address, context | State after the calculation, candidate count before queue filtering, first candidate if present, and table context |

Stride in this configuration uses physical lines, degree four and distance zero. It sees a filtered sequence of cache notifications including speculative accesses. A repeat of the same cache line leaves the native stride unchanged. Ordinary hits often cause no notification. These details matter when a stream appears to change.

The [GAP ledger](captures.csv) and [micro ledger](micro.csv) give per-stream SHA-256 digests. For every window, capture start/end ticks, committed uops, load counts, address and load-value hashes match M9 Fast B2. The program also compares compressed bytes of S4, S6, S8, S7 and S10 against those retained from M9. The neural probes use S1 and S2 recorded on **this Fast execution**. NoPF supplies the common L2-miss cohort. We join runs only after checking their committed load identities, and join within an execution by request sequence. We never substitute NoPF values for Fast values.

## The event being predicted

**Native warning.** A trigger is a read that matched an existing, confident stride, advanced to a distinct line and generated at least one candidate. Within the same PC and requestor context, look ahead to the first observation that ends this sequence of qualifying steps. Ignore repeated lines. A qualifying break must be a nonmatching read with a continuous prior address, an active prior confidence, a committed load owner and a recorded demand issue. A write, replacement, or unowned interruption ends the run without awarding a positive. The target is the first differing step. Other candidates may still be useful. A first mismatch is not a declaration that all four candidates were wrong.

The trigger uses only information available at its native notification. Earlier retired context must have a strictly smaller commit tick. We exclude unresolved tails from scoring and report eligible triggers separately in [native.csv](native.csv). In particular, test activation rates are rates on scoreable triggers. The last partially observed runs cannot supply complete labels.

For this Stride diagnostic only, **Level 1** observes the mismatch itself. That feedback can help later accesses. It cannot warn of its own demand before issue. **Level 2** uses the PC's address, interval, run and confidence history. **Level 3** adds observable context from other instructions and tries to warn before the demand issues. To isolate the benefit of context, both E3 and E7 attempt the same early label. A positive label requires

```text
first break at a distance of 1 through H distinct observations
and trigger tick < first issue tick of that demand
```

H is 1, 8 or 32. The eight-step comparison is the middle operating point chosen before fitting. The stricter joint target also requires a Fast B2 gap, defined as a late merge or a repeat miss for an original NoPF L2 miss. The gap can persist in the D32 table arm. We count that overlap separately. No future issue time, eventual commitment, target address or retrospective relation enters the features.

**Broader control.** At the commit of a uniformly sampled load, forecast a gap at exactly the first, eighth or 32nd subsequent committed load at that PC. Include PCs without a stable stride. The future load must issue after the query. Targets already issued count as negative examples. We sample one sixteenth of trigger positions without replacement before attaching outcomes, discard right-censored positions, and retain that sample across models. At each distance, no two anchors identify the same target. Lead and stall fractions for this control use its own sampled targets. Its trigger, horizon and denominator differ from the native task.

## Input experiments

The [feature builder](../../analysis/warning_extract.py) creates two compact probe tables under the ignored raw directory. E0 through E7 are cumulative. A second series drops one group at a time from E7 at H=8. After seeing the 32-load result, we repeated the commit-side ablation at 32 as an exploratory check. Each row uses one record of retired context, plus the immediately preceding load. The probes deliberately test limited information rather than a full neural encoder.

| Probe | Group added | Observation |
|---|---|---|
| E0 | PC | Low 16 PC bits |
| E1 | Address | Current and previous line within a page and signed delta |
| E2 | Timing | Current and previous interval, previous delta, run length |
| E3 | History | Native pre/post confidence and recent mismatches. At commit, use completed current and previous service times and recent delta changes. |
| E4 | Semantics | Operation class, width, source count and whether the preceding uop is control |
| E5 | Values | Current and preceding low bytes, bit length and change bit when valid |
| E6 | Cross-PC | Two recent PC tags, same-stream bit, recent page offset and age |
| E7 | Dataflow | Presence and a 16-bit signature of a recent different-PC register writer to a source of the context load |

Here "current" in E4–E7 refers to the latest available retired load. On the commit control it is the triggering load. Its age and same-stream bit are then constant. Writer history looks back 16 committed uops through the captured integer operands. It is a local proxy with possible aliases, not a full dataflow graph. E6 and E7 contain PC information even if the explicit query PC is removed. A small ablation effect cannot rule out a richer encoding.

## Evaluation protocol

* Fit on the eight earlier windows. Test on the eight later windows. One input graph and program pair contributes a single region to each side. For kernel transfer, remove all earlier windows of the algorithm under test, including both graphs when available. Other algorithms can share the same graph. This is a transfer check within this suite.
* Use a small histogram gradient-boosted tree classifier as an offline diagnostic. Each fit sees up to 40,000 uniform positions per training window. The fixed probe has 32 boosting rounds, learning rate 0.12, 128 bins and up to seven leaves per tree. Compare three, seven and fifteen leaves for the native E3 and E7 cases. The two reference scores are a random ordering and lower native confidence first. The same seed fixes sampling and breaks ties independently of labels.
* `rank` takes the top fraction of each held-out window for an equal-budget diagnostic. It requires the test score distribution. `frozen` applies a single cutpoint and tie fraction calibrated for 10% on the sampled training scores. No later scores determine this cutpoint. The activated fraction on held-out data can drift. Native query rates and load-commit rates have different denominators.
* Average precision (AP) credits tied scores as a group. We average AP equally over the eight later windows, assigning zero for an empty positive set. Precision, recall and stall shares pool counts. Native `hits` and `positives` count warning rows. `distinct` and `useful` credit only the earliest pre-issue warning per target. Useful here means the target also belongs to the Fast gap cohort. `unique_recall` uses all first breaks, including those already issued. `reachable_recall` uses distinct gap targets with at least one early trigger. Joint AP is reported for all models, including the one trained on the joint label.
* A demand's weight is its measured Fast delay from reaching the ROB head until data return, clipped at zero. An early warning earns the demand's weight at most once. Test 0, 4, 8, 16, 32 or 64 decision cycles and 64, 128 or 256 additional cycles. The middle example reserves 144 cycles total for decision, waiting, translation, service and any field processing. It is a sensitivity point. `service_room` also checks 16 cycles plus observed demand service time. Neither estimates actual learned prefetch latency. A warning has yet to produce an address, translate it, win arbitration, or improve IPC.

## Hardware interpretation

E7 presents 26 scalar inputs. The training arrays use float32. Those host arrays and the offline trees are not the proposed on-chip design. As a sizing example, the eight recent mismatch bits, an 8-bit saturating run count, a previous 16-bit interval, a 16-bit previous delta and a 32-bit last timestamp would add 80 bits per native entry, or 640 B across 64 entries before ports and alignment. The probe uses unclipped history. A compressed implementation must remeasure loss from saturation and aliasing. The existing Stride table already holds its address, confidence and stride. Writer tracking, context registers, feedback, model weights, issue state and computation would be additional costs. This study measures information and lead time, not the latency or area of a fitted circuit.

## Reproduction

Run in `gem5_neural_prefetch/` on Sacramento with the M9 baselines and checkpoints present. The capture helper validates existing runs and stores new ones under `raw/m10/`. Keep the simulator build and Python dependencies inside the project. The failure breakdown writes a new comparison directory. Use a fresh recheck path on each repeat. The remaining analysis scripts regenerate their tables in this directory.

```sh
source sim/env.sh
export MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bash sim/build_gem5.sh 10
python sim/warning_capture.py --micro --jobs 2
python sim/warning_capture.py --jobs 16
nice -n 19 python analysis/warning_failures.py --workers 3 --out raw/m10/failures/recheck
cmp raw/m10/failures/recheck/failure_summary.csv measurement/warnings/failure_summary.csv
nice -n 18 python analysis/warning_extract.py --micro --jobs 2
nice -n 18 python analysis/warning_extract.py --jobs 3
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
python -m unittest discover -s analysis -p 'test_warning*.py'
nice -n 18 python analysis/warning_probe.py --jobs 7
nice -n 18 python analysis/warning_control.py --jobs 5
python analysis/warning_charts.py
```

The measured environment uses Python 3.11, NumPy 2.4.6, Matplotlib 3.11.2 and scikit-learn 1.9.1. To prepare a fresh analysis directory in the same gem5 virtual environment, install the following packages with `python -m pip install --target "$CACHE_ROOT/.runtime/m10/deps" --no-deps` before exporting PYTHONPATH. The existing simulator environment supplies NumPy and Matplotlib.

```text
scikit-learn==1.9.1 scipy==1.17.1 joblib==1.6.0 threadpoolctl==3.8.0 cloudpickle==3.1.3 narwhals==2.31.0
```
