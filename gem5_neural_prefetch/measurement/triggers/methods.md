# M11 protocol and reproduction

[Results](README.md) · [Prior measurements](evidence.md) · [Sweep parameters](design.json) · [All profiles](options.csv) · [Per-window measurements](windows.csv)

## 1. What earns credit

Use all 16 [M10 Fast B2 captures](../warnings/captures.csv) from Sacramento. Each window measured 20M instructions after 5M of warmup on the same 4 GHz x86 O3 core. Stride and SPP were running. M11 replays these recorded executions. It sends no new requests to gem5. A *gap* is a committed load with an L2 demand miss or a late prefetch merge observed by commit, as in [M10](../warnings/README.md). Weight is the positive part of data-return tick minus ROB-head tick. The [extraction ledger](extraction.csv) verifies stream hashes and M10 counts. Only Fast addresses, values, history and times enter the action generator.

Match a load to its NoPF and M9 D32 counterparts by ordinal after identity checks. The D32 residual flag uses the original NoPF L2-miss cohort and the recorded D32 outcome. It stratifies the evaluation only. We cannot transfer a leader's timing to the other run. In particular, the complement of that flag includes loads outside the original cohort.

The [split analysis](split.csv) joins each load to S6 demand misses and S7 late merges by sequence within the same execution. Physical offsets and S6 virtual addresses distinguish the second line, including page boundaries. First-only, second-only and both-line gaps carry one, one and two required fragments respectively. For each fragment the trigger must be strictly after the previous committed demand issue to that virtual line, strictly before this issue and within the 1,024-cycle horizon. The first ordinal wins a same-tick tie. Any intervening load, even a hit, blocks reuse. Credit the demand once if **all** required fragments qualify. This single-address-space test omits stores, physical aliases, speculative loads absent from the trace and cache retention.

## 2. What was visible at a trigger

The [event builder](../../analysis/trigger_events.cc) merges fills, data returns and commits in that tie order. Each window starts with empty state. It reuses the [M9 detector](../../sim/np_ext/m9_detector.hh) on Fast committed loads with one update per cycle, a 64-cycle maximum wait and four cycles to publish. A relation becomes available strictly after publication. There were 870 skipped updates. A separate 32-entry tagged stream table tracks PC, previous VA, physical page, width, latest value and stable step. It updates in commit order. No offline relation bank, future producer value or NoPF value enters a decision. Relations indicate address correlations, with no guarantee of a true register dependence.

| Tap | A · Direct line | B · Exact transform or plan |
|---|---|---|
| C · Consumer commit | Use the current VA and recent pages to forecast a later load at this PC. | Read the latest matching committed producer of an active incoming edge. Also test a wait for a stepped root. |
| P · Producer return | Use the returning load’s VA and recent pages for a later load at a published consumer PC. | Forward the returning scalar through a matching outgoing edge. Also test a stepped root. |
| F · Conventional L2 fill | Only the recent virtual pages are available. The physical response has no trusted virtual PC or VA. | Apply a published transform to naturally aligned fields. Require a tagged producer of matching width on the same physical page. |

A uses signed offsets up to 64 lines from an available anchor, excluding zero, or any line on a page in the last four committed load positions. These positions can repeat a page. C includes the current load. P and F see only earlier commits. The `common` control restricts A to the same recent-page vocabulary at all taps, with a visible matching relation to the target PC. This further restricts eligibility. Differences across taps reflect trigger availability, address information and time together.

B uses the integer transformations and widths of M9. A scalar or field must name both the target virtual line and the relation's consumer PC. C and P may also arm one exact same-page field at a stable producer step of 8, 16, 32 or 64 instances. A one-shot plan binds the first subsequent **conventional** response for the predicted physical line. It fails if the plan was not ready when that response arrived. The field is used only after arrival. These plans do not fetch a speculative root or recursively initiate more traversals. M9 already measured the full active traversal engine. This choice isolates the value of waiting on traffic Fast generated anyway. `fields_k` limits the first k aligned positions per relation. It differs from choosing k outputs across all fields.

P uses observed return ticks from eventual committed loads, including forwarded values with valid timing. A physical implementation also sees wrong-path activity. F uses S6 and S8 matching in order, with only hardware prefetch fills in this Fast-only execution. The detector has no BTU outcome feedback here.

## 3. How time and issue slots are charged

In the [scorer](../../analysis/trigger_score.cc), round each trigger up to a core cycle. Pay two lookup cycles, the selected decision latency, address work, translation and one handoff cycle. A pays one address cycle. B pays two for a scalar or 10 + 2 for a field. A stepped wait also requires two cycles to form the root and resumes on its actual fill. Service must finish by the issue tick. The reference costs 151, 152 and 162 cycles for A, scalar B and field B, including the assumed 128-cycle service. Translation takes 3 or 33 cycles. Individual TLB outcomes are unavailable. `observed_service` substitutes the target’s recorded demand service on the label side. `any_preissue` removes the timing costs and gives credit for a name visible before demand issue.

The experiment has three distinct interpretations.

1. **Ideal address selection.** Allow all legal candidates, then test each demand's lead independently. The six-bit masks in [patterns](patterns.csv) use A and B in order at C, P and F. Both masks must intersect a selected combination. An `either` demand is individually reachable by A and by B. A `mixed` demand needs both. The oracle knows which output to choose.
2. **Fixed choices.** At C follow the current stable stream to its next distinct line. At P try the first linked consumer's stable stream. At F try the last committed stream. These A rules may step beyond the recent pages. Fixed B takes the first K distinct legal scalar or typed-field lines in detector slot and field order, one cycle apart, without a root wait. The choices precede target matching. All [raw proposals](fixed_actions.csv) count including failures. This control has no queue or bandwidth cap.
3. **Greedy resource packing.** Use ideal candidates with advance knowledge of deadlines and reserve all [observed Fast handoffs](issuer.csv) in their aligned 16-cycle epochs. A later squash gives no refund. Disallow the first partial epoch. In trigger order, take the earliest demand first, A first on ties, and schedule up to K distinct timely fragments. Spend one activation token per successful launch, earning one per N committed loads with a four-token burst limit. The reference has N = 10, K = 4, initiation interval four cycles and 32 pending lines. Space outputs one cycle apart. A launch prevents a new one for at least the larger of its output count and the initiation interval. Reserve the earliest remaining eligible handoff, at most one new line per cycle and two total Fast plus supplemental handoffs per epoch. Keep a pending entry until that handoff. A failed line can be tried again by a later trigger. The queue can hold individual fragments even if the whole demand ultimately fails. The deadline counter counts failed slot searches only. This is one feasible packing under these assumptions. It is neither an optimum nor an online policy. Future credit reservations and absence of false alarms favor the scheduler. Port arbitration, translation conflicts, demand interference, MSHR saturation, bandwidth feedback and cache pollution require a closed-loop experiment.

## 4. Hardware scope and replay

[Packed state](hardware.csv) reuses M9's 1,940-byte detector and 402-bit job format. We charge 65 observation slots and four pipeline stages, a stream table, pending outputs, virtual pages where applicable, snapshots for outstanding fills and the M9 control allowance. The snapshot estimate allows one per initiation interval through lookup, decision, read and output. The compact option keeps PC, PPN, width and valid per tagged stream. Exact scalar values flow from the return. It omits the page directory and delayed plans. These estimates exclude neural weights, neural activations, the existing caches and prefetchers, additional translations, physical ports, array alignment, layout, timing closure and energy. The oracle, scheduler calendars and traces have no proposed circuit equivalent.

Run inside `gem5_neural_prefetch` on Sacramento with the M9 and M10 inputs. Intermediate binary records live under `raw/m11`. Each execution regenerates the derived files.

```sh
source sim/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl"
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
nice -n 17 python analysis/trigger_extract.py --jobs 7
nice -n 18 python analysis/trigger_split.py --jobs 7
nice -n 17 python analysis/trigger_issuer.py --jobs 3
for part in events score; do
    c++ -std=c++17 -Wall -Wextra -Werror -O3 -I sim/np_ext analysis/trigger_$part.cc -o raw/m11/$part
done
python analysis/trigger_options.py
nice -n 17 python analysis/trigger_replay.py events --jobs 10
nice -n 17 python analysis/trigger_replay.py score --jobs 11
python analysis/trigger_rollup.py
python analysis/trigger_pairs.py
python analysis/trigger_cost.py
python analysis/trigger_charts.py --pdf measurement/triggers/Trigger-Timing.pdf
python -m unittest discover -s analysis -p 'test_*.py'
python -m unittest discover -s sim/tests -p 'test_*.py'
c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=undefined -fsanitize-undefined-trap-on-error -D_GLIBCXX_ASSERTIONS -I sim/np_ext analysis/test_trigger_replay.cc -o raw/m11/test_replay
raw/m11/test_replay
```
