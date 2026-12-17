# Gate cost, producer discovery and consumer width

[Results](README.md) · [Trial definitions](../../../sim/producer_trials.py) · [Audit and scoring](../../../analysis/producer_results.py) · [Producer discovery](discovery.png)

## What changes in each run?

The parent always runs Stride and SPP. A local MLP can admit a spatial CNN on the recent history of one PC. A separate MLP considers the root and its consumers before allowing a producer read. Completion can reuse an older published grant. At commit the two permissions can produce A, B, both or neither. The two MLPs consume 104 and 144 byte MACs respectively on a fresh invocation. Single-head B uses a learned score during relation discovery. B's fixed lead for a scaled edge is 32 producer strides. A shared root request can feed a list of consumer addresses.

Every test inherits the [earlier completion policy](../routing/advance.json) on each checkpoint and training seed. Changes to gate computation, storage and output width are independent of the number of attention heads. The main experiments retain the L2 destination, eight output slots, the cap of two packets every 16 cycles, actual translation, native Fast and shared compute. The comparison against conventional D32 retains D32's 32 output slots. See the [prior queue experiment](../routing/README.md#does-output-capacity-explain-the-losses) for equal capacity.

### What if we remove the Indicator?

The [previous interventions](../groups/methods.md) ran each network and moved one or both score cutoffs below the smallest representable integer. The [new trials](../../../sim/np_ext/brain_path.hh) separately remove the local gate, the root gate or both. Bypass never reserves the omitted MLP's MACs, reads its weights or waits for its result. A bypassed root still installs a **tag** after commit-side lookup. Early launch requires an older matching tag that has not expired. This retains the timing contract for using a previously established stream. Descriptor eligibility, evidence requirements, duplicate checks, queues and available bandwidth can still block an address.

* Compare open versus parent to test the decision at the same nominal cost. Compare bypass versus open to test the cost of requiring evaluation. Actual work counts can diverge because the earlier decision changes future execution.
* With both gates bypassed, A's CNN and B's relation network still make predictions. The [charged rules](../dual/methods.md) use counts and a geometric rule while keeping the old reservations. **Quick rules** bypass both gates, choose A bins by observed mass at the existing degree with a two-cycle read and use the geometric B matcher without MAC reservations. Verification, feedback tables, root reads and issuance remain active. This is an optimistic latency assumption for the rule logic. Its calibration constants are shared across fits. Reuse one such execution per window for all five paired comparisons.
* The audit checks all three MAC subtotals, each gate reservation, bypass counts, eligible grants and zero MACs for quick rules. A model file can still supply table dimensions, support and lead settings in a rule run. We distinguish this metadata from inference. A declined local plan can train the original feedback state, so opening the local gate also changes subsequent observation opportunities.

### Is a list of two consumers enough?

Each stored entry represents one consumer PC and its published address transform for a producer PC. A dynamic field can generate fewer lines than there are stored consumers. Timely publication, stride, field width, shared distance and actual availability constrain the choices. Reading extra descriptors and pooling the need scores take cycles. A requested child can then merge, drop or be late.

The [all-PC analysis](../../../analysis/producer_fanout.py) fits one transform per observed producer PC, width and consumer PC in each earlier Fast window, using exact byte matches across changed operand values. No later load tunes the transform. Three views describe the later run.

1. **Observed.** Start with the nearest measured load on a chain of uniquely latest register writers. This can follow a base register in place of the index.
2. **Exact parent.** Also require a distinct-PC transform learned in the early window and a matching later byte address.
3. **Extended.** Keep those matches and consider the most recent preceding element of each supported source PC for remaining loads. Assign a consumer at most once to the newest matching element. An address match can be coincidental. Previously unseen relations and changing bases can escape this test.

The [histogram](fanout.csv) counts distinct consumer PCs, byte addresses and physical starting lines per dynamic producer. It separately restricts consumers to Fast gaps or to a common lead. The zero bin includes all retired loads without a qualifying child. For each element, retrospectively give two choices to the two lines with the most observed pending cycles. The remaining cycles indicate how large the opportunity for additional choices could be within this mapping. Recurrence, slack, order and actual savings still require live tests.

Live variants store and allow 1/1, 2/2, 4/2, 4/3 or 4/4 consumer descriptors. This separates the effect of extra capacity from issuing more candidates. Subtract the number of root plans and multi-entry plans from all authorized links to count third and fourth authorizations. A value of two can mean two three-way plans or one four-way plan. It does not imply two extra packets.

## Multi-head discovery

[Training and calibration](../../../analysis/producer_heads.py) reuse the [original B reservoirs](../b/README.md). Each committed consumer generates a query. Each legal producer within the last eight loads supplies a key and a candidate typed transform. The supervision is future exact confirmation on a Fast gap, with null for no useful key. All 16 sampled lags still contribute to the positive denominator. Published relations retain the previous support and per-type leads. The network never sees a future data value or raw PC number.

Two or four heads each project the same eight query and eight key inputs, compare dot products including a learned null vector and normalize over valid keys. The loss is cross-entropy against the arithmetic mean of the independent distributions. Heads vote on the producer and its transform. A scorer can abstain at its calibrated margin. The new inference clips projected values to signed bytes. A 128-entry table and rounded integer division produce Q10 votes. The archived single head uses wider projections and raw dot-product margins. A difference against the archived model therefore includes arithmetic, calibration and head count. The [independent C++ check](../../../analysis/producer_check.cc) compares winners and margins on every exported early and later frame.

The first seed screens 45 configurations. Two heads use dimensions 2 or 4. Four heads use 1, 2 or 4. Learning rates are 0.002, 0.006 and 0.015. Checkpoints use 2, 5 and 10 epochs. Select the margin on complete integer ties and maximize useful-key F1 on the early suffix, breaking architecture ties by MACs and epochs. Retain each head count's winner and fit five seeds. [Parameters](architecture.json) · [Screen](screen.csv) · [Early images](early_images.csv) · [Later check](later_images.csv)

The live [integer implementation](../../../analysis/typed_b.hh) charges the 32 shared lanes. With `n` candidates, `k = n + 1`, `H` heads and dimension `d`, the fresh score costs `9Hkd` MACs. Each serialized head takes `ceil(8kd/32) + ceil(kd/32)` cycles for projection and dots. Multi-head normalization additionally takes `ceil(log2 k) + 1 + k + 11 + 1` cycles per head. This assumes one divider per key including null. Add one cycle for the result. Verification and strict publication follow. The unambiguous refresh shortcut can skip a score. A busy queue can drop it. Packed scorer bytes include the weights and working storage. These estimates omit SRAM organization, energy and physical timing closure.

A's temporal attention scores nearby bins with four past snapshots. The [joint trial](../../../sim/producer_trials.py) places two heads on A and two on B's producer choice with separate weights and shared compute. The [consumer decoder](../dual/README.md) studies another decision, the distance of a producer read. None of these changes the payload computation once B reads a field.

## Selection and validation

All twelve early variants use seed 811 across the same eight checkpoints. Rank by geometric mean IPC, then the worst window and traffic. The [early ranking](early_rank.csv) records a diagnostic that bypasses B's gate. The [selected neural design](../admission/README.md) retains the gate and relaxes its cutoff. We use the eight later windows here for the unchanged parent and a deterministic rule that removes all neural computation. The parent must reproduce its original timing, per-load, demand, fill and ROB hashes. We pair the same rule run with each of five independently fitted neural policies. The [separate equal-delay rule test](../dual/README.md) retains neural timing.

## Reproduce on Sacramento

Start at the study root with the archived routing, B samples, group trials and decoder runs present. The study saves each compiled binary separately. Choose a stable simulator path for the entire comparison.

```bash
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps:$PWD/analysis:$PWD/sim"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl"
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/producer.opt"
python -m unittest test_producer_heads
python analysis/producer_heads.py --jobs 2
python analysis/producer_heads.py --later --jobs 2
python analysis/producer_fanout.py --jobs 1
python sim/check_producer.py
for phase in early later
do
    python sim/producer_trials.py "$phase" --jobs 4
    python analysis/producer_results.py "$phase" --jobs 2
done
python analysis/producer_charts.py
python analysis/decision_report.py
python analysis/admission_report.py
```

## Cross-study ledger

[Common metrics through the decoder study](comparison_dual.csv) · [Per-seed table](comparison_by_seed_dual.csv) · [Logical capacity](footprint_dual.csv) · [Recalculation](../../../analysis/decision_report.py)

Run `python analysis/decision_report.py` after all three live studies. Each row of the ledger uses one system and one scope. The `all` row reports geometric IPC and bytes per thousand instructions relative to each baseline within a seed. We average those changes across training seeds. The win count uses the eight mean per-window IPC changes against D32. One deterministic execution per window is sufficient for Fast, D32 and quick rules.

The `acc` and `timeliness` columns pool Fast and supplemental packets. Accuracy divides useful first uses by issues. Timeliness divides useful first uses by useful first uses plus late merges. The `slow_` columns use only the supplemental packets. Empty ratios have no denominator. Coverage uses all original no-prefetch L2 misses. Recovery restricts the denominator to those misses where Fast was late or missed. Gained, lost and net compare timely outcomes with Fast on the same dynamic loads. The queue and MSHR columns average the measured windows equally. A DRAM byte count includes the short gem5 stats drain and uses the associated instruction denominator.

The hardware ledger starts with the packed fixed-completion system, retains the original control queues, operand space and tags, and changes only known fields. Relation storage scales with the number of stored consumers. Cached and in-flight links scale with the number allowed on a request. Temporal A, multi-head B and the position decoder each add their own state where applicable. The decoder charge includes snapshots of both candidate rows before a MAC reservation. For gate bypasses it deducts the corresponding weight image. The smaller gate changes the image only. Scratch remains provisioned. Quick rules also omit the CNN and B weights. B alone retains the parent's bank capacity in this conservative ledger. The [D32 estimate](../../traversal/hardware.csv) has its own field layout. Compare these as logical capacities above Fast. Port counts, timing closure, divider area, power and the cost of data-dependent address matching would require implementation work.
