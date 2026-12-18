# How A chooses a pointer path

[Results](README.md) · [Architecture](architecture.png) · [Online event path](../../../sim/np_ext/brain_path.hh) · [Hardware estimates](cost.csv)

## What the hardware can see

Suppose a previous walk retired P → Q → R → S → T → U. When P misses again, a prefetcher that needs the new value of P must wait for its return to discover Q. The temporal path can start R, S, T or U while P is outstanding. A changed link makes this guess unreliable. On a first visit there may be no path at all.

Fast runs Stride and SPP independently. Each fit starts from the same Fast+B model as its control. Gate B, producer discovery, attention, the early root, the two consumer slots, issue resources and cache destination are unchanged. A has two kinds of evidence with different lifetimes.

* **Temporal path.** [Path memory](../../../analysis/path_memory.hh) groups consecutive retired references to the same line into a visit. The first three returned values can attest the next transition if a value equals the next visit's starting byte address. The chain stops at an unsupported link or a displacement that will not fit. A matching value is empirical evidence and can be coincidental.
* **Field layout.** The [previous pointer-field predictor](../relay/methods.md#where-does-the-address-come-from) still runs in parallel. It can act on a previously unseen node with a familiar layout. Its 8 → 2 → 1 MLP scores up to two word positions. Actual packet data supplies the address. An ordinary demand can take one step with the existing cancellation on a translation miss. A far jump can seed up to 16 further single-pointer responses. A fork stops continuation.
* **Avoiding repeated work.** The field MLP often sees exactly the same ordered inputs in a list. A [single saved decision](../../../analysis/retain_memo.hh) compares the complete feature bits and candidate count. The saved permission bits refer to positions in the current candidate list. Field indices and pointer values come from the current access. One pending result becomes visible only after completion. A match takes three cycles. A miss adds one cycle to the usual lookup and scoring path. This reuse does not bypass Gate A on a path hit.

Gate A controls temporal jumps only. A gate rejection leaves the other paths active. Request ordering, translation, coalescing, queue limits and changes in future demand timing can alter the effect of every proposal.

## Learning what to retain

The [earlier 1,092-point geometry sweep](../paths/geometry.csv) supplied 256 direct-mapped rows, signed 18-bit line displacements, up to four positions beginning at hop 2, every eligible source and a collision protection interval of 2²⁸ cycles. We kept those settings while changing replacement. The [size diagnostic](distance.csv) also measures 64 and 128 entries without refitting the replacement model.

[Training offers](memory_training.csv) come from the three early inputs. [Extraction](../../../analysis/retain_probe.cc) observes a proposed write before replacement can censor it. Count a recurrence at the next miss to the same 16-bit PC tag and byte address, strictly after the modeled write latency and within a quarter-trace of retired loads. The first matching demand for each proposed line must then appear within 4,096 cycles. Stop early enough that the full label window precedes the calibration split.

A residual load must miss under NoPF, be late or missed under Fast and lack timely Fast+B service on the training reference (fit 811). For a positive example the remaining lead must also cover observed service plus the handoff delay. The 21- and 51-cycle cases represent the old first handoff and the added translation miss cost. These are labels for a recorded schedule. Real queues, contention and altered demand times are measured separately in gem5.

We compared the existing table, [12 additive likelihood variants](memory_selection.csv) and [36 distinct neural exports](alternate_selection.csv). For the likelihood model the target is the fraction of all four possible destinations earning timely credit. For the neural version it is whether at least one target earns credit, averaged over the two delays. Each feature has a one-dimensional tanh network. We varied included inputs, width 2 or 4 and the quantiles that separate priorities. We reused the earlier optimizer settings of 128 Adam steps and learning rate 0.04. Each input program has equal training weight. We averaged the five fits' additive scores before exporting the lookup tables. The temporal scorer and gate still have five separate fits.

[Selection](retention.csv) normalizes unique reach separately for each early input and delay. The best exported policy also has the highest mean among the full grid. It uses path length alone. The neural fit reduced to one bit of priority per row. A full four-destination prefix beats a shorter prefix. Ties use the old stable address priority. An offer for the same key refreshes its state. Expiry removes collision protection. It does not erase an otherwise undisturbed row. With eight queued writes and one publication per cycle, a learned update needs five cycles instead of three. A losing candidate still consumes pipeline capacity. The [live memory check](choice.csv) compares the previous design, exact field reuse alone and the two learned policies with the original gate and scorer.

[Distance analysis](../../../analysis/retain_distance.py) matches the observed age code to possible retired offers with the right address and PC tag. It bounds ambiguity using the write queue, saturation and drops. Source reuse distance counts retired positions from the old source to the new source. Row age counts intervening loads after the final visit needed to form the offer. [Age cutoffs](distance_cuts.csv) suppress old reads without replacing the freed space. A target is lost only if every timely way to it disappears. These counts include the full observed trace. [Frozen scorer replay](reach.csv) also removes queries within 4,096 cycles of trace end to avoid truncated negative labels.

## Gate, score and issue

On an L1 miss, a row hit reconstructs up to four addresses by adding each saved displacement to the current line number. The row uses a 48-bit virtual byte address and 16-bit PC tag in the storage estimate. PC and address never enter the neural networks directly. All networks use only published state.

| Stage | Inputs | Output |
|---|---|---|
| Gate A | Last source service, age, maximum destination service, best and worst stability, prefix length, initial spacing, first candidate's same-page bit and displacement magnitude | One logit for whether at least one temporal candidate could cover a residual demand in time |
| Hop scorer | First six gate inputs, hop number, remaining length, destination service, destination stability, weakest stability through that hop, initial spacing, same-page bit and displacement magnitude | One logit per valid hop |
| Selection | Gate cutoff, hop cutoffs, score order, duplicate mask and degree cap | Zero to four distinct offsets, highest score first, lower hop first on ties |

Stability counts repeated observations of the same displacement at the same hop. Service, spacing, age and distance use logarithmic bins. Inputs occupy four bits. The first spacing is the time from P to Q on the saved walk. Age uses the path construction time. Scores and counters update from distinct events. Weights never change during simulation.

**A1** starts a two-unit GRU at zero on every lookup and scans valid hops from near to far. Reset and update gates decide how much earlier hop evidence to keep. **A2** projects the six source features into one query. A shared projection of each 14-feature token gives a value and a key. Softmax over available hops gives a weighted context. Each value uses that context to modulate its own score. Two heads split the same hidden width and share the normalization hardware. The temporal table carries long-term dependencies across lookups for both designs.

[Other scorers](../../../analysis/retain_nets.py) include an independent MLP, CNN, residual block, dilated TCN, RNN, LSTM, one- and two-head self-attention, message passing along the saved chain and a recurrent encoder–decoder. All see the same saved path. Self-attention can see the whole historical path, including positions farther along that path. None sees future execution.

## Selection and validation

Use early repeated-list, hash-chain and tree inputs. Fit on the first three quarters and calibrate on the last quarter. Exclude any training query whose label horizon crosses the split. The lookup replay starts empty and sees recorded callbacks. The live simulator warms state and can see speculative activity.

* [240 gate fits](gate.csv) vary 6 or 9 inputs, widths 2, 4 and 8, 48 or 128 optimization steps, rates 0.01 and 0.04, two timing labels and five initializations. The selected 9 → 4 → 1 gate uses the 21-cycle label. The six-input alternative reached 0.84342 versus 0.84500 with nine. This is a small difference. The best six-input model used 56 MACs instead of 40.
* [1,560 scorer fits](sweep.csv) repeat the width, optimization, label and seed grid across 13 families. Use binary cross entropy on timing eligibility at the path's estimated latency or average its targets with the 30-cycle slower case. Valid positions share equal total weight per input. Neither ROB wait nor intervention results enter training. For nine additional families the first pass used rounded activations with floating-point rescaling and approximate timing. For MLP, GRU and both cross-attention models it used the deployed arithmetic. [Selected settings](selected.csv) fix model widths, labels and optimization settings before the [integer calibration](integer.csv). The latter recomputes actual model costs, cutoffs and degree for all 65 images.
* Cutoffs use the minimum and 10th, 25th, 50th, 75th and 90th percentiles of observed scores. Search both thresholds and caps 1–4 jointly per fit. Each later slot adds the existing four-cycle issue spacing. For each input the score is (unique timely targets with a translation hit + unique timely targets with a translation miss) / (proposals + distinct targets reachable at 21 cycles). The reported score averages the three inputs equally. The two translation cases are equally weighted here. The simulator uses actual translation outcomes. The chosen cap is four for the GRU, MLP and single-head cross-attention models. Actual degree varies with gate, rank and path length.
* [Timing replay](timing_effects.csv) holds scores and choices fixed while changing only modeled handoff time. Another pass opens only the gate veto while still charging the gate. The latter changes proposals and rank work. This is a diagnostic on recorded timing. [All models](all_models.csv) use fit 811 on all three full training windows for a separate IPC check. The five-fit evaluation compares GRU, single-head cross-attention, the highest scoring early integer model (MLP) and the highest IPC in the one-fit screen (CNN). Single-head cross-attention surpassed two heads in early score and early IPC. No later input changes a model or cutoff.
* We used seed IDs 811, 1627, 3203, 6419 and 12829. The original 12 windows and a previous confirmation tree are development inputs. The 114,688-node list and 393,216-node tree are new sizes and permutations of existing programs. These test instance transfer within those programs. They do not establish performance on unseen algorithms.

## Hardware ledger

The [ledger](cost.csv) charges 7,782 B for the [prior table and buffers](../paths/methods.md#how-much-hardware), 683 B for the field mechanism, 87 B for learned replacement, 21 B for field reuse and 52 B for Gate A. Add one scorer image and scratch area. B and shared state add the existing 33,000 B. The field reuse estimate uses two 68-bit records and one 32-bit publication time. Learned replacement includes ranks on all resident and pending rows, signed tables, boundaries and pipeline state. Only one scorer is present in a proposed design.

With 32 MAC lanes, eight activation lanes and four decoded offsets per cycle, the first four-hop handoff costs 2 lookup + 1 decode + 6 gate + scorer latency + 5 address, translation and filter cycles. The scorer reserves the shared engine for its entire modeled latency. Nonlinear tables, dot products, serial recurrence and softmax are reflected in these estimates. Real requests can wait for the field decision, translation, queues and arbitration. Results model timing in gem5 and packed storage. They exclude RTL timing closure, wiring, extra SRAM port area and measured energy. Lookup tables are charged once. The existing core and cache costs are excluded.

## Do old rows affect actual runtime?

We added a [post-hoc test](../../../sim/retain_age.py) after inspecting the age distributions. The longest of the three diagnostic cutoffs is 65,536 retired loads since the offer. This is an intervention threshold only. A simulation-only counter hides a matching entry after that age. No state gets invalidated. Eligibility and updates still follow the same policy, though changing the demand schedule can change subsequent history. This intervention also suppresses any continuations that depend on the hidden jump and frees its resources.

We ran the masked version on the two new inputs with GRU and on the new tree with cross-attention. A separate unmasked rerun on the intervention build checks the first fit for each pairing. Cycles, per-load outcomes and pending times must match the reference. [Effects](age_effects.csv) compare all ages against masked for each of five fits. This checks the system-level contribution of allowing those reads on the chosen programs. It cannot isolate learned replacement from the rest of the path mechanism or identify a critical individual load.

## Reading the measurements

Each x86 O3 run warms for 500,000 instructions and measures 2,000,000. Control manifests bind checkpoints, executable stamps and model checksums. The [validator](../../../analysis/retain_results.py) checks the B descriptor, committed PC and address order, per-load ROB totals and the archived control identities. The first fit of the previous A runs again on all 15 inputs. Cycles, demand outcomes and pending time per load must match. The [expanded dispatcher check](build_check.csv) repeats the previous A and GRU on the early tree.

[Per-fit rows](live.csv) and [means](effects.csv) compare each policy to Fast+B for that fit. Old refers to Fast+B with the previous field and temporal A. IPC ratios use matching instruction counts. Means are arithmetic means of paired changes. SD is the sample SD across fits on fixed programs. Pooled packet accuracy divides useful first uses by issued prefetches. Timeliness divides useful by useful plus late first uses. Coverage counts timely loads among the fixed NoPF misses. Gains and losses compare identities in that same cohort. Several loads can use one line. Local packet utility measures a different population. ROB pending totals quantify observed waiting. They cannot assign causal cycle savings or prove the network identifies critical loads.

## Reproduction on the prepared host

Begin in the study directory after [the previous field study](../relay/methods.md#reproducing-the-study), including its live controls, path traces, B images and workload binaries. The repository carries the sources, small deployment images and numerical results. The prepared machine also has the raw captures, build products and checkpoints. These are required for verification. Job counts affect host scheduling only.

```bash
source sim/env.sh
export PYTHONPATH="$PWD/analysis:$PWD/sim"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NP_LOG_ROB=1 NP_LOG_OUTCOMES=1 MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl"
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/admit.opt"
python -B sim/retain_inputs.py
python -B analysis/retain_memory.py
python -B analysis/retain_alternate.py
for t in memory memo
do
    g++ -std=c++17 -O2 -Wall -Wextra analysis/test_retain_$t.cc -o raw/brain/retain/test_$t
    raw/brain/retain/test_$t
done
g++ -std=c++17 -O3 -Wall -Wextra analysis/test_retain_net.cc -o raw/brain/retain/wide_net
for t in export sequence extra graph
do
    python -B analysis/retain_$t.py raw/brain/retain/wide_net
done
python -B analysis/retain_nets.py
python -B analysis/retain_fit.py --jobs 12
python -B analysis/retain_integer.py
python -B analysis/retain_timing.py
python -B analysis/retain_distance.py --jobs 3
python -B analysis/retain_replay.py

# Use one simulator from the final source for a clean rerun.
NP_HOLD_BUILD=1 bash sim/build_gem5.sh 6
export GEM5_BIN="$GEM5_ROOT/build/X86/gem5.opt"
unset RETAIN_EXTRA_BIN
# To audit the original run directories instead, use the two preserved images.
# export GEM5_BIN="$CACHE_ROOT/.runtime/brain/retain.opt"
# export RETAIN_EXTRA_BIN="$CACHE_ROOT/.runtime/brain/wide.opt"

python -B sim/retain_runs.py memory --arms previous memo rank neural
python -B sim/retain_runs.py summarize --arms previous memo rank neural
python -B sim/retain_runs.py architecture --arms gru cross cross2 mlp
other="resnet cnn tcn gnn rnn lstm encdec attention1 attention2"
python -B sim/retain_runs.py memory --arms $other
python -B sim/retain_runs.py summarize --arms previous mlp gru cross cross2 $other
if test -n "$RETAIN_EXTRA_BIN"
then
    python -B analysis/retain_build_check.py
fi
python -B sim/retain_runs.py verify
python -B sim/retain_runs.py test --jobs 10 --arms gru cross mlp cnn
python -B analysis/retain_results.py --arms gru cross mlp cnn --jobs 3
export RETAIN_AGE_BIN="$GEM5_BIN"
# On the original machine use the build with the intervention hook.
# export RETAIN_AGE_BIN="$CACHE_ROOT/.runtime/brain/age.opt"
python -B sim/retain_age.py --jobs 3
python -B sim/retain_age.py --summary
python -B analysis/retain_plots.py scheme memory networks runtime age
python -B analysis/retain_summary.py
```

The archived two-build comparison uses the original simulator for GRU, MLP and both cross-attention kernels. The second simulator adds dispatch for the nine other kernels. For a new build the job paths will differ because the run key includes binary identity and file timestamps.
