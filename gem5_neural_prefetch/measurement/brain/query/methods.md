# Query-conditioned pointer prefetching in gem5

[Results](README.md) · [Diagram](architecture.png) · [Earlier temporal A](../retain/README.md) · [Live implementation](../../../sim/np_ext/query_path.hh)

## What was fixed before training?

The same Stride and SPP configuration remains active. The [previous MLP path](../retain/methods.md) is the starting point for A. A hit on a known path can still activate the original jump network, and a returning cache line can still trigger its field predictor. The independent gate, producer discovery, weights, early root and consumer logic of B are the same in every paired model. No A and B embeddings are combined. Both clients contend for the existing neural engine, translation pipeline and L2 issuer.

A second trigger on A tests whether a stream of returned values is informative about subsequent branches. This new trigger has its own lead MLP. The previous temporal gate sees the same nine features as before. The extension does not change the meaning of a previous row or require a previous jump to succeed.

## How does the hardware find the key?

The [detector](../../../analysis/qdiscover.hh) consumes a retired PC, byte address, load width, value and timing. No benchmark names, node offsets, graph metadata, pre-declared load PCs or query boundaries are inputs. Discovery does make explicit hardware assumptions.

1. Match full PCs in a 16-entry associative stride table with rotating replacement. Two identical nonzero address differences of at most one page on aligned 64-bit loads can start a candidate. Store the returned word as a possible key. One stream owns the walk history. A change of owner or stride clears the previous layout. The implementation can miss interleaved queries and keys produced solely in registers.
2. Combine consecutive accesses to the same 64-byte line. Keep the first three aligned words and their positions. When a word points into the next visited line, record a possible edge. Line equality accommodates a node base and a different first field. It can also accept coincidental matches. An unrelated line ends a chain. A repeated first parent line provides a root. Root changes invalidate field evidence.
3. For each of up to 24 positions along a chain maintain up to four observed pointer offsets. Sort by word position. Per offset, keep two 64-bit masks describing which candidate-key bits have always been zero or always been one, using a fixed mask and its one-valued subset. Each observation removes inconsistent bits. Only bits that remain constant within each field and differ between fields can discriminate choices. There is no supplied bit order, shift width or fanout. Detection currently targets stable associations. A noisy relation can exhaust a mask, and a fifth distinct field disables that level.
4. A launch is eligible after two stable roots and discriminating evidence with at least two fields at the first two levels. The detector sees committed observations in order through an eight-entry pipeline with three cycles to publication and at most one publication per cycle. The [offline collector](../../../analysis/query_examples.cc) uses the same transition logic in retirement order before adding each edge. Recorded traces have no width column. Extraction treats an aligned word as 64 bits. Live inference checks actual widths and charges drops and delay.
5. At the configured depth, union the current selector masks of earlier levels. XOR-fold the masked key to index a tagged prefix table. The target is the line reached by the executed traversal. A mask change clears the prefix table. A hit starts at that saved node. A miss uses the observed root. All builds support the root-only diagnostic.

The detector is a small online association mechanism. It learns from observed word and address equality. The neural field scorer receives the resulting evidence. The experiment cannot attribute discovery of each key bit to attention.

## Neural inputs, labels and outputs

**Gate A for the new trigger.** Eleven historical features describe the previous and smoothed intervals, current key service, previous peak node service, previous length, first-level fanout, selector-bit count, minimum field support, root stability, stride magnitude and second-level fanout. A twelfth feature encodes the proposed lead. The hardware shares the eleven-input projection across six actions, adds the lead term, applies ReLU, and compares six logits. Skip if all fall below the calibrated cutoff. The six options are the current key or a read 1, 2, 4, 8 or 16 strides ahead. A positive choice predicts only the **address** of a key. No branch prediction for that query begins until the actual value returns.

Training uses future executions as labels only. For each eligible launch compare the scheduled arrival with the target load's first observed issue under Fast. Residuals are original NoPF misses that Fast and Fast+B failed to serve in time. A positive lead must reproduce the recorded future key address. The label charges 12 cycles of initial work, five cycles and measured service for each future key, and 23 cycles plus observed service per followed edge. Average with an additional 30-cycle initial delay. These are reference costs from the prior experiments. The label grants correct edges and counts potential launches independently. Multiple decisions can point to the same future query. Only live results include actual branch decisions, changed issue times, duplicates, translation and contention.

The [gate sweep](qgate.csv) compares raw timely count and timely count per modeled read. Validation maximizes twice the gain divided by the sum of available gain and attempted reads with equal weight per training program. The live fixed-lead interventions retain the MLP's compute and override the selected lead. They isolate changes in scheduling while leaving gate cost in place.

**Field selection.** Each position produces up to four 14-nibble tokens in word order. Six shared features encode fanout, clipped depth, two small projections of the current discriminating bits, count of such bits and minimum support. Eight per-field features encode word position, log frequency, capped count, bit agreements and conflicts, agreement fraction, previous selection and the strongest competing agreement. Only observations from earlier events enter these features. The target is the field whose actual returned pointer names the next observed line. Unknown target fields are excluded from fitting. [Discovery counts](discovery.csv) and [independent replay](association.csv) report what is lost before scoring.

Single-head cross-attention projects the six shared features to a query. Candidate projections supply keys and values. Softmax over the available fields gives a context that modulates each token before its logit. Two heads share width and serialize normalization. Self-attention lets each field query the others. A recurrent encoder–decoder reads the ordered field list twice. An independent MLP scores the same tokens. All variants select a single existing field at a fork. A one-field path uses the sole observation. Missing or ambiguous evidence without a usable mask ends the walk with a terminal line request. The field address is the current node line plus eight times its selected word. Only returned data can provide the next pointer.

**Training.** The [two fitting programs](../../../sim/query_inputs.py) vary branching factor, key order, field offset, permutation, allocation and key seeds. Train on the first three quarters of each recorded load window, validate on the last quarter. Gate examples stop before the split if their future query range crosses it. Field examples apply their label only when the observed edge closes. No held-out input changes weights or cutoffs. Both networks compare widths 2, 4, 8, training lengths 48 or 128 and learning rates 0.01 and 0.04. Five initializations use 811, 1627, 3203, 6419 and 12829. All training runs on CPU. State is causal in gem5 and weights are fixed.

The [field fitter](../../../analysis/qfield.py) balances the two groups in minibatches of 512 and uses equally weighted binary cross-entropy over valid fields. [All fits](field_sweep.csv) are ranked within each family by average integer top-1 across groups and seeds. Break ties by lower four-field latency, MACs and image size. [Export checks](field_selected.csv) compare all four logits in Python and C++ for all validation events and all selected fits. [No-key retraining](field_no_key.csv) zeros columns 2–4, 9–11 and 13, with identical example draws. A separate [random-key experiment](../../../analysis/query_verify.cc) substitutes independent values at the start of each detected stream event before updating any field. It leaves actual node addresses and observed pointer contents intact. These tests measure the key information available to a selector.

## Live timing and selection

[The launcher](../../../sim/query_runs.py) appends the new configuration to the unchanged prior MLP model descriptor. A demand-committed stream event waits behind the three-cycle observation queue. The [gate](../../../analysis/qgate.hh) uses 46 MACs and eight cycles for six possible leads. The field choice uses the [integer scorer](../../../analysis/qfield.hh) with a modeled cost that depends on the valid field count. For cross-attention it is 92 MACs and 29 cycles at two fields, or 172 MACs and 35 cycles at four. These are per decision. A real walk can make several decisions. The shared neural engine has 32 MAC lanes and eight activation lanes. A pending field reservation occupies the engine for its modeled compute time. Formation of the field address adds three cycles. A queue miss or translation miss adds time. Real words are read on the same cache field port as a producer operand. An L2 target can also read a newer private copy. The first root or prefix lookup takes two extra cycles. Token and expiry checks prevent an old return from completing a reused walk.

The [engine](../../../sim/np_ext/m9_engine.hh) processes actual requests with address translation, a translation hit or miss penalty of 2 or 32 cycles, probes, a 16-cycle retry interval, a pipelined operand port, duplicate checks, the pre-existing launch interval, an eight-packet shared output queue and a limit of 96 jobs. Query walks hold their own bounded continuation state. They reuse the job displacement for a return token. Terminate on unavailable relations, invalid pointers, resource loss or the depth bound. The independent A and B models can still affect one another through contention.

The [early IPC screen](screen.csv) compares ten geometries on the two training windows with the first fit and single-head cross-attention. It varies root versus prefix, depth, capacity, simultaneous walks and traversal cap around the prior replay point. This is an axis sweep. The 16, 64 and 256 row allocations correspond to full prefix storage for two, three and four four-way choices. The 24-level implementation cap covers the earlier long-chain and search study with room for cold paths. Select the highest geometric mean IPC over the prior MLP A. Ties favor less prefix state and fewer walks. Compare all six field scorers at the reference geometry and run six forced-lead controls. Forced leads cannot change the selected model. [Measured storage assumptions](hardware.csv) count a single fitted network and its scratch area for each policy. Capacity estimates use byte-aligned full stream tags, 64-bit masks and clock fields, conservative full-width prefix entries and a four-bit token bank. They exclude simulator counters, RTL routing, memory port overhead and power. The [ledger](../../../analysis/query_cost.py) includes the previous temporal path and learned pointer-field predictor. Only the new query components are incremental.

[Four input tests](transfer_effects.csv) compare all six selectors with the common selected geometry. Two are new layouts of the generated benchmark and two are earlier, separately compiled radix programs with different route offsets. Those earlier programs helped motivate the research question. [Wider evaluation](effects.csv) applies the same single-head cross-attention design to 21 inputs, including those four. All model averages use five fits. Error bars and reported standard deviations measure fit sensitivity on fixed inputs. They do not represent independent samples of general-purpose applications.

An x86 O3 run warms for 500,000 instructions and measures 2,000,000. Every paired run must match the retired load PC and address order of NoPF. Check the descriptor, archived checksums, ROB totals and input counts before reporting. [Rebuild verification](rebuild.csv) repeats selected old configurations in the new simulator. Raw checkpoints and outcomes remain on the experiment host. [Results](live.csv) include IPC, first-use packet accuracy, timeliness, NoPF miss coverage, gained and lost loads, traffic, MSHR blocking, read queue depth, translations, MAC queueing and walk events. Previous A means Fast+B plus temporal MLP A. Gains and losses refer to the same NoPF miss cohort. Aggregate IPC ratios weight programs and fits equally in the geometric mean. Accuracy is useful first uses per packet, timeliness is useful divided by useful plus late, coverage is timely among NoPF misses. These are system metrics. Cumulative ROB pending differences measure observed waiting. They do not identify a critical path.

## Reproduction on the prepared host

Start from the study directory after the [prior temporal study](../retain/methods.md) including the [two radix layouts and indirect inputs](../retain/transfer.md). Use the corresponding checkpoints and model images. The commands below use the preserved reference binary for control identities. Job counts affect host scheduling.

```bash
source sim/env.sh
export PYTHONPATH="$PWD/analysis:$PWD/sim"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NP_LOG_ROB=1 NP_LOG_OUTCOMES=1 MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl"
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/wide.opt"
unset RETAIN_EXTRA_BIN
/usr/bin/gcc -O2 -march=x86-64 -mtune=generic -fno-tree-vectorize -Wall -Wextra workloads/micro/query_fork.c -o raw/workloads/micro/query_fork
python -B sim/query_inputs.py
python -B sim/query_runs.py train --names key_train4 key_train2 key_new4 key_new2 index1 index2 radix4 radix_base --arms b_only old --jobs 12
g++ -std=c++17 -O3 -Wall -Wextra analysis/query_examples.cc -o raw/brain/query/examples
(cd raw/brain/query && ./examples 2 $(python -B -c 'import query_inputs as x; print(*x.TRAIN,*x.TEST)'))
cp raw/brain/query/discovery.csv measurement/brain/query/
g++ -std=c++17 -O3 -Wall -Wextra analysis/qfield_test.cc -o raw/brain/query/qfield_test
python -B analysis/qfield.py --test
python -B analysis/qfield.py --jobs 12
python -B analysis/qgate.py --jobs 4
python -B analysis/query_verify.py
NP_HOLD_BUILD=1 bash sim/build_gem5.sh 6
export GEM5_BIN="$GEM5_ROOT/build/X86/gem5.opt"
# Original runs use the copy at $CACHE_ROOT/.runtime/brain/query.opt.
unset QUERY_CONTROL_BIN
python -B analysis/query_rebuild.py
export QUERY_CONTROL_BIN="$CACHE_ROOT/.runtime/brain/wide.opt"
python -B analysis/query_plan.py prepare
labels=$(python -B analysis/query_plan.py labels)
python -B sim/query_runs.py train --arms $labels --seeds 811 --jobs 14
python -B analysis/query_plan.py select
python -B analysis/query_cost.py
python -B analysis/query_results.py --names key_train4 key_train2 --arms $labels --seeds 811 --jobs 2 --prefix train_
cases="key_new4 key_new2 radix4 radix_base"
arms="q_cross q_mlp q_cross2 q_attention1 q_attention2 q_encdec"
python -B sim/query_runs.py test --names $cases --arms $arms --jobs 15
python -B analysis/query_results.py --names $cases --arms $arms --prefix transfer_ --jobs 3
python -B sim/query_runs.py test --arms q_cross --jobs 10
python -B analysis/query_results.py --arms q_cross --jobs 3
python -B analysis/query_plots.py design selector screen runtime traffic
```

## Follow-up diagnostics

After observing variation across fits we ran two additional tests. Their test inputs had already been inspected. They are exploratory comparisons on the same inputs. The original results and fitting choices remain unchanged.

**One credit per future query.** Variations in predicted lead can cause two source queries to target the same later key. The [recalibration](../../../analysis/query_unique.py) repeats the 120 initial fits, checks their old scores and selected images, and changes the calibration objective. A launch at ordinal i with lead d contributes to the group and destination ordinal i+d. Retain the maximum estimated timely gain for each destination while charging the cost of every launch. The same early split selects model width, training settings and cutoff. [Validation table](unique.csv) includes the raw credit, unique credit, number of duplicates and uncovered ordinals. The candidate range extends 16 positions beyond the final source in each group. A nonzero number of uncovered boundary keys can remain even under perfectly regular scheduling. [Forced lead](lead_effects.csv) uses the best constant lead from the original early screen in the selected geometry. [Recalibrated gate](unique_effects.csv) uses the original cross-attention selector.

**Memoizing a field decision.** Several consecutive observations may have identical input tokens. The [reuse experiment](../../../sim/np_ext/query_path.hh) caches only the winning position for a full input. It stores all 56 four-bit features, count and chosen position packed into a control byte, and a 64-bit publication time. All input bits and count must match, with publication strictly before lookup. A collision can evict an older decision. A match saves neural execution. The current candidate position and the actual read supply the pointer. Both hits and misses pay three extra cycles. Lookups use already published features at the time a pointer returns. On misses the lookup cost is included in the handoff latency and the compute unit is reserved immediately. This is a timing model and leaves open the implementation cost of tag comparisons.

The [initial XOR projection](reuse_screen.csv) folded 14 nibbles per field into seven bits. With replicated query features, the inputs collapsed onto one index in each validation program. The exact tags kept logits correct, but the pilot had very few hits. We preserved the pilot, stopped its follow-on evaluation and changed the indexing before further evaluation. The [new projection](../../../analysis/query_bits.py) greedily selects input bits that minimize squared bucket mass over training snapshots. This uses no performance labels. [Replay](index.csv) shows the effect of indexing without modeling in-flight computations. Then [live gem5](bits_screen.csv) chooses between 16, 32, 64 and 128 rows on the two early programs. Seven bytes store the bit positions. The selector and the independent MLP share the same chosen geometry in the [four input comparison](reuse_effects.csv). This experiment does not combine the new gate calibration and decision reuse. The original query, recompiled with reuse disabled, must reproduce cycles, ROB totals, issued packets, MACs and timing counts on both training windows.

### Commands for the additional diagnostics

Use the environment of the main study. For a fresh rebuild, the final binary can execute all three variants. The archived builds are query.opt, qsaved.opt for the initial fold, and qbits.opt for the selected projection.

```bash
python -B analysis/query_lead.py
python -B sim/query_runs.py test --names $cases --arms q_lead --jobs 4
python -B analysis/query_results.py --names $cases --arms q_lead --prefix lead_
python -B analysis/query_unique.py --jobs 3
python -B analysis/query_gate_plan.py
python -B sim/query_runs.py test --names $cases --arms q_unique --jobs 5
python -B analysis/query_results.py --names $cases --arms q_unique --prefix unique_
for option in reuse bits
do
    python -B analysis/query_$option.py prepare
    labels=$(python -B analysis/query_$option.py labels)
    python -B sim/query_runs.py train --arms $labels q_cross --seeds 811 --jobs 5
    python -B analysis/query_$option.py select
    python -B analysis/query_results.py --names key_train4 key_train2 --arms $labels q_cross --seeds 811 --prefix ${option}_train_
done
python -B sim/query_runs.py test --names $cases --arms reuse_cross reuse_mlp --jobs 7
python -B analysis/query_results.py --names $cases --arms reuse_cross reuse_mlp --prefix reuse_
python -B analysis/query_summary.py
python -B analysis/query_followups.py
```
