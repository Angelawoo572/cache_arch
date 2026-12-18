# Learning on the timeline of A

[Architecture](architecture.png) · [Encoder equations](networks.md) · [Reuse and ambiguity](context.md) · [State intervention](horizons.md) · [Dense versus sparse updates](dense.md)

## What information is available?

Keep the previous [35-input plan](../compact/README.md) byte for byte, then append one optional history source for A. The new source has its own per-line scores and abstention threshold. The existing field and query gates do not authorize these extra requests. Gate B, its state update and the producer and consumer transformations stay fixed. Their realized issue times and traffic can change through contention.

At retirement, a visit starts when the virtual 64-byte line changes. A visit saves the first PC tag and service bin, and checks up to three returned values for a pointer to the next line. After the last required successor is known, a write becomes eligible three cycles later. An eight-record buffer publishes at most one per cycle. A read sees only earlier publications. A long association can outlive the neural state.

Each row of the [table](../../../analysis/tline_memory.hh) uses a 16-bit PC tag and a full virtual line. On a conflict, placement either takes the most recent row, keeps the higher hash priority, or favors the higher fraction of observed links to the last destination before comparing hashes. These policies can all forget a useful association. A matching source replaces its destinations and increases the stability counter for slots that still agree.

On a first eligible L1 miss callback, look up the requesting PC and line. The miss can consult one published row before receiving its own data. One lookup port drops simultaneous requests. The model sees a chronological sequence of **admitted matches**. A busy scorer or a full shared MAC queue drops a match without advancing its state. Histories span queries and the warmup boundary. The extension has no benchmark-name, data-structure or address constants.

| Input | Available evidence |
|---|---|
| 16 current fields | Folded current and previous PCs, PC agreement, agreement with the old predecessor, line distance, direction, page equality, an observed pointer to this source, previous and recorded source service, time since the previous visit, age in cycles and load positions, time since the prior admission, two backward distances |
| Four candidate rows, eight fields each | Hop slot, distance from source, direction, page equality, destination service, stability, earlier time from source to destination, fraction of intermediate steps with pointer evidence |
| Two temporal edges | Most recent admission from this PC and most recent admission whose row named today's source as a destination. The latter uses observed history, regardless of which proposals actually issued. |
| Output | One signed logit per destination. Mask self and duplicate lines and apply a single threshold and degree per trained image. Ties favor the earlier slot. Zero eligible lines releases the request. |

Distances and elapsed times use saturated bit length. The model receives four-bit features, plus two edge lags of zero through sixteen. The source service and gaps are historical observations. The current miss's eventual return time, value and ROB wait are unavailable. No prediction consults the training labels at runtime.

## Development protocol

The five earlier programs are a repeated walk, a bucket traversal, a search tree and two branching inputs. Use the first three quarters of committed loads for training. Calibrate on the last quarter with a fresh table and state. Require a complete 4,096-cycle lookahead within each partition. The [offline replay](../../../analysis/tline_probe.cc) orders captured misses by callback time, then dynamic load order. Only earlier retirements can update history. It uses Fast's recorded clock and all eligible table hits. Live gem5 supplies its own callbacks, contention, backpressure, cache outcomes and changes in execution order.

1. [Sweep 60 layouts](geometry.csv). Cross 64, 128, 256 and 512 rows with five pairs of first offset and step and three replacement policies. Count distinct marginal targets clearing observed service plus a reference 21 cycles. Divide by each program's best count and average over programs with opportunities. Select the highest score, breaking ties by capacity and then span. The selected offsets count future **visits**. They are unrelated to byte strides.
2. [Sweep network dimensions](shape.csv) at seed 811 on marginal labels. Try widths 2, 4 and 8. Sweep history lengths 4, 8 and 16 where applicable. GRU and LSTM carry state without a fixed event horizon. MLP has no learned recurrent state. The history column for these three families is a placeholder for the common input interface.
3. [Sweep supervision](targets.csv). For each model's best shape cross the four targets below with three paired Adam schedules of 96 steps at 0.02, 192 at 0.01 and 192 at 0.04. Each batch samples six 32-event segments per program. The first 16 establish state, and the last 16 contribute balanced binary cross-entropy over valid candidates. Gradients propagate into the prefix. Use five independent fits of each chosen specification. **Shape and label search use the first seed**. The five-fit table measures training sensitivity conditional on those choices.
4. [Calibrate per fit](selected.csv). Run continuous integer inference in time order on each development tail. Sweep degree 1–4 and every distinct integer cutoff, including all ties at a cutoff. For each proposed line, the next demand must have enough lead for service, model cycles, four cycles of lookup and first handoff, and one cycle per earlier grant. Credit each successful marginal demand once. Maximize the proxy score `2 × unique / (grants + reference)`. The reference is the number of distinct marginal targets at the common 21-cycle allowance. This F1-like score holds the denominator reference fixed across models. The shortest models can occasionally reach targets outside it. It is a screening heuristic, separate from IPC, issue accuracy and measured coverage.
5. [Check the inputs](sensitivity.csv). Retrain with one group removed and recalibrate under the same settings. For the order experiment, shuffle whole events inside the training segments with a separate random generator, keeping each event together with its labels, options and recorded timing. Read calibration events chronologically. A separate [intervention](horizons.md) changes only available state at inference.
6. [Select the family](screen.csv) on all five development programs, with five fits per family, using geometric mean gem5 IPC relative to the original full system. Break ties by cycles then neural bytes. Apply the same winner per seed on all 35 evaluation inputs. Five evaluation programs additionally run the other seven encoders. Selection never reads these measurements.

A separate development check reruns the selected shape with identical batches, seeds and unweighted marginal labels. Both versions calibrate their own thresholds. This tests the end-to-end effect of weighting at training time under the same architecture. Those 25 simulations are excluded from selection and from the transfer results.

### Targets

Each candidate is associated with its next demand within the lookahead. Demand identities are matched across systems by dynamic position, checking PC and VA.

* **Use** requires the line to recur.
* **Timely** also requires a NoPF miss, Fast late or missing, no timely Fast+B coverage, positive service time and enough time for service plus scorer and first handoff.
* **Marginal** also requires no timely coverage by the previous complete design. Both previous-system masks use the archived first fit.
* **Stall** uses the marginal label with positive loss weighted by `1 + log2(1 + Fast ROB pending cycles)`. A load's Fast wait is an offline weight. It does not measure cycles saved.

## Follow-up after seeing a regression

The initial TCN transfer exposed contention on two radix layouts. This observation motivated a separate, exploratory change. Count live entries among the existing 16 future-key walk slots, including unresolved key reads. A slot with a nonzero deadline at or after the current cycle is live. When the count reaches a configured threshold, a history hit still reads the row, but it skips both inference and issuance. There is no retry. The retirement path continues to learn associations.

The [occupancy sweep](priority_screen.csv) runs 0 (disabled), 1, 2, 4, 8 and 16 on both development key streams, five fits each. Ten disabled runs must reproduce their original cycle counts exactly. To protect existing A, maximize the worse of the two per-input geometric mean IPC changes relative to the prior system. Mean change and fewer updates break ties. Four active walks won. Five fit-to-fit variations are large relative to the differences between several thresholds. No program identity is available to this arbiter.

Run the selected rule on **all 35 inputs again**. Also run the other seven frozen encoders with the same rule on the four-way radix input, reusing the new TCN measurements. This isolates how scheduling affects the earlier comparison. The 35-input data are a repeated evaluation after inspecting the initial failures. Independent replication would require new inputs. The original focus and transfer tables remain unchanged.

## Hardware accounting

The [ledger](hardware.csv) counts packed storage in bytes, rounding each row up. One association holds 443 bits, including 58 bits per virtual line, the PC tag, two 32-bit stamps, two four-bit source fields, a valid bit and four sets of four four-bit destination fields. Each occupies 56 B. A deployed configuration holds a single encoder. The ledger includes the visit ring, outstanding writes, a 16-record link history, control registers, model, LUTs, neural state and workspace. The previous complete plan used [76,607 B over Fast](../compact/hardware.csv). Area, clock and power require synthesis. The table's ports, tag comparisons, hash logic, bypassing and wiring can matter even when the network is small.

The priority follow-up reads existing walk status and adds a five-bit threshold, charged as one byte. The occupancy reduction and comparison are assumed to fit in parallel with the row lookup. They have no separate registered delay in this model.

The [live path](../../../sim/np_ext/tline_path.hh) reserves one full non-overlapped inference on the existing shared 32-MAC engine. The read and decode add three cycles to the result. The first handoff adds one more. The next match must arrive strictly after the state is ready. Translation, the shared issuer, expiry and L2 service still apply. A continuing previous predictor and the extra path compete for resources. An admitted update, an offered line and an issued request count different events.

## Running on Tacoma

Use the existing study checkout, capture logs, checkpoints and reference manifests used by the [prior run](../compact/methods.md). The simulation records ROB observations without injecting a delay. The paths below are relative to the study directory. PyTorch 2.7.1 CPU was installed inside the server's cache workspace.

```sh
cd /home/qianruw/cache/gem5_neural_prefetch
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/timeline-torch:$PWD/analysis:$PWD/sim"
export TORCH_HOME="$CACHE_ROOT/.runtime/torch" MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NP_LOG_ROB=1 NP_LOG_OUTCOMES=1 NP_HOLD_BUILD=1 MPLBACKEND=Agg
export QUERY_CONTROL_BIN="$CACHE_ROOT/.runtime/brain/wide.opt"
bash sim/build_gem5.sh 6
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/timeline.opt"
cp "$GEM5_ROOT/build/X86/gem5.opt" "$GEM5_BIN"

mkdir -p raw/brain/timeline
for tool in probe check horizon dense
do
    g++ -std=c++17 -O3 -Wall "analysis/tline_$tool.cc" -o "raw/brain/timeline/$tool"
done
python -B analysis/tline_net.py raw/brain/timeline/check
python -B analysis/tline_data.py --jobs 14
python -B analysis/tline_fit.py --jobs 20 --ablate
python -B sim/tline_live.py all --jobs 36
python -B analysis/tline_contention.py
python -B analysis/tline_weight.py --fit
python -B analysis/tline_weight.py --jobs 2
python -B analysis/tline_audit.py
python -B analysis/tline_horizon.py
python -B analysis/tline_dense.py
python -B analysis/tline_context.py
for mode in focus transfer
do
    python -B analysis/tline_results.py "$mode" --jobs 3
    python -B analysis/tline_figures.py "$mode"
done

# The follow-up used its own stamped executable with walk priority enabled by plan.
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/timeline_priority.opt"
cp "$GEM5_ROOT/build/X86/gem5.opt" "$GEM5_BIN"
python -B sim/tline_priority.py all --jobs 36
python -B analysis/tline_diagram.py
python -B analysis/tline_results.py priority --jobs 5
python -B analysis/tline_figures.py priority
python -B analysis/tline_branch.py --jobs 28
python -B analysis/tline_paired.py
python -B analysis/tline_verify.py
```

The runner uses the allocated host's available memory to reduce concurrency. Rerunning with a freshly built simulator invalidates the old executable stamps. Keep the same binary and restore files when continuing a partially completed run.
