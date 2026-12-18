# Reproducing the query and comparison experiments

[Findings](README.md) · [Previous query study](../query/README.md) · [Preparation and prior sweeps](../query/methods.md) · [Earlier temporal path](../retain/README.md)

## The fixed primary system

We kept Stride, SPP, Gate B, B, the old temporal jump and the old returned-field path. Within a seed the [new descriptor](../../../analysis/query_joint_plan.py) takes the per-field MLP from the original MLP configuration and the recalibrated lead network from the revised gate experiment. The query trigger checks the same online evidence and projects a future key address. This comparison uses no decision cache for the new field scorer. We retained the trained images without fitting them again.

All four arms used the same root, four-level prefix memory with 256 entries, 16 concurrent walks, a 24-level limit, eight output slots, the 32-lane shared MAC engine, translation and the L2 issue path. Models are constant across workloads for each seed. The previous A includes Fast+B and the older temporal MLP without the query extension. Fast is Stride+SPP. The [factorial test](../query/joint_four_live.csv) crosses two gates and two selectors on four branching inputs. The [broader test](../query/joint_live.csv) measures only the original single-head cross-attention configuration and the new pair on all 21 inputs, plus Fast, Fast+B and the previous A. The repeated four inputs reuse the same runs. These are synthetic microbenchmarks, several with a common code base. The new pairing follows inspection of the original results.

Every run warms for 500,000 x86 instructions, then measures 2,000,000 on the same O3 machine, except for the explicitly shorter tree selection runs. We compare the same committed load sequence by PC and byte address, check the descriptor and reload each measured outcome. [Matched tables](../query/joint_pairs.csv) use geometric means of execution-cycle ratios for IPC, geometric means of DRAM bytes per thousand instruction ratios, and the sample standard deviation of the five per-fit geometric means in percentage points. Traffic includes the simulator's drain. The older groups tables use an arithmetic mean of traffic changes. The figures and prose here use the matched tables.

First-use accuracy divides timely useful packets by issued packets. Timeliness divides the same numerator by useful plus late first uses. Coverage divides timely NoPF misses by all NoPF misses. Count gains and losses over that same cohort and report their difference. Pool numerators and denominators for rates. Summed counts and cumulative ROB pending differences are per fit. A raw cycle difference refers to elapsed CPU cycles. ROB-head pending counts describe observed stalls. They cannot establish that a network learned critical-path membership.

## What A can observe at the first comparison

The [operand probe](../../../sim/np_ext/reg_operands.hh) is opt-in and for measurement only. It reconstructs source writers in commit order using physical register tags with writeback and retirement ticks. Rows contain the instruction sequence, PC, issue, writeback, commit, operation flags, virtual address, load value, width and integer source count. Each of three possible sources has the register value, producer sequence, producer PC, writeback, commit and a packed register tag. Each retired load or flag writer takes 28 little-endian 64-bit words. The [four captures](capture.csv) match Fast in execution cycles, load order, values and commit times. No future information or pre-recorded stream enters the live prefetcher.

A [generic detector](../../../analysis/bst_detect.hh) watches flag-producing instructions with two different known integer sources. One source must match the value and sequence of a recent aligned 64-bit load. It is the candidate node pivot. When both sources came from recent loads, the most recent has precedence. An unchanged writer of the other operand across different pivot lines suggests a query. If a word read on the previous pivot line names the next pivot line, that observed transition confirms a link. For each comparison outcome, counters accumulate the associated byte offset. Separate hypotheses learn unsigned and signed order by their agreement with verified links. A change in root, scalar offset or ordering invalidates prior interval tags. The root has to repeat and both directions must have evidence with distinct word offsets. No PC, offsets, type annotations, query boundary flags or generator state are provided.

The [replay](availability.csv) includes the actual data returned in the recorded Fast execution. A branch is scored before updating with its target. The [controls](perturb.csv) permute all aligned field positions within each line by XOR with 56 bytes, or replace the scoring key with an independent 64-bit value, consistent for a whole search. In the latter experiment the original field map and visited nodes stay fixed. Both are offline diagnostics. The branch statistic asks which observed word leads to the next visited pivot, conditional on a calibrated verified edge. It does not test whether the line can be predicted ahead of demand, whether a search will stop, or whether every comparison can be detected.

Timing uses an ideal address at the selected event and charges the original Fast service. The numerator counts residual pivot loads whose issue minus service is at or after the event. A residual is a NoPF miss left late or missed by Fast and unresolved by Fast+B. A residual recorded on the first observed node has no parent. The writeback bound knows which writers eventually retired. Real launches use committed operands only. This choice avoids using knowledge of future squashes.

## What the new network learns

A verified transition narrows an interval using the pivot and actual comparison outcome, excluding the pivot itself. For example, a visit to a left child of 60 followed by a right child of 20 restricts integer queries to 21 through 59. The destination line becomes a possible shortcut for a later query. Each table index uses the high bits of the ordered key. A row contains the full lower bound, upper bound, target line and epoch. Only an interval and epoch match permits a jump.

The [new network](../../../analysis/bst_fit.py) ranks shortcuts while retiring an earlier search. It receives six clipped four-bit features. These are half-depth, leading zeros of the interval span, common prefix length of the endpoints, log age since the initial comparison, key source type and log pivot service. The last two log features use integer bit lengths. Timing at fitting uses the Fast execution. Live timing uses the new execution. The integer ReLU MLP produces one retention score. The highest score within the latest observed search for that bucket wins, with the latest on ties. No online gradients run. The model does not directly generate pointer bits.

For each bucket, pair searches within each chronological split. Reset bucket pairing at every split boundary. Unpaired final searches have no target. The direct label asks if the next search sees the same line, is in range and can use the shortcut for a timely residual load. The path label also gives partial credit for the first reachable residual up to three additional links away, weighted by the inverse of one plus the hop count. This optimistic label assumes the intervening choices are correct and charges each pivot's observed service and five additional cycles per step. The simulator charges both translated reads and the actual issue path. A useful validation decision is a unique directly timely residual. The training objective also compares empirical and balanced positive/negative BCE mass.

The first 60% of original tree searches supplied labels and the next 20% selected the network. The final 20% were an internal diagnostic. After inspecting the early instability of the first fit we added class balancing. Treat the entire original tree as development data. No other tree entered fitting or parameter selection. [960 fits](fit.csv) cover 32, 128, 512 and 1,024 entries, widths 2, 4 and 8, 48 and 128 iterations, learning rates 0.01 and 0.04, four label/weighting combinations and five seeds. The [selected images](selected.csv) are checked against the C++ integer datapath for every verified transition of the original tree. [Parity results](parity.csv) count all comparisons. All new models use CPU training.

## Live comparison walks

The [live path](../../../sim/np_ext/bst_path.hh) watches a bounded shadow of 64 integer destination registers at retirement. It uses the previous writer for each source before recording the current destinations. A lookup and interval test cost three cycles. A verified update uses two cycles for feature formation plus the MLP latency. The model reserves the shared compute unit at the observation and delays publication for both costs. A table write is visible only in a later cycle. The eight pending writes can fill. An unavailable MAC reservation loses the opportunity. The walk uses separate small continuation slots. It reads the real pivot and the selected pointer using the same field port as the other predictors. Comparison to pointer handoff adds three cycles. A pointer to the next node adds two cycles. Both reads still pay for queuing, address translation, cache access and retry. Invalid pointers, superseded tokens and the selected depth cap bound the walk.

The [70-run screen](screen.csv) varies the number of following links on the replay-selected size, then explores capacities, slots and minimum agreement around the four-link point. It includes comparison disabled and starting from the root without a shortcut. Geometry is selected by the highest paired geometric mean IPC among shortcut variants over the first million measured instructions of the original tree. It is an axis sweep. The full experiments use this same geometry on every input. The results include two source interventions. One permits only queries produced in registers, the other only those originating from a load. Both retain table learning from all queries. They measure the marginal effect of permitting a class of launch. The changes need not sum.

[Storage estimates](hardware.csv) use full tags, times and addresses, packed nibble inputs, one deployed model, a 64-register shadow, an eight-entry update queue and the selected number of walking slots. The 64-bit epoch and bounds are conservative. Software containers, debug logs, statistics and unused configuration capacity are excluded. This is a cycle and storage model. It does not establish RTL area, multiport timing, energy, or the cost of adding a physical compare tap. Only the full-width word cases observed in these single-threaded inputs have been tested. The supported pattern presumes repeated roots, an observable comparison, single-line fields and a persistent key. The directory also assumes sufficient diversity in the high bits of the key. Mutable trees can invalidate remembered paths.

## Testing the comparison detector on every input

The [transfer audit](../../../analysis/bst_transfer.py) enables the same image with both query sources on the entire 21-input set. It reuses the four tree runs from the source experiment. Each seed gets one descriptor and one set of weights across all programs. The [per-run table](transfer_live.csv) includes the archived comparison-disabled run ID and the enabled run ID. Both execute with Fast and B. The [workload comparison](../../../analysis/bst_families.py) rechecks the cycles and instruction totals against the 441-row query table before aggregating by family. Each of the 21 inputs belongs to exactly one family.

For the [retirement accounting](retirement.png) we join the two streams by committed load ordinal, PC and byte address, using the NoPF miss mask. The [ROB instrument](../../../sim/np_ext/brain_rob.hh) counts a pending cycle when no instruction retired, the head load has issued, and neither data nor writeback has been observed. The per-load sums must match the independent counters. We then partition the pending-time change by each load's two timely outcomes and include a fifth group for all loads outside the original miss set. We also read elapsed cycles directly from gem5. Equality between the two changes is a measurement, never a condition imposed by the code.

The [depth analysis](../../../analysis/bst_depth.py) checks that each recorded pivot is one observed edge deeper than its predecessor within a search. It then joins both live arms to the Fast depth for each pivot. The totals exclude nonpivot loads. Depth 21 is the observed peak of aggregate prior pivot wait in the three evaluation inputs. This descriptive split does not enter training or change the selected model.

The [history analysis](../../../analysis/bst_reuse.py) uses only earlier comparisons in the measured Fast window to label each query. Within a window it tracks the previously observed full keys and the most recent origin per high-bit index and detector epoch. Distance is the difference in committed load ordinals of the two first pivots. Statistics pool observed search occurrences. Pivot outcome gains and losses use the same paired gem5 runs as the source experiment. Earlier warm-up queries are invisible to this analysis, whereas the live interval table starts learning during warm-up.

## Commands on the study host

Start in `gem5_neural_prefetch` with the checkpoints, traces, qualified controls and trained gate and field images from the [query study](../query/methods.md). The run archive records simulator digests. The commands below name the retained binaries on Tacoma. The comparison build also supports the operand recorder. With a fresh build, regenerate the runs that use that binary instead of mixing their manifests with archived controls. The `check` step compares the disabled extension to the previous image.

```bash
source sim/env.sh
export PYTHONPATH="$PWD/analysis:$PWD/sim" NP_LOG_ROB=1 NP_LOG_OUTCOMES=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl" MPLBACKEND=Agg
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/query.opt"
export QUERY_CONTROL_BIN="$CACHE_ROOT/.runtime/brain/wide.opt"
python -B analysis/query_joint_plan.py
python -B sim/query_runs.py test --arms q_joint --jobs 20
cases="key_new4 key_new2 radix4 radix_base"
python -B analysis/query_results.py --names $cases --arms q_cross q_unique q_mlp q_joint --prefix joint_four_ --jobs 4
python -B analysis/query_results.py --arms q_cross q_joint --prefix joint_ --jobs 5
python -B analysis/query_joint_results.py

# Archived Fast probe. To rebuild the final simulator use bash sim/build_gem5.sh 4.
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/reg.opt"
python -B analysis/bst_capture.py
g++ -O3 -std=c++17 -Wall -Wextra analysis/bst_extract.cc -o raw/brain/compare/extract
python -B analysis/bst_measure.py
python -B analysis/bst_fit.py --jobs 4
g++ -O3 -std=c++17 -Wall -Wextra analysis/bst_check.cc -o raw/brain/compare/check
python -B analysis/bst_check.py

export GEM5_BIN="$CACHE_ROOT/.runtime/brain/compare.opt"
python -B sim/bst_live.py screen --jobs 14
python -B sim/bst_live.py check --jobs 4
python -B sim/bst_live.py live --jobs 24
python -B analysis/bst_results.py
python -B sim/bst_live.py transfer --jobs 24
python -B analysis/bst_transfer.py
python -B analysis/bst_depth.py
python -B analysis/bst_reuse.py
python -B analysis/bst_families.py
python -B analysis/bst_plots.py
```

The four-arm comparison and the full test use the same archived outcomes for any shared row. The L1 data cache counter is `l1d_mshr_blocked_cycles_per_ki`. DRAM ratios are undefined for a window with no traffic. For groups containing such a window we also report the percent change in the sum of bytes per thousand instructions (`pooled_dram_vs_*`). All windows have the same instruction budget.
