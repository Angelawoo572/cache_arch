# What the online runs measure

The experiment tests whether reach on a fixed trace predicts useful processor speedup once requests alter execution. Each configuration runs on the same 4 GHz x86 O3 machine, with the same graph binary, arguments, checkpoint, cache hierarchy and DDR4 controller. See the [machine description](../../sim/README.md) and [launcher](../../sim/online_runs.py). The [simulator adapter](../../sim/np_ext/np_m9.cc) uses committed loads, live completion events, cache probes and readable cache data. No predictor opens an event trace, graph image, target list or set of oracle addresses. gem5 restores the program’s memory from its checkpoint.

## Fixed work

We use all eight later GAP checkpoints. The pilot warms for 250,000 committed architectural instructions, then counts exactly 1,000,000. The shorter warmup and ROI make repeated runs practical. They sample an earlier, shorter execution phase than the earlier 5M + 20M study. This matters for algorithms that switch direction or move between dense and sparse regions. A program PC that dominated the offline interval may never execute in the pilot. Results should be compared across the arms below on this interval.

The commit handler records ticks from the first instruction in the region through the counter reaching the chosen instruction total. A 250-tick clock period gives cycles. IPC divides one million by those cycles. Warm state and in-flight requests survive the boundary. Score submissions and permissions can therefore straddle it. Memory-controller statistics include the simulator’s additional 2,000-instruction drain plus small commit overshoot. The [run ledger](runs.csv) gives both denominators. Traffic uses DRAM read plus write bytes per 1,000 instructions in the statistics interval. Cache and translation counters use the interval of their own source. A blank optional gem5 statistic means the simulator omitted it. An absent event in the learned counters means zero occurrences.

The reported percentage is the geometric mean of matched per-window ratios, converted to a percentage within each seed. We then take the arithmetic mean and sample standard deviation over the five training seeds. The [paired differences](differences.csv) first divide the two arms within each matched seed and window. Every graph has equal weight in the relevant set. Total cycles and counts sum over windows within a seed. The three deterministic controls run once each per checkpoint and are shared across comparisons. Reusing those controls adds no independent observations. The seeds vary A and B training. The indicator is frozen throughout.

## Controls

All runs keep L1D Stride and L2 SPP active and share a limit of two packet handoffs per aligned 16 cycles. The [prior simulator comparison](../traversal/results/README.md) supplied both D32 controls. Every learned arm adds its own path to Fast. The D32 engine runs in separate control arms.

| Run key | What the run enables |
|---|---|
| fast | Stride + SPP with the shared cap |
| step | Fast plus one stepped root and one dependent link, D32 H1 W4 |
| conventional | Fast plus all three early table-based starts, D32 H2 W4 |
| neural | Frozen MLP gates on A and B, local distance MLP, cross-attention and a displacement vote |
| delta | Change B to use the contextual Delta transform, keeping the same attention weights |
| open_b | Spend the B query cycles and admit every scored opportunity |
| shared | Apply the original utility and risk thresholds to both paths |
| block_b | Retain B discovery and score work, force every B request to fail admission |
| a_only | Remove B discovery and query work altogether |
| b_only | Keep the B indicator and discovery, omit A queries and A prediction |
| counts, conv, tcn | Change the A head to a count rule, three-tap distance filter or four-step onset TCN |

After seeing the first BFS result, we added [three diagnostic controls](../../sim/online_probes.py) to the four BFS and CC checkpoints. **block_a** pays for A queries while forbidding A predictions. **b_delta** and **b_open** isolate the matrix and gate with A absent. These are exploratory. The locked model was chosen from [early replay](../routing/selection.json), before any pilot IPC was available.

## Timing, state and feedback

1. At commit the frozen MLP reads the last strictly published state. A uses the current PC. B uses a learned consumer PC at a supported producer. The A relation count reflects active discovered incoming relations. The online machine has no replay-only producer/fill list. The [frozen scoring implementation](../../analysis/b_indicator.hh) shares the step publication logic with the distance head. Original replay score parity is checked separately. Live scores can change because cache outcomes, opportunities and demand timing change.
2. A consumer compares its address with recent operands. The trained cross-attention ranks the live keys plus a null choice. The chosen operand must pass integer verification. A delayed observation updates a producer’s candidate consumer, support, stride and displacement vote. The Delta control adds a context-specific residual update. The selected vote-only path retains state updates on real observations. Discovery observes even denied opportunities. The [learned model](../plan/b/README.md) supplies the history length, dimension and support.
3. A and B share 32 MAC lanes with discovery. The online policy admits work in event order. A producer key contributes to the delay before the B query. An eight-entry compute queue and eight held decisions bound pending work. The live machine has no advance knowledge of future indicator slots. A rejected decision costs compute and consumes no address slot. Only after the scheduled score is ready can a [permit](../../analysis/path_admission.hh) start an address. B’s permit covers the dependent read that descends from that root.
4. A records permitted anchors, ages the per-PC distance counts and observes completed conventional gaps. A tagged useful learned prefetch can provide evidence even if it removed the original gap. The recent-four filter updates on handoff. Split accesses track the parity of the physical fragments, which equals virtual parity within the page offset. If both halves are rescued, the demand entry stores one credit timestamp. The [finite directory](../../sim/np_ext/online_feedback.hh) can lose a credit on conflict. The unbounded reporting maps never train the predictor.
5. A selected B root reads the pointer field eight learned producer strides ahead. The simulator waits for readable cache data before creating a child from that word and the voted displacement. The [shared engine](../../sim/np_ext/m9_engine.hh) rebooks a busy launch port, checks the translation, probes cache and MSHRs, and rechecks the line at issue. A queued job can still expire or encounter a full structure. The x86 SE translation model charges two cycles for a DTLB hit and 32 for a miss with a real translation check. It approximates page-walk timing. Issuer and cache traffic are live.

**Counters.** `learned_queue_drops` counts rejected compute reservations, including discovery. The gate and A subcount `learned_mac_drops` overlaps with that count. A full held-decision queue is recorded separately. `learned_busy` counts occupied rounds, including partially used rounds. `learned_macs` counts useful multiply-accumulates under the model. Neither counts waiting cycles before operands become ready. A low average MAC utilization can coexist with bursts that exhaust the queue. L2 pressure uses demand-sampled MSHRs in service. Controller queue means average the per-window gem5 means. Counts of useful packets, late merges and tagged first uses have distinct definitions. None gives matched whole-load gains and losses across changed executions. For those quantities see the [paired replay](../routing/README.md).

Logical capacities and ideal handoff times are in the [hardware ledger](storage.md). SRAM banking, wiring, clock closure and energy remain unmeasured. The simulator uses fixed integer weights with bounded online state. No gradient update occurs in the execution path.

## Why test a convolution here?

[Twilight and T-LITE](https://ieeexplore.ieee.org/abstract/document/10609631) investigate how an address representation changes the cost of neural prefetching. [BTCP](https://ieeexplore.ieee.org/document/11062847/) explores binary temporal convolutions for hardware efficiency. Our temporal model is an integer TCN trained on ordered feedback. Our spatial filter shares three coefficients across neighboring distance bins. It asks whether evidence for one lead transfers to its neighbor. The [label experiment](../routing/a/README.md) evaluates first-gap and whole-load objectives before introducing cache effects. The published models and their reported speedups serve only as research context.

## Reproduce

Use the pinned gem5 tree and the existing GAP binaries, graphs and checkpoints on Sacramento. Rebuilding changes the executable identity, so build once before a fresh campaign. The [wrapper](../../sim/run_online_study.sh) exports the frozen model descriptors, runs controls, restores each additional seed and regenerates the pooled tables.

~~~sh
cd /home/qianruw/cache/gem5_neural_prefetch
source sim/env.sh
bash sim/build_gem5.sh 8
bash sim/run_online_study.sh 12
~~~

To verify an existing campaign, leave its executable in place. The command below checks manifest identity and reads only complete simulation outputs. It regenerates the descriptors and reports and will fail on missing runs.

~~~sh
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
bash sim/run_online_study.sh 12 --summary-only
python -m unittest discover -s sim/tests
python -m unittest discover -s analysis
~~~

Run `python3 analysis/online_charts.py` with Matplotlib to redraw the figures from the committed tables. The run directories, executable and simulator statistics remain on Sacramento.
