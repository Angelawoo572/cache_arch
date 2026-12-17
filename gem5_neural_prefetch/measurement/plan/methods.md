# How to reproduce the joint replay

[Findings](README.md) · [A controls](a/README.md) · [B controls](b/README.md) · [Distance logits](advance/README.md) · [C controls](c/README.md)

## What was held fixed?

The input is the [recorded conventional run](../triggers/README.md), the [frozen event indicator](../neural/frozen/README.md) and the [address and issuer records](../feedback/methods.md). These fix the demand stream, conventional credits, service deadlines, original accepted commit, producer and fill positions, and conventional bandwidth consumption. The new B discovery stream observes committed loads independently of that original gate. The learned gate is supplementary. No test changes the frozen MLP weights or the saved score bytes.

The first 75% of each early window supplies fitting data. We drop labels whose horizon reaches the split. Early suffixes determine architecture, cutoffs and operating points. The held-out data comprise eight later windows across BC, BFS, CC, PageRank and SSSP. We refit trainable weights on other programs for the omitted-program comparisons. Common logging choices, architecture and the earlier frozen event gate remain fixed. Seed numbers identify fits, not different memory traces. Reported SDs describe training variability on the same inputs.

1. [Discovery](../../analysis/discover_stream.hh) projects four past pointer keys and a current query, compares against a learned null, verifies the chosen slot and publishes an update four cycles after arithmetic. The integer delta rule writes the prediction error for the observed transform with a bounded step. The controls keep recency or minimum absolute byte displacement. The standalone discovery experiment has a dedicated MAC resource. [Recomputing with the frozen gate first](../../analysis/plan_shared.py) changes which jobs can finish.
2. [Trace preparation](../../analysis/plan_trace.cc) separates features, payloads and labels. It uses the benchmark's immutable CSR file to reconstruct pointer words at candidate root locations. Relocation uses the trace offline. Accepted mappings must agree with every observed aligned eight-byte load in range and have at least four corroborating loads. [Mapping counts](images_counter.csv) include windows without a validated image. The predictor sees neither the mapping nor its success before a root response. Unknown payloads consume the root issue and produce no child. This is a workload-specific memory model.
3. B scores the first later use of a virtual cache line if the consumer matches and the relevant fragment was a conventional gap. Intervening users invalidate credit. A and original actions use their saved fragment edges. The horizon is 1,024 cycles. A handoff must fit before demand minus observed service. The score joins on the original dynamic load ordinal and missing-fragment mask. This does not model aliases, page faults, actual TLB behavior or changing cache residency.
4. [Logging](../../analysis/plan_targets.py) chooses a distance by distinct feasible fragments on training prefixes only. Its contention-free estimate charges 13 cycles before root service and 12 more before child issue. This supplies the optimistic removal mask for residual A and the distance-head targets. [The gate logger](../../analysis/plan_teach.cc) uses a peak-bin A rule and that root distance. It splits a fragment's positive credit among timely proposals. A child also credits its parent in the same partition. We subtract newly lost timely producer/fill fragments from replaying the next 32 cycles with and without each admission. The label is a local estimate. The main score always uses complete loads in a full calendar replay.
5. The [single-seed pilot](pilot.csv) tests 33 alternatives, including nine distances from current through 128 strides. [The next sweep](options.csv) replicates 21 combinations on five seeds. The primary selection keeps neural A and learned B discovery. Both this selection and the unconstrained reference chose the same plan. Maximize mean net whole loads, breaking ties by fewer supplemental issues then fewer plan MACs. The search is staged, so it does not establish a global optimum over all possible combinations. The [selection script](../../analysis/plan_select.py) reads only the candidate table and [development scores](dev_summary.csv). Run `python analysis/plan_select.py --summary-only` to inspect its choices without repeating the sweep.

## How calls consume cycles

The [joint engine](../../analysis/plan_engine.hh) merges original requests, new triggers and completed actions in chronological order. Existing requests win ties. Original producer and fill widths are one and four. A new address requests one line only after its compute path completes. A refusal leaves no issuer reservation. This differs from the earlier standalone A simulation, which could reserve a later slot immediately at commit. A and B share the recent-four filter for final targets. A sees the resulting later feedback only once published. Real demand timing does not change when a prediction wins.

The original indicator has priority on 32 lanes for four cycles after its two-cycle lookup. Discovery takes the next available cycles. The plan queue has eight entries and uses the remaining cycles. Discovery, including delta updates, is recomputed in the presence of those frozen reservations. A takes 92 read MACs and 160 update MACs, ten issue cycles and 14 cycles of latency before contention. When the second gate is enabled, its compute is charged together with its corresponding plan, even for a subsequent refusal. The full gate adds 288 MACs and 12 cycles. The optional range network adds 448 MACs and 16 cycles.

Each new accepted line consumes three modeled translation cycles plus one handoff cycle after address computation. The issuer spaces launches by at least four cycles, buffers eight entries and uses at most two slots per 16 cycles after conventional traffic. A late result seeks a later opening. Root requests can merge into four line buffers. Eight pending fields may wait on them. A child can use the word only when the simulated response returns. The default root service is the producer's published moving average, with current service as the cold estimate. Root cost is particularly uncertain. Fixing it at 32, 64, 128 and 256 cycles gives net +78,014, +76,493, +72,964 and +65,589. [Pressure and service sweeps](stress_summary.csv)

On the locked later run, original queries reserve 82.42 million cycles, discovery uses 29.87 million and the plan stage uses 40.20 million over 459.58 million observed cycles. Bursts still drop an average 1.15 million discovery queries, 4.53 million producer jobs and 61,712 plan jobs. The issuer rejects 391,522 launches for spacing and 5,109 for queue capacity. Mean elapsed times from the original trigger are 54.9 cycles to an issued A line, 24.0 to an issued root and 34.5 to an issued child. The child mean includes hits and merges in the root buffer. [Discovery reservations](share.csv) · [Joint counters](later_summary.csv) · [Measured staging peaks](occupancy.csv)

## What the size estimate includes

The [allocation](storage_bits.csv) starts with the old [21,570-bit indicator and 44,021-bit engine](../neural/flat/cost.csv). The main plan adds 9,630 bytes for A and 3,323 for discovery including snapshots. Consumer context uses 32 entries of 252 bits. Four 618-bit root buffers include 64-byte payloads. Each pending response holds 401 bits for the address, tag, 24 feature bytes, transform, clocks and metadata. Each queued plan gets a 512-bit snapshot, sized to the largest observed number of simultaneously staged actions across seeds and windows. The locked run needed 18, in addition to eight outstanding return records. The replay measures peak staging rather than imposing a hardware cap at that peak. It also charges eight completion stamps, 96 bytes of scratch, and any optional heads and their pressure tags.

| Plan | Logical bytes | Net additional loads |
|---|---:|---:|
| Selected | 24,150 | 79,421 |
| Compact A | 17,729 | 76,050 |
| Attention without delta | 23,702 | 83,180 |
| Selected gated alternative | 22,625 | 50,489 |
| All heads | 24,575 | 13,788 |

These are logical allocations under the stated packing assumptions. Unmodeled costs include SRAM ports, arbitration logic, arithmetic area, physical timing, leakage and translation structures. This experiment measures issuer occupancy. It does not measure actual MSHR pressure, off-chip traffic or IPC. See the [prior closed-loop conventional comparison](../traversal/results/README.md) for a separate measurement boundary.

## Commands on Sacramento

Run inside the study checkout. The ignored capture files, graphs, frozen indicator streams, address and feedback records must already exist. Training and evaluation use CPUs. Commands regenerate reports and model images in this checkout.

~~~sh
cd /home/qianruw/cache/gem5_neural_prefetch
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python analysis/frozen_indicator.py --check-streams

python analysis/discover_data.py
python analysis/discover_train.py
python analysis/discover_replay.py
python analysis/discover_verify.py
python analysis/discover_minimum.py
python analysis/plan_io.py counter
python analysis/plan_io.py matched
python analysis/plan_targets.py
python analysis/plan_collect.py
python analysis/plan_shared.py
~~~

Use the training commands in [A](a/README.md), [range selection](advance/README.md) and [C](c/README.md) to refit. The checked-in integer images also support replay without refitting. The stored pilot and the in-memory engine use the same generation code. [All 32 paired tally rows agree](parity.csv).

~~~sh
python analysis/plan_io.py joint_811 --early
python analysis/plan_run.py pilot --build --stored
python analysis/plan_parity.py
python analysis/plan_select.py
python analysis/plan_test.py
python analysis/plan_audit.py
python analysis/plan_stress.py
python analysis/plan_peak.py
python analysis/plan_tables.py
python -m unittest discover -s analysis -p 'test_*.py'
python -m unittest discover -s sim/tests -p 'test_*.py'
~~~

To redraw all four pages from the published tables, run `python analysis/plan_charts.py` on a machine with Matplotlib. The large trace and graph files stay on Sacramento.
