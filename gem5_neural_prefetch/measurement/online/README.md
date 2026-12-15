# Who should get the next prefetch opportunity?

[How the indicator and address paths connect](../routing/flow.png) · [Execution model and commands](methods.md) · [Logical storage and latency](storage.md) · [Per-run counters](runs.csv) · [Per-seed metrics](seeds.csv) · [Window means](means.csv) · [Paired comparisons](differences.csv)

**Give B priority. Keep the displacement vote. Reconsider when to ask about A.** On the eight short gem5 windows, B with its indicator raised IPC by 7.09% over Stride + SPP while adding 0.38% DRAM traffic. Enabling A as well reduced the improvement to 2.40%. Even an A that never issued a prefetch displaced useful work through its indicator queries.

The table-based D32 engine remains the strongest overall option at **+39.07% IPC** and **+10.43% traffic**. A one-link implementation reached +36.15%. The learned B path has a specific advantage in BFS Kron. No joint run here adds B on top of D32, so its incremental benefit over that engine is unknown.

![IPC change in each measured window](ipc.png)

### What ran

Sacramento completed **484 unique gem5 runs**. The main comparison has three deterministic controls × eight checkpoints and ten learned configurations × five training seeds × eight checkpoints. A follow-up adds three controls × five seeds × four BFS and CC checkpoints. Every simulation restores a checkpoint, warms for 250k instructions and measures 1M committed instructions. IPC uses the exact commit interval. DRAM traffic uses bytes per thousand instructions over the statistics dump, including 2,000–2,004 extra instructions.

These are short closed-loop measurements. The [previous replay](../routing/README.md) used different, longer regions, retained original producer and fill reservations, and held demand timing fixed. It credited A with 16,662 marginal timely loads in the joint experiment. Those loads show where a predictor could help. They cannot tell us how much processor time it saves under contention.

| Supplement to Stride + SPP | IPC | IPC change ± seed SD | DRAM change | IPC change without PageRank |
|---|---:|---:|---:|---:|
| None | 0.356 | reference | reference | reference |
| D32, one link | 0.485 | +36.15% | +10.28% | +38.37% |
| D32, full table | 0.495 | +39.07% | +10.43% | +41.60% |
| A only, MLP | 0.361 | +1.32 ± 0.06% | +3.89% | +1.53% |
| B only, vote | 0.381 | +7.09 ± 0.02% | +0.38% | +9.67% |
| A MLP + B, vote | 0.364 | +2.40 ± 0.11% | +3.46% | +3.05% |
| A MLP + B, Delta | 0.364 | +2.21 ± 0.14% | +3.41% | +2.77% |
| A counts + B | 0.365 | +2.64 ± 0.06% | +4.30% | +3.57% |
| A distance CNN + B | 0.366 | +2.82 ± 0.32% | +4.31% | +3.52% |
| A onset TCN + B | 0.364 | +2.22 ± 0.08% | +3.53% | +2.89% |

The [frozen indicator](../neural/frozen/README.md) stays unchanged across seeds. A and B use offline-trained integer weights. Each cell averages per-seed geometric means. The standard deviations measure sensitivity to training initialization. The workload families appeared during development. Excluding PageRank is a sensitivity check. The [earlier omitted-algorithm tests](../routing/README.md) provide separate evidence about transfer.

### B now needs permission

The [live path](../../sim/np_ext/online_path.hh) can learn a relation on a denied event. It must wait for an authorized score before generating the future pointer address. A child can start only after the field is readable in a live cache. With the B threshold forced above the byte range, **74,957 B queries across 40 runs produced zero permits, zero root requests and zero child requests**. The [directed test](../../sim/tests/test_online_path.cc) also changes only the returned pointer value and checks that the child address changes with it.

The selected B policy uses risk ≥ 32, with the utility cutoff at zero. Forcing every score to pass changes the number of root issues from 825 to 1,721 and children from 5,238 to 8,158 on average per seed. The selected gate saves 0.23% DRAM traffic at a 0.043% IPC cost in the paired comparison. Reusing A’s original thresholds on B costs 0.29% IPC relative to the selected policy. The MLP controls traffic. These results give little evidence of an IPC advantage from its B cutoff.

### Why A hurts the combination

![Shared compute pressure and IPC with A removed, blocked or active](pressure.png)

The **blocked A** experiment keeps its score requests and rejects every result. On BFS and CC the B-only path scores 89,488 opportunities and reaches +14.81% IPC. Adding just those blocked A queries cuts B to 12,567 opportunities and +3.33% IPC. The active joint path regains some performance, reaching +4.56%. Once we pay for A’s indicator, the address head can still do useful work. The expensive decision is asking about nearly every eligible load.

Over all eight windows, the selected joint path sees 1.82M failed compute reservations per seed, compared with 91,768 for B only. These are reservation failures across discovery and inference. They can include several operations per load. The 32-lane engine averages 35.74% occupied issue rounds in the joint case. Requests arrive in bursts, and an early reservation can wait on inputs. Mean occupancy hides that waiting. The blocked experiment isolates the cost of enabling A queries, including subsequent changes in execution and feedback.

### Which network earns its cost?

![Paired effects of changing the gate, displacement update or A network](ablation.png)

**B.** Attention with the vote beats attention with Delta in five of five pairs by 0.189 ± 0.074% IPC with A enabled. On the four pointer windows it wins all five pairs without A by 0.383 ± 0.043%, with 0.23% less traffic. Retaining the vote saves 512 B and one ideal root cycle. The vote still updates as real producer and consumer values become available. We would revisit Delta if multiple recurring displacements per producer became common.

**A.** The three-tap distance convolution beats the MLP on mean IPC in each seed, despite losing on fixed-trace reach. It needs 26 MACs per query and six cycles, compared with 76 and nine for the MLP. The count rule also beats the MLP in all five pairs. The spatial filter has a small mean advantage over counts that disappears outside PageRank. The TCN costs 220 MACs and 13 cycles. Its ordered history failed the [shuffle control](../routing/a/README.md). We would keep the distance filter as the neural candidate, alongside the count rule.

**Coverage by program.** With only B, BFS Kron gains 37.97% and CC Urand gains 26.17%. B records about 2,568 and 2,823 tagged child uses in those two regions. It records zero eligible B queries in CC Kron and SSSP Kron, where full D32 gains 75.03% and 54.79%. On BFS Urand, 318 children on average have zero surviving tagged uses. The difference between finding an edge, following it early enough and removing a critical stall matters here. Program name alone cannot select the path.

### Hardware and memory pressure

| Eight windows per seed | Fast | D32 full | B only | A MLP + B |
|---|---:|---:|---:|---:|
| L2 demand misses | 563,108 | 313,122 | 560,648 | 557,547 |
| L2 cycles blocked on MSHRs | 0 | 15,265 | 0 | 0 |
| Mean memory-controller read queue | 5.94 | 9.94 | 6.26 | 6.01 |
| Supplemental translation misses | 0 | 664,318 | 5,260 | 2,958 |
| MACs charged, millions | 0 | 0 | 47.38 | 173.85 |

The table engine trades substantially more translation work and memory pressure for speed. The simulator models a hit or miss delay and checks the x86 SE translation. It does not simulate a full hardware page walker. The [storage model](storage.md) assigns 13.91 KiB of packed state to B alone and 22.25 KiB to the joint path, incremental to Fast. Changing just the A model saves little storage because the distance bank dominates. No area or energy measurement is implied.

### What to test next

Keep the measured D32 engine as the performance reference. Test a low-cost trigger before spending a full A query. Preserve passive feedback during skipped events so that a cold stream can become eligible. Compare counts and the shared spatial filter under the same cap, with B priority. A separate test should let B compete with D32 for genuinely uncovered requests. The decisive evidence would be additional IPC at matched traffic over the full-length regions. The current study stops before those changes.
