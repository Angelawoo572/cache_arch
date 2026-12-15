# Can the pointer arrive in time?

Waiting for a demand pointer gives the correct address for 261,044 of 261,477 later gaps at the two consumer PCs. Only **296** can still meet their recorded deadlines at an eight-cycle transform cost. Looking ahead one cache line in the pointer array gives fewer exact addresses (111,503), but **80,358** meet the deadline with historical root latency. Even a fixed 128-cycle root trip leaves **62,736**.

These are timing estimates **before issuer contention**. Every source can try, no Indicator refusal is applied and both legs have immediate access to translation and handoff. The numbers include overlaps with other paths. Use a shared replay to measure incremental coverage. No IPC change is inferred here.

[Learned links](root_links.csv) · [Payload checks](root_images.csv) · [Early distance choice](root_distance.csv) · [Early detail](root_dev.csv) · [Later windows](root_later.csv) · [Implementation](../../analysis/root_probe.py)

## Why fetch the pointer early?

| Later window | Target PC gaps | Demand return | Early root, historical service | Early root, 128 cycles | Median lead, return / early root (cycles) |
|---|---:|---:|---:|---:|---:|
| BFS kron | 32,552 | 66 | 4,968 | 2,193 | 11 / 115 |
| BFS urand | 184,115 | 4 | 51,135 | 39,280 | 1 / 510 |
| CC kron | 27,246 | 106 | 20,693 | 18,224 | 16 / 566 |
| CC urand | 17,564 | 120 | 3,562 | 3,039 | 7 / 202 |
| **Total** | **261,477** | **296** | **80,358** | **62,736** | |

The lead is measured from the trigger to the first exact demand issue, before spending cycles on the path. The eight-cycle transform results cover 0.11%, 30.73% and 23.99% of these two instructions' gaps. The historical estimate reaches just 1.14% of all 7,036,964 later gaps. BFS urand supplies 64% of that result.

A speculative probe at every eligible commit creates 1,629,688 root attempts touching 331,738 distinct lines summed across windows. Eleven attempts fall outside the graph image. Charge those attempts as well. Distinct lines alone cannot determine request traffic, since reuse depends on timing and capacity.

| Transform cycles | 2 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|
| Demand return | 314 | 296 | 271 | 222 |
| Early root, historical service | 80,887 | 80,358 | 79,616 | 78,037 |
| Early root, 128 cycles | 63,735 | 62,736 | 61,480 | 59,044 |

## What runs at the trigger?

Across the first 75% of sampled early events, count adjacent committed load pairs per program. The first load must return eight bytes. The second must come from a different PC and use an address within 63 bytes of that value. Keep the most frequent producer, consumer and signed displacement together, and the modal producer stride. The early BFS urand window contains neither load. The BFS link comes entirely from kron.

| Program | Producer → consumer | Initial displacement | Matching pairs | Stride |
|---|---|---:|---:|---:|
| BFS | `0x4042b4` → `0x4042be` | 0 | 119,388 | +8 B |
| CC | `0x4047ac` → `0x4047cb` | 0 | 696,570 | +8 B |

The published displacement follows the last qualifying pair whose **consumer committed strictly before the trigger**. CC later uses +4 bytes. This change must be observed before it can influence a query. See the [instruction audit](../feedback/oracle.md).

* **Return.** At demand issue plus recorded service, use the returned value and published displacement.
* **Early root.** At producer commit, request the current pointer-word address plus distance times learned stride. Save its word index and the displacement. Form the target address only after that word returns. Root latency uses a running average of completed producer services through this commit, initialized with the first observation and updated with one-quarter weight. Round to cycles and clip to 1–4,095. The 128-cycle run tests sensitivity to this assumption.

The serialized GAP graph supplies immutable pointer words for this experiment. We identify an array-base load from the training prefix and relocate the graph using the first observed base and committed pointer in each window. The CSR reader gives `index[u] = neighbor_base + 4 * offsets[u]`. All observed words match the reconstructed image in all seven nonempty windows. Later demand values are used only to verify the image. A hardware path needs the actual root line and its response data. This technique cannot establish values for a mutable array.

## Selection and scoring

The early validation suffix compares 1, 2, 4, 8, 16, 32, 64, 128 and 256 pointer words. For each distance, sum exact timely targets' recorded stall ticks across windows and average across the eight timing assumptions. Break ties by count and then smaller distance. **Eight words** wins narrowly over 16 on ticks (828.88M vs 825.60M) and more clearly on count (74,404 vs 45,631). Only eight words is scored here on the later windows. The binary exports contain all distances for independent early tuning of the shared scheduler.

Round the trigger up to the next CPU cycle. Charge 2 cycles of lookup, 6 for the frozen decision, the transform, 3 for translation and 1 for handoff. An early root adds 1 stride cycle, 3 translation cycles, 1 handoff and the root service time. The last handoff must occur by `floor((demand_issue - demand_service) / period)`. These windows have 250 ticks per cycle.

Count a unique later gap only if it is the next observed user of the predicted line within 1,024 cycles of the trigger. A simultaneous or intervening use by another load, including a split access, blocks the match. Exact credit also requires the consumer PC, byte address and immediately preceding dynamic producer's root word to match. The CSV distinguishes timely line matches from these stricter exact matches. Stall ticks weight the targets for ranking and do not estimate saved execution time.

## Reproduction on Sacramento

Run after the load traces and frozen Indicator samples exist.

~~~sh
cd /home/qianruw/cache/gem5_neural_prefetch
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s analysis -p 'test_root_probe.py'
python analysis/root_probe.py --jobs 4
~~~

The build phase writes `raw/relation/<window>/return.bin` and `root_d<D>.bin`. Each 32-byte little-endian record stores producer ordinal in `raw/m11/<window>/load.bin` (u32), signed displacement (i32), root and target virtual byte addresses (u64 each), service in cycles (u32) and payload validity (u32). Records are in commit order. Sort returns by issue plus service ticks. The early root's target and validity become visible only upon response. Use `--phase measure` to rerun scoring from existing records.
