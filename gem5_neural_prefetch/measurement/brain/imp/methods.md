# Comparing neural prefetching with IMP in gem5

[Detector](../../../sim/np_ext/imp_detector.hh) · [Cache interface](../../../sim/np_ext/imp_path.hh) · [Experiment](../../../sim/imp_trials.py) · [Counter checks](../../../analysis/imp_results.py) · [Packed state](storage.csv)

## Which part of IMP does this test?

Consider a sparse matrix multiply. A load reads a column number from a stream. A second load uses that number to read an element of a vector. Stride can recognize the column stream. The challenge is to fetch the vector element early enough to matter.

The [Indirect Memory Prefetcher by Yu et al., MICRO 2015](https://people.csail.mit.edu/devadas/pubs/imp.pdf) learns an address transform by comparing index values with subsequent miss addresses. Section 3.3.2 also describes two uses of one index and a second level of indirection. Those behaviors are common ground between IMP and B.

We compare four systems. Fast runs Stride and SPP throughout. Fast + IMP adds a detector based on sections 3.2–3.3 of the paper. Fast + B uses the neural producer path with A disabled. Full ML runs both Indicator decisions, spatial A and relation B. All four use the [same processor, hierarchy](../../../sim/configs/np_machine.py) and two-packet budget per aligned 16 cycles. Each supplemental path has eight output slots, at most one launch per four cycles, real cache data, the same translation model and L2 placement.

This is a full-cache-line adaptation to our machine. The original paper uses its own stream hardware, memory system and processor model. We keep Fast for stream prefetching, omit the optional partial-line mechanism from section 4 and use a common issuer. A standalone stock gem5 [IMP attempt](../../../sim/README.md) stopped when an index access lacked data. In that implementation the prefetch loop also uses the current index repeatedly. This comparison uses a separate implementation that reads a future element.

## How the detector works

1. At a demand read in L1, look up a stream by the index PC and element width. The query uses the request's virtual address. It has no access to the current load's eventual value. A trained entry projects a future address using its observed byte stride and a confidence-dependent lead. The prefetch table lookup takes two cycles. We assume lookup bandwidth for each notified L1 load. Translation, execution and launch still contend for shared resources.
2. Train in commit order with the actual returned value and the L1 miss bit retained from the demand probe. A tagged 256-slot array merges fragments. A tag mismatch skips training. An eight-entry queue publishes one update per cycle after a minimum four-cycle delay. A full queue drops the update. Speculative demand lookups can initiate traffic, while only retired loads update the patterns.
3. After two matching nonzero byte steps, allocate a trial using the observed index. Try four shifts, 2, 3, 4 and −3. Store a candidate base for each shift and up to four following demand misses. The second index must explain another miss at the same base and shift. A repeated scaled index supplies no new evidence. A third index without a match closes the trial. Retry delays double from one to 128 observations. A single stream jump retains the previously learned stride.
4. Matches on later demand addresses raise a three-bit saturating counter. An unmatched index overwrite reduces confidence. Underflow releases the transform. An entry can issue when confidence exceeds two. This follows the stock simulator's counter width and cutoff. We use the maximum confidence of the qualified ways to compute the shared lead in elements as `max(1, floor(max_distance × confidence / 7))`. The paper describes confidence growth without fixing all implementation choices.
5. The 16 fully associative prefetch table entries include secondary entries. The four pattern detectors and the prefetch table use LRU replacement, protecting ancestors during child installation. A stream can have two ways with two levels per way. A single future index read supplies both ways. The second level must wait for the first dependent field to return. Cache conflicts, translation failures, timeouts and queue limits can prevent an address from reaching memory.

The [detector tests](../../../analysis/test_imp_detector.cc) cover the paper's Figure 4, confidence, aliasing, two ways, two levels and eviction. The [issuer test](../../../sim/tests/test_imp_path.cc) changes the returned payload while holding the demand address constant. It checks the exact future field, the resulting dependent address, ordering after the return and suppression after translation failure.

## How we select and score

The [run driver](../../../sim/imp_trials.py) tests maximum leads of 4, 8, 16 and 32 from Figure 16 and adds 64 for the longer-lead hypothesis. All five settings run on all eight early graph windows. Rank by geometric mean IPC relative to the paper's default maximum of 16. Ties favor lower DRAM bytes per instruction and then a shorter lead. Retain the default and the global winner if different. No selection uses a later window or a non-graph program. The CSR smoke test checks operation only, reuses the paper setting and never participates in ranking.

Each finalist uses all 15 [evaluation windows](../transfer/methods.md). IMP is deterministic. The neural systems use the same five previously trained fits. The analysis pairs each fit with the same Fast and IMP executions. It checks manifests, input stamps, retired work, PC and virtual address alignment, per-load outcomes, ROB records and issue counters. It also compares timely gains and losses against IMP directly and identifies loads on which Fast recorded no timely use. We pool packet counts for accuracy and timeliness, pool original NoPF L2 misses for coverage and use geometric means of per-window IPC ratios. Timings, effects on DRAM, queue occupancy and translation counts accompany the performance numbers.

The [load-site analysis](../../../analysis/imp_sites.py) groups all retired loads by PC within each window. For each fit it compares Fast + B and full ML with Fast + IMP at the selected lead of 16. A gain is an original NoPF L2 miss served on time only by the tested system in that pair. A loss reverses the roles. The stall difference sums IMP minus test cycles with no retirement while that load awaited data at the ROB head. We count all loads for stalls, including loads outside the original miss set, and report gains and losses separately. The sums must reproduce each window's totals. These comparisons locate changes in stalls. The [separate delay experiment](../critical/README.md) tests sensitivity to data availability against Fast.

### Results of early selection

[All 40 executions](early_runs.csv) · [Per-load audits](early_audit.csv) · [Ranking](early.csv)

| Maximum element lead | Geometric IPC vs 16 | DRAM bytes per instruction vs 16 | Best IPC in early windows |
|---:|---:|---:|---:|
| 4 | −4.78% | −1.75% | 0/8 |
| 8 | −1.80% | −1.19% | 1/8 |
| 16 | Reference | Reference | 2/8 |
| 32 | −2.12% | +2.47% | 2/8 |
| 64 | −2.08% | +3.17% | 3/8 |

The paper's maximum lead of 16 also gave the highest geometric mean IPC. That leaves one primary IMP measurement per evaluation window. A lead of 64 won more individual windows but reduced BFS Urand IPC from 0.532 to 0.422. A single early choice prevents using a later program's outcome to set its own lead.

At 16, the early BC Kron run proposed 331,541 two-way plans. CC Urand delivered 12,244 second-level packets. Proposal counts refer to the detector output, before cache checks, translation and admission. These counters establish that both secondary modes were active.

### Does the training queue matter?

The first CSR measurement dropped 38,903 training updates out of 568,056 committed loads. We therefore repeat the paper's default lead on all 15 windows with a deeper training FIFO. The sensitivity check uses one slot per entry in the processor's 96-entry load queue. It leaves the eight-entry packet queue, the update throughput, launch spacing, lead and detector unchanged. The result never participates in early selection. A larger FIFO can delay publication as well as reduce drops. We track unobserved demand tags separately from update drops.

The [check](../../../analysis/imp_buffer.py) verifies the machine inputs, all arguments other than the descriptor, retired work and per-load records. The wider FIFO adds 88 entries of 212 bits plus 11 extra bits for head, tail and occupancy. Total packed capacity rises by 2,334 bytes after rounding. The two configurations run from separate executable snapshots. The current source supports both descriptors. The `wide_` tables report the same measures for this sensitivity test. The figure checks its IPC differences against an independent calculation from the buffer check.

## Storage and timing

The [capacity calculation](../../../analysis/imp_storage.py) retains the same link slots, translation jobs, packets and meter as the [two-way L2 issuer](../lists/storage_detail.csv). Both systems use the packed address and clock assumptions in the [storage study](../storage.md). Operand, PC and modular-base fields in the IMP detector remain 64 bits. Recency ranks encode LRU order. Configuration constants and simulator-only counters are excluded.

| State above Fast | Bits |
|---|---:|
| 16 prefetch table entries | 7,824 |
| 4 pattern detectors | 4,664 |
| 256 demand tags with validity and miss flags | 6,656 |
| 8 pending training writes and FIFO control | 1,706 |
| Shared traversal, translation and issuer | 63,550 |
| **Fast + IMP increment** | **84,400** |

This gives **1,561 bytes** for the two tables and **10,550 bytes** including the adapter and issuer. The [full neural system](../producer/footprint_dual.csv) uses 33,163 bytes above Fast. The packet budget matches, but the storage budgets differ. The paper's smaller estimate assumes an existing stream table and narrower fields. Our numbers describe logical capacity. They exclude wiring, comparator area, port replication and energy. The simulator's common feedback instrumentation has no input to the IMP algorithm.

## Reproduce on Sacramento

Run in the study directory with the [transfer observations](../transfer/methods.md) available. Use new binary paths for a new build so prior run manifests remain valid. The archived primary snapshot predates the optional training FIFO size. Use the buffer snapshot for that check. A fresh build supports both sizes.

```bash
set -e
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps:$PWD/analysis:$PWD/sim"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl"
g++ -std=c++17 -O2 -Wall -Wextra -Werror analysis/test_imp_detector.cc -o "$CACHE_ROOT/.runtime/brain/test_imp_detector"
"$CACHE_ROOT/.runtime/brain/test_imp_detector"
g++ -std=c++17 -O2 sim/tests/test_imp_path.cc -o "$CACHE_ROOT/.runtime/brain/test_imp_path"
"$CACHE_ROOT/.runtime/brain/test_imp_path"
python -Bu -m unittest test_imp_results
unset NP_HOLD_BUILD
bash sim/build_gem5.sh 4
image="$CACHE_ROOT/.runtime/brain/imp_live.opt"
buffer_image="$CACHE_ROOT/.runtime/brain/imp_buffer.opt"
if [ ! -e "$image" ]; then cp "$GEM5_BIN" "$image"; fi
if [ ! -e "$buffer_image" ]; then cp "$GEM5_BIN" "$buffer_image"; fi
export GEM5_BIN="$image"
python -Bu sim/imp_trials.py pilot --jobs 1
python -Bu sim/imp_trials.py early --jobs 8
python -Bu sim/imp_trials.py audit --jobs 2
python -Bu sim/imp_trials.py later --jobs 8
GEM5_BIN="$buffer_image" python -Bu sim/imp_trials.py buffer --jobs 5
python -Bu analysis/imp_storage.py
python -Bu analysis/imp_results.py --jobs 2
python -Bu analysis/imp_buffer.py
python -Bu analysis/imp_results.py --wide --jobs 2
python -Bu analysis/imp_sites.py
python -Bu analysis/imp_sites.py --wide
python -Bu analysis/imp_chart.py
```
