# An entry point for a later query

[Findings](README.md) · [Previous comparison walker](../compare/methods.md) · [Lead experiment](../lead_probe/methods.md) · [Additional programs](../compact_extra/README.md)

## Which values are available?

The [comparison detector](../../../analysis/bst_detect.hh) shadows retired source writers on an x86 O3 core. A recent aligned load that matches a comparison operand supplies a tentative pivot. The other operand is the tentative key. If the key writer persists, exactly one field in the previous node must have returned the line of the next pivot. The detector accumulates evidence for the field offset on each side of a comparison under both signed and unsigned ordering. It requires a stable root and observed support for two different offsets. The [existing configuration](../compare/screen.csv) requires at least one supporting observation on each side.

At retirement of the first comparison in a later search, the key can come from a register writer or a load. No future key stream is required. A root, pivot offset or order change invalidates the [directory](../../../analysis/compact_dir.hh). No program identifier, tree size, load PC constant or address of a future node is supplied. The study uses static trees. A mutable tree can invalidate the relation even when the root stays put.

### A worked example

Suppose an earlier search for 43 reached a node known to serve keys 36 through 51. A bank with a bucket covering 32 through 63 and four sub-bits divides the bucket into 16 cells of two keys each. It can store cells 2 through 9 along with the line of the observed node. A later search for 41 falls in cell 4, so the line qualifies. Another bank can use a narrower bucket and remember a different node on a previous path. The scorer can pick either line. It never chooses a child by looking up the future search result.

Each bank indexes the ordered key by one more leading bit than its predecessor. The interval is intersected with that bucket. Both boundaries round inward to complete subcells. A write needs the original key's subcell to survive that rounding. Later qualifying nodes overwrite the same bucket. Separate four-entry queues publish at most one write per bank per cycle after two cycles of preparation. Only earlier releases are visible. Prefix compression can lose coverage, especially with narrow intervals or skewed keys.

Each deployed row stores 41 virtual line bits (VA 46 through 6), two four-bit endpoints, five bits of saturated depth, eight bits of query time, a source flag and a valid flag. We restrict writes to addresses from 4096 up to 2^47 exclusive. The clock wraps every 256 eligible lookups. This can misorder old candidates. It cannot widen an interval. A [boundary test](boundary.csv) exercises 75 index/precision pairs and 384,000 lookups with zero observed violations.

### Scoring up to four matches

The hardware removes duplicate lines. A miss skips the walk and one match bypasses inference. A multi-match supplies the same 14 four-bit features per candidate to each [integer scorer](../../../analysis/retain_models.hh). The six common inputs are key source, binned first-pivot service, base prefix width, subcell precision, the next four key bits after the base prefix, and number of distinct lines. Each candidate adds half-depth, its prefix width, low and high endpoints, distance to each endpoint, binned modular age and remembered key source. The address itself stays out of the network.

* **MLP.** A shared affine projection and clipped activation encode each candidate. A shared linear output gives one signed score per line.
* **Cross-attention.** The six common inputs produce a query. Each candidate encoding supplies a projected key and its value. Scaled dot products, an exponential lookup table and integer normalization give a weighted context. This context modulates each original encoding before the shared output. The two-head version splits the same hidden width into equal pieces and computes a context per head.
* **Launch.** Highest score wins. Ties use the earliest candidate in modular-age order. The [walker](../../../sim/np_ext/bst_path.hh) issues a real pivot read for the selected line. Each subsequent pivot-to-field step adds three cycles and each returned-pointer handoff adds two. The earlier sweep set a limit of 16 links and four live walks. The original future-key trigger separately has 16 walk slots and up to 24 levels. Fast, B, Gate B and the rest of A keep their prior settings.

## How selection works

1. [Build examples](../../../analysis/compact_examples.cc) from the original tree in search order. The first 60% train the scorers, the next 20% select replay settings, and the last 20% serve as a diagnostic. Clear the directory between splits. The eventual path supplies supervision only after lookup. For each proposed start, count remaining Fast gaps that could arrive by demand issue through the start and at most 16 additional links. The proxy assumes four cycles to launch, observed Fast service and five cycles between nodes. It omits contention and execution feedback.
2. [Sweep 65 layouts](geometry.csv) with 5–10 base bits, 2–4 banks, 0–4 sub-bits and up to 24 KiB of rows. Take the best available timely credit at budgets of 4, 8, 16 and 24 KiB with a preference for modular-age credit and smaller storage on ties. Training pools four layouts. Repeated examples across layouts do not represent independent searches. The live shortlist also includes layouts with high mean maximum depth per hit at 8, 16 and 24 KiB. After deduplication six layouts remain.
3. [Fit 360 models](rank_fit.csv) across three architectures, widths 2/4/8, two objectives, 48/128 Adam steps, learning rates 0.01/0.04, and seeds 811, 1627, 3203, 6419 and 12829. Balanced supervision equalizes mass between discriminating and indifferent examples. Contrast uses only choices with differing credit, subtracting the worst candidate's utility. Both normalize by the largest remaining utility and share mass across valid choices. For each family select the highest mean validation utility, breaking ties with latency, MACs, image size and training steps. All three selected contrast, width eight and 128 steps. The Python and C++ implementations agreed on 331,260 integer logits including padding across [validation](rank_selected.csv) and [diagnostics](rank_test.csv).
4. [Run 100 gem5 prefixes](screen_live.csv) on the original tree. Each measures one million instructions. The disabled and prior-directory arms must reproduce the previous cycles for every seed. Rank layouts by the geometric mean of IPC ratios across all three scorers and seeds. At the selected layout, choose the best five-fit geometric mean scorer. Keep this choice for the [full runs](plans.csv). Its 0.0015 percentage point lead over the MLP on the prefix gives weak evidence of superiority. Both alternatives run on the same full tree windows.
5. The [secondary precision sweep](../../../analysis/compact_precision.py) varies the sub-bits for the two largest two-bank configurations with each budget's prefix winner fixed. Reuse matching runs. Take the smaller budget's best prefix setting into [four full trees](small.csv). Also repeat all three rankers at the [best early precision](mid.csv) on the original budget. Each secondary result is paired against the original directory and the main plan, using the same seeds. The secondary checks do not change the 35-input plan. The 12 KiB and 24 KiB rows still physically allocate two four-bit endpoints when fewer bits are used.

The [training appendix](training.csv) uses the same complete five predictor images on five earlier training-only inputs. Keep those measurements out of the 35-input mean. The [IPC table](ipc.csv) includes all 40 rows in one file and the [set summary](ipc_sets.csv) separates them.

The original full tree overlaps the selection data. Use the other three sizes to judge transfer within the tree program. All four trees share code. Eight graph windows have been used in developing B. These measurements apply to the stated mix of inputs.

## What is charged and checked?

* [Logical storage](hardware.csv) inherits the 49,513 B estimate for Fast's learned extensions before the comparison walk. The [older ledger](../compare/hardware.csv) supplies the unchanged detector, bounds, walker and control costs. Each compact bank adds four 18-byte pending writes and a byte of queue pointers. We budget 12 B for the epoch, clock and layout, 85 B for four input tokens, full addresses, depth, age, logits and count, and the selected network image and scratch. Only one network is deployed. The estimate omits telemetry, simulator containers, spare modes, SRAM granularity, ports, wiring, energy and synthesis overhead.
* The [shared engine](../../../sim/np_ext/brain_path.hh) models 32 MAC lanes. A multi-match reserves it at the event and pays the network cycles, contention and four cycles for lookup and formation. A singleton uses three cycles. A rejected reservation or unavailable walk slot cannot launch. This schedule models latency, with no synthesized timing claim. The directory performs parallel reads and can write multiple banks on one verified edge.
* [Depth replay](depth.csv) replays ordered Fast comparisons from a cold directory. It checks each candidate against its original observed interval, traces the selected line on the eventual path and counts zero levels skipped on misses. The earlier directory includes its original eight-cycle update. The separate `common_multi_credit` counter applies MLP launch latency to all three choices to isolate which line they select. The `timely` replay counter charges each model's own latency. Neither replay predicts whole-program cycles. The depth-21 split comes from the [earlier pivot wait analysis](../compare/retirement.png) and never enters scoring.
* The [full-run audit](../../../analysis/compact_results.py) checks controls, the plan digest for each seed, and retired load PCs and byte addresses by ordinal. The five complete-system runs per window use the same weights across inputs for a given seed. Replicated baselines do not constitute independent fits. The two BFS windows have different ordered return-value hashes across the control arms. They use live values and are also excluded in a separate sensitivity row. The [additional-run audit](../../../analysis/compact_extra_results.py) describes those controls.
* IPC equals measured retired instructions divided by elapsed CPU cycles. Per-input means and aggregate IPC ratios are geometric, with equal input weights. Standard deviations are across five within-fit geometric mean speedups, in percentage points. Count totals are averages over fits. Accuracy is useful divided by issued packets, timeliness is useful divided by useful plus late packets, and coverage counts timely original NoPF misses. Gained and lost are paired changes in timely status relative to Fast. Rates pool counts. All packet metrics include Fast. The [pressure table](pressure.csv) divides summed DRAM bytes and MSHR blocking by summed gem5 statistics instructions. The first complete statistics dump includes up to 2,006 instructions beyond the fixed IPC region. The `dram_pooled_vs_fast_pct` field in the summary weights each statistics rate by the fixed ROI length and `dram_vs_fast_pct` compares equally weighted bytes per thousand instructions. MSHR and queue columns in the summary average windows. ROB pending sums the observed wait at the head of the reorder buffer. Attributing time savings to individual loads would require further interventions.

## Commands used on Tacoma

Start from the [existing tree captures, baselines and checkpoints](../compare/methods.md), with the original workspace layout on the simulation host. The run directories contain large binary traces that are separate from the versioned summaries. The earlier query controls and Gate A study have their own build manifests. A fresh simulator build requires regenerating results tied to its binary digest.

```bash
cd /home/qianruw/cache/gem5_neural_prefetch
source sim/env.sh
export PYTHONPATH="$PWD/analysis:$PWD/sim" NP_LOG_ROB=1 NP_LOG_OUTCOMES=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl" MPLBACKEND=Agg
export QUERY_CONTROL_BIN="$CACHE_ROOT/.runtime/brain/wide.opt"
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/compact.opt"
# To build a new simulator, run bash sim/build_gem5.sh 4 and use its gem5.opt.
out=raw/brain/compact
mkdir -p "$out"
g++ -O3 -std=c++17 analysis/compact_examples.cc -o "$out/examples"
g++ -O3 -std=c++17 analysis/qfield_test.cc -o "$out/check"
g++ -O3 -std=c++17 analysis/compact_depth.cc -o "$out/depth"
python -B analysis/compact_prepare.py
python -B analysis/cmp_fit.py --jobs 6
python -B sim/compact_live.py screen --jobs 19
python -B sim/compact_live.py plan --gate unique
python -B analysis/compact_depth.py --jobs 3
python -B sim/compact_live.py trees --jobs 15
python -B sim/compact_live.py transfer --jobs 15
python -B analysis/compact_results.py primary --jobs 3
python -B analysis/compact_wait.py --jobs 2
python -B analysis/compact_precision.py --jobs 14
python -B analysis/compact_mid.py --jobs 24
python -B analysis/compact_wait.py --mid --jobs 3
python -B analysis/compact_training.py --jobs 10
# Run the 14 additional windows using the linked transfer instructions.
python -B analysis/compact_results.py merge
python -B analysis/compact_plots.py all
python -B analysis/compact_index.py
python -B analysis/compact_pressure.py
```
