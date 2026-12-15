# Which predictions should the indicator admit?

**The old B path could fetch a pointer without asking the indicator.** The [original experiment](../plan/README.md) protected the original event slots and let newly discovered B edges bypass them. The optional later gate was off. This revision charges B a real query before address generation and checks the resulting permission on every continuation.

[Indicator inputs and parity](c/README.md) · [A targets, TCN and distance convolution](a/README.md) · [B attention and Delta controls](b/README.md) · [All later comparisons](test_summary.csv) · [Per-window results](windows.csv)

![Producer and consumer decisions through a shared MLP](flow.png)

## What changed

A and B can each pass, both can pass, or neither can pass. The shared 21 → 4 → 2 integer MLP estimates future gap risk and timely utility. Each query costs 92 MACs with four cycles between launches and six cycles of latency after lookup on the 32 lanes. The decision uses two thresholds per path. There is no fixed target activation rate.

- **A** reads the current load and the last published state of its own PC. The existing gate requires utility ≥ 1 and risk ≥ 32 on the byte scale. A distance head can still decline to send. The selected MLP uses eight histogram bins, a useful fraction and a byte step. This configuration dropped current service from the address head. The indicator retains timing and service features.
- **B** discovers relationships in the background. A consumer query attends to the history of potential producers. Verified producer values and consumer displacements update a bounded table. On a later producer commit, a supported relation supplies the consumer PC for the indicator. This allows it to read the consumer’s history before fetching a future pointer. The selected threshold is risk ≥ 32. Utility was swept and its cutoff fell to zero. The two scores remain available.
- A B permit belongs to that dynamic producer. At the selected lead, the root address is the current producer address plus eight learned producer strides. A returned pointer plus the learned displacement supplies the child. A hit or merge needs the same permission. The [replay](../../analysis/plan_engine.hh) checks origin and time at root, return and child. Rejecting a query consumes compute but no address slots. Discovery can still observe subsequent loads. The original producer and fill events retain their original slots in this comparison.

The [control that blocks B](test.csv) received real opportunities but issued **zero roots and zero children** in all 40 window and seed pairs. The original score stream matched across 124,550,810 event positions. On average B had 3,137,477 opportunities. The queue could not accommodate 246,011, the MLP rejected 495,445, and 2,396,020 received permission. Of these, 349,986 required a new root issue. Existing lines and outstanding reads can supply many children. The legacy optional post-plan gate counters stay zero. Use `evaluated`, `rejected`, `allowed`, `root_tickets` and `child_tickets` for the new check.

## What the comparison measures

The [early screen](screen_summary.csv) crosses four utility cutoffs with five risk cutoffs on the first seed. Each utility setting contributes its best risk setting to the [five-seed gate comparison](thresholds_summary.csv). We then compare [address heads, root distances and discovery alternatives](design_summary.csv). The prior early distance of eight wins again against 2, 4, 16 and 32. We [lock](selection.json) the highest mean development net among gated neural A designs with attention and a vote. The count rule won the unrestricted comparison, 72,922 to 71,449. Ties use fewer issues. The extra spatial convolution was proposed after seeing the TCN result. Its parameters use development data, and we report it separately as exploratory.

For each seed, sum the eight later windows before comparing variants. Net counts are new timely **whole loads** minus formerly timely loads now lost, relative to the same 749,118-load frozen preset. The denominator is 7,036,964 conventional gaps. Other programs share the training workload families. The omit rows refit A and B excluding the tested algorithm while retaining the indicator and shared architecture choices. Previous experiments informed this revision, so these windows are a comparison set with known behavior.

| Configuration | Net loads | Without PageRank | Supplemental issues |
|---|---:|---:|---:|
| Original ungated B, Delta, earlier A | 79,421 | 75,428 | 2,128,513 |
| Same new A and B, skip B query | 83,228 | 79,980 | 2,192,364 |
| Pay for B query, always allow | 83,689 | 80,155 | 2,209,962 |
| Original thresholds on both paths | 84,493 | 79,341 | 1,990,246 |
| Selected MLP and attention with vote | **85,076** | **80,104** | **2,013,458** |
| Restore Delta on B | 80,506 | 75,462 | 1,942,843 |
| Replace A with counts | 86,028 | 83,159 | 2,109,446 |
| Replace A with onset TCN | 85,156 | 79,687 | 1,942,790 |
| Replace A with spatial convolution | 83,830 | 79,486 | 2,073,895 |

The selected pair gained 87,923 and lost 2,847. Removing A lowers net by 16,662. Removing B lowers it by 52,041. These are marginal changes under contention. Adding them does not recover the total. BFS and CC alone contribute 80,095. BC and SSSP together contribute eight. A separately trained onset MLP reached 85,989. It stays a diagnostic because it lost to the selected MLP on development data.

![Net changes across matched comparisons](paired.png)

### Is B filtering useful?

Compared with paying for every query and passing every score, the cutoff saves about 197,000 issues and adds **1,387 ± 24** loads. Excluding PageRank it loses **51 ± 5**. The [utility head](c/README.md) also ranks poorly outside PageRank. It is reasonable to use this MLP for admission now. It would be premature to say it has learned which BFS or CC pointer is worth the bandwidth. A future utility target should compare the incremental value of admitting this root with skipping it at the same occupancy and deadline.

### Does B need Delta?

Dropping the 4 × 4 phase matrix adds **4,570 ± 1,580** net loads, winning all five seed pairs. Omitting the tested algorithm from A and B training gives +2,606 ± 377. Removing PageRank gives +4,642 ± 1,586. The [separate timing experiment](b/README.md) finds both worse displacement selection with Delta at matched timing and extra cost from scheduling. The vote saves 512 bytes across 16 entries under the [prior storage model](../plan/storage_bits.csv). The online vote keeps learning. This comparison says little about workloads with many competing offsets per producer.

The geometric baseline still matters at very low bandwidth. At caps of 4, 8 and 16 requests per 1,024 cycles, attention obtains 31,596, 60,070 and 82,777 net loads. The geometric control obtains 31,576, 58,464 and 73,644. The caps match. Realized traffic differs.

### Can A benefit from another neural network?

[The new targets](a/README.md) ask which executable line would finish a load in time. They reward first gaps and account for address computation delay. The [temporal convolution](https://arxiv.org/abs/1803.01271) can use ordered snapshots. Shuffling and retraining it increases joint net by 199 ± 233. There is no reliable advantage from this ordering. A three-tap spatial filter shares weights across adjacent distance bins. It is a different way to use locality and needs just 26 MACs. In isolation it improved first-gap coverage, while the joint comparison favors the original small MLP by 1,246 ± 1,198.

| A choice | Read and update MACs | Cycles | Weight bytes | Other storage |
|---|---:|---:|---:|---|
| Counts | 0 | 1 | 0 | 7,911 B |
| Distance MLP | 76 | 9 | 132 | 7,911 B |
| Spatial filter | 26 | 6 | 12 | 7,911 B |
| Onset TCN | 220 | 13 | 310 | [7,911 + 768 + 80 B](a/selected.csv) |

The count rule exceeds the selected MLP by 952 ± 1,644 loads. This falls inside two paired standard deviations. The reliable evidence is the value of **per-load feedback**. The standalone A test still misses the earlier six-of-eight requirement. None of the A variants earns a universal recommendation. These costs cover the indicated components. They exclude SRAM layout and wiring. The [paired differences](paired.csv) report variation with initialization. Generalization to new programs remains uncertain.

## Reproduce on Sacramento

Use the [earlier records](../plan/methods.md) and follow [A](a/README.md), [B](b/README.md) and [indicator](c/README.md) first. Run from the study directory. Fixed-trace replay reconstructs pointer values from checked immutable images. IPC, service-time changes and pollution require live simulation.

~~~sh
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python analysis/frozen_indicator.py --check-streams
python analysis/path_eval.py --build
python analysis/path_select.py gates
python analysis/path_select.py readout
python analysis/path_compare.py
python analysis/path_compare.py --conv
python analysis/path_summary.py
python analysis/test_path_admission.py
python analysis/path_charts.py
~~~
