# What does the neural prefetcher actually decide?

[Producer discovery](discovery.png) · [Design and reproduction](methods.md) · [Consumer position decoder](../dual/README.md) · [Retirement experiments](../critical/README.md)

## What happens when the Indicator lets a request through?

The original Indicator contains two MLPs. One decides whether to invoke local A. The other considers which consumers could benefit from one B root. A later completion can reuse a root grant only after publication. B learns which producer to use and reads its value separately.

An [open cutoff](../groups/README.md#do-the-current-gates-help) admits every request that finishes scoring. It retains the gate's computation and delay. Bypassing the gate frees those resources and can change the timing of later observations, grants and requests.

| Configuration | Gate computation | A address choice | B relation choice |
|---|---|---|---|
| Parent | Two active MLPs | Spatial CNN | Single-head cross-attention |
| Both open | Same reservations, scores ignored | Spatial CNN | Single-head cross-attention |
| Both bypassed | Removed | Spatial CNN | Single-head cross-attention |

All three retain eligibility checks, feedback, actual root data, translation, duplicate filtering and issue limits. We also bypassed each gate separately in the early windows. The [root price sweep](../dual/methods.md#can-changing-the-cutoff-explain-the-gain) kept both networks active and varied the cutoff for a B grant. That comparison used both early and later checkpoints. The [selected design](../admission/README.md) uses the broader cutoff.

[Paired IPC changes](../admission/paired.csv) · [Figure](../admission/ipc.png) · [Metrics and pressure](comparison_dual.csv) · [Logical capacity](footprint_dual.csv)

## Three places to apply attention

1. **A** can attend to its past spatial patterns and score nearby bins. We test one and two temporal heads. This changes how bins are scored, without giving A new address sources.
2. **B discovery** can attend to multiple legal producer records. A head helps choose a producer and transform, or abstain. Here we compare one, two and four heads, then put two heads on A and two on B at the same time. The two networks share MAC lanes and keep separate weights.
3. **B position** can attend across two consumers to predict where to read an index. The [separate decoder study](../dual/README.md) tests whether their deadlines justify the added latency. A second head on this decoder does not give the relation table more entries.

![Which producer changed and how long did the choice take?](discovery.png)

On 64,000 later queries, 6,085 have more than one available producer key. Using four heads instead of one improves useful-key F1 from **0.8093 to 0.8167**. Two heads score **0.8008**. A four-head scorer admits a different set of queries. On those admitted by both models with more than one legal key, four heads change just 22.6 of 2,592.8 choices per fit. The changes gain 5.6 correct selections and lose 2.0. Including admissions, the total is 342.2 gained and 182.2 lost. Most of the improvement comes from accepting or rejecting different examples.

The first seed's early screen favors four dimensions per head for both head counts. At the archived head's 68-parameter budget, two heads of width two and four of width one reach 0.8990 and 0.8860 early F1. The archived single head reaches 0.9031. At eight keys each of these needs 324 MACs. The modeled delays are 65 and 121 cycles for the normalized multi-head scorers, versus 12 for the original raw-margin scorer. The larger chosen models need 75 and 149 cycles. Estimated costs include serialization, normalization and division. The extra delay matters only on fresh scores. A stored relation can still supply a request while another observation waits.

[Calibration grid](screen.csv) · [Per-fit results](later.csv) · [Later summary](later_summary.csv) · [Isolated scorer cost](cost.csv) · [C++ parity](later_images.csv)

## How often does one field have a third useful destination?

We fitted transforms on earlier Fast windows, then counted distinct physical lines per dynamic producer on the later Fast gaps. The [extended view](fanout.csv) contains 6,397,437 producers with one target line, 53,459 with two and **366 with three**. Within this mapping, none had four gap lines. The third line occurred 101 times in BC Kron and 265 in SSSP Kron. Giving two choices to the highest-pending lines in hindsight leaves 2,513 of 256,475,086 observed pending cycles on additional lines. This measures concentration. An online selector may choose the wrong two.

The result depends on how we identify an edge. Following all observed latest register writers, even without a valid B transform, gives 1,221 producers with at least three gap lines. With a matching early transform on those register edges, only 146 remain. The extended view also accepts exact address matches to a previous producer when another operand was ready last. It can include coincidences and misses new relationships. In particular, the early transforms matched no later load in BFS Urand. Storing more consumers can still help through replacement and training dynamics even when a single value rarely needs a third simultaneous destination. [Edge-level counts](fanout_edges.csv) · [Per-window checks](fanout_audit.csv)

## A gate and the time needed to use it

The [early comparison](early_rank.csv) used the first fit on all eight early windows. **Removing only the B gate** was first. Geometric IPC rose 7.39% over the parent, with six wins, a worst change of −0.79% and 0.59% more DRAM bytes per instruction. Removing both gates gained 6.76%. Removing only the A gate cost 0.15%. The [single-consumer control](early_runs.csv) lost 1.09%, with a worst change of −10.77%. The four-slot table lost 0.02% when serving two and 0.07% when serving three or four.

B with two and four discovery heads lost 3.19% and 6.92% respectively. Running two discovery heads alongside two temporal heads on A lost 3.29%. Those systems also reduced traffic. Additional discovery work delays the availability of a relation, can change which offers survive and competes with A and the Indicator. The offline F1 gains need to justify that cost. The [eight later replays](later_runs.csv) check that the simulator reproduces the original neural parent. The [audit](later_runs_audit.csv) checks timing and event streams. The early ranking alone cannot establish how gate bypass or extra heads would perform on the later windows. [Early screen](choice.json) · [Reproduction and counter checks](early_runs_audit.csv)
