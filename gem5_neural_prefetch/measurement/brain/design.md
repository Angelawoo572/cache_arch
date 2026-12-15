# How a load becomes a prefetch

[One-page diagram](architecture.pdf) · [Neural Indicator](c/README.md) · [Spatial CNN](a/README.md) · [Relation attention](b/README.md) · [Selection protocol](protocol.md)

![Commit, inference, data return and shared issue](architecture.png)

## Why split the decision?

Start with the accesses that Stride and SPP still miss. The [earlier experiment](../triggers/README.md) asked whether a candidate could possibly arrive before demand. Across the later BFS Urand interval, 192,970 of 200,608 gaps had an A-only opportunity. In PageRank Kron, 1,552,890 of 2,305,107 had a B-only opportunity. The replay knows the deadline. The hardware must make a decision before that deadline is known.

![Early opportunities and stall sources](workloads.png)

The two sides answer different questions. The left side groups all Fast gaps by which candidates the earlier three-trigger experiment could deliver. A split load requiring both mechanisms contributes to the overlap. The right side groups remaining stall cycles among original no-prefetch L2 misses using offline address expressions. A direct pointer can explain the true address even when a local predictor could also have reached the same line.

Across eight later windows, **81.1%** of residual stall weight under Fast came from expressions involving a value multiplied by four or eight. Without PageRank the fraction was **68.2%**. Under the stronger D32 engine the shares were 72.1% and 49.8%. This explains why widening the transforms available to B matters. A neural ranker cannot recover an address its execution unit cannot express.

[Load opportunities and warning slack](opportunities.csv) · [Mechanisms by window](mechanisms.csv) · [Pooled weights](mechanism_summary.csv) · [Source tables and calculation](../../analysis/brain_opportunities.py)

## Walk through one dependency

Consider the observed BFS BUStep pair `0x4042b4 → 0x4042be`. The first instruction reads a pointer. The second reads from the address in that pointer. A small forward displacement from the first load cannot, in general, reach the adjacency list. These instruction addresses identify the example in the trace. They are absent from the model configuration.

1. On a consumer commit, B forms a query from the access and scores plausible earlier loads. Exact arithmetic checks determine which pointer or index transforms are possible. The learned null choice can reject all of them. Support requires repeated observations with distinct roots and values.
2. When a producer with a supported link appears again, the history lookup returns a future root stride and the published transform. The indicator can reject this opportunity, authorize the local generator, authorize the linked generator, or authorize both. The relation learner still observes rejected accesses. No speculative root can be issued by discovery alone.
3. For an authorized pointer plan, add the predicted byte stride times the calibrated pointer lead to the current producer address. Translate the root and check the cache. Read the requested field only when resident. A miss goes through the shared issuer and waits for the response. If the line never arrives in time, stop.
4. With the real payload, compute the target byte address. A direct pointer uses the payload plus a learned displacement. A scaled index uses the learned base plus the shifted field. The optional second hop uses another published relation and another actual cache read. No target PC or base is preinstalled.

For A, every distance bin represents four lines ahead of the current line. A five-tap filter slides across eight bins. It can recognize a band of useful distances while reusing the same weights at each position. The other three inputs shift the threshold on the whole set. The first available line in each selected bin becomes a target, subject to a four-line recent history. A can return an empty set.

## What runs online

| Stage | Persistent evidence | Learned decision | Timing boundary |
|---|---|---|---|
| [Indicator](../../analysis/brain_c.hh) | Tagged PC histories, eight recent outcomes and link context | Three action scores and three timing logits | Two cycles with reuse. A fresh result needs two cycles for lookup and eight more for inference before contention |
| [A](../../analysis/bitmap_a.hh) | Sixteen anchor lines per entry, decaying distance counts and past returns | Thresholded per-bin scores, up to four lines | Nine cycles after permission before contention |
| [B](../../analysis/typed_b.hh) | Recent committed operands, context counters, published links and delayed updates | Four-dimensional query and key projections with a null option | A new score needs 72–324 MACs plus link verification. Published edges serve later triggers |
| [Handoff](../../sim/np_ext/brain_path.hh) | Pending decisions, return tags and useful-line ownership | Reuse only a matching unexpired decision | Shared 32-lane array and finite queues |
| [Issuer](../../sim/np_ext/m9_engine.hh) | Translation, pending work and cache-line checks | No learned weight | A busy launch port reschedules ready work until expiry |

The gate can react to failures of **either** conventional predictor. It sees the current need bit, observed service and recent coverage evidence. The selected small model retains explicit Stride history. Separate SPP history is available to the richer models and omitted by the winning feature group. A late access, a miss and a tagged rescue all set the same need bit. A new miss changes that part of the reuse key only when the bit flips. A stale positive decision can still be costly if demand changes without changing the key.

The issue cap applies to the entire hierarchy. Every 16-cycle budget epoch allows two handoffs shared with Stride and SPP. The interval between learned launches is a separate constraint. A delayed plan can rebook a launch. Expiry, queue overflow, translation failure, a duplicate or an outstanding miss can still eliminate a request. The simulator models an x86 syscall-emulation workload with timed translation checks. It does not validate a full-system page walker or an RTL implementation.

## Feedback and attribution

The live path never retrains the weights. Committed observations update bounded histories even when no plan issued. On the gated A path only admitted decisions allocate A anchors. Later completed gaps or credited first uses update older anchors. The first actual A handoff for an anchor owns its one reward slot. All issued children and local lines can affect recent-line suppression. A tag collision can erase evidence. A use can arrive before a later issue from the same plan.

The inferred timing class changes how long a cached gate answer can be used in the adaptive arm. A near gap shortens the interval to one quarter, a farther gap to one half. The fixed arm ignores that distinction. Reuse starts from the initiating commit, requires a completed answer and never refreshes its age on hits. Timing logits in a fixed or fresh configuration still incur their modeled compute cost.

Training uses different labels for each decision. The gate predicts opportunity with a proxy schedule. A learns shared timely credit with extra weight for onset. B learns whether a proposed address relation repeats and can help on a later gap. Their offline scores have different denominators. End-to-end results must be measured in the cache hierarchy. A hit on a prefetch mark can coincide with no time saving, and suppressing a redundant request can accelerate execution without a new timely first use.

The [compact measurement stream](../../sim/np_ext/brain_outcomes.hh) records committed PCs, virtual addresses and outcomes only for reporting. It has no read port into the predictor. [Pairing and cohort definitions](coverage.md) explain why first-use gains can come from either remaining misses or other previously uncredited accesses.
