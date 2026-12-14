# Level 3 · When will the next demand need help?

[Measured M10 results](README.md) · [Workload evidence](../traversal/ML_DISCUSSION.md) · [Architecture comparison](../traversal/architecture_review.md) · [Hardware accounting](../traversal/hardware.csv)

**Keep conventional prefetching running. Predict the next gap early enough to do something about it.** A stride can change while SPP still delivers the line. A perfectly stable producer can feed a consumer whose next address depends on data from another page. Both observations matter more than the confidence of one engine.

M10 tested two fixed lookaheads, eight and 32 loads at the same PC. The cycle distribution below motivates a broader Level 3 target. We have yet to train a predictor of that distribution. M11 through M16 stay in the plan. The next experiment is pending discussion.

## What the three levels know

| Level | Question | Evidence available at the decision |
|---|---|---|
| 1 | Did this demand just expose a gap? | A demand L2 miss or a late merge recorded for either engine by commit. This can warn about a continuing burst. |
| 2 | Has this stream started to fall behind? | PC, offsets, recent deltas, run length, intervals, completed service times, resolved joint outcomes and queue pressure. |
| 3 | Which future access will fall behind, and when will it issue? | Level 2 history plus earlier producer and consumer observations, exact transforms when available, and the age of the evidence. Forecast both the first gap after a covered load and the next gap during a burst. |

In the [M10 replay](../../analysis/warning_history.cc), Level 2 adds ten per-PC statistics to eleven local inputs. These include the current outcome, gaps in the latest eight and previous 24 positions, late merges, timely counts by source, history length, mean service time, mean commit interval and their ratio. Four more inputs use the most recent earlier S10 sample of L2 and L3 in-service MSHRs and the two prefetch queues. Sampling can miss a short burst.

The [M9 detector](../../sim/np_ext/m9_detector.hh) has 16 slots. Replay exposes a relation only after the four-cycle observation delay has elapsed. A 64-entry tagged history supplies the latest matching producer, including earlier committed slots in the same tick. The ten additional inputs summarize active incoming and outgoing edges, producer availability, age, step stability, shift, page comparisons, low value bits and PC. We assume no backlog or dropped observations. No traversal requests enter this replay. A [prefix test](../../analysis/test_warning_fast.py) changes later values and outcomes and checks that earlier features stay identical.

In the [tables](fast_levels.csv), `L2_rel` isolates these relations. `L3` adds instruction class, width, previous control and source count. `L3_full` also adds recent values, nearby PC context and a register-writer signature. These names identify input ablations. The Level 3 task can use the smallest input set that works.

## What I would predict

At each eligible event, choose a stream we already know about, starting with this PC or a consumer linked to the current producer. Keep two questions separate.

1. **When will Conventional leave a gap?** Label the first future demand in that stream with a joint gap. Record its distance in dynamic loads and its issue time relative to this event. Distinguish no gap within a fully observed horizon, a demand that has already issued, and a demand still ahead. Exclude truncated tails. Retain whether the stream was healthy or already in a burst.
2. **Can we contribute before then?** Given only the state visible now, can a direct line or a bounded plan reach that demand before issue? Charge inference, queueing, translation, service and each dependent read. A positive answer must name a legal action. Give credit once per demand and keep a separate count for demands that the M9 table already serves.

I would start with a small distribution over time ranges, including an already-issued outcome. Compare it with a simple estimate from past intervals and service times. Choose ranges on training data and sweep their number. The 144-cycle screen in M10 is one accounting example. A direct line and a two-hop plan have different deadlines.

Keep the scratch state small. The replay stores 32 full timestamps and 32 service samples per PC, **32 KiB** for 64 entries before metadata. Its four 32-bit feedback masks per PC add **1 KiB**. The [entire M9 engine](../traversal/hardware.csv) was estimated at 9,292 bytes of additional logical state. Compare short counters and rolling estimates with the full history before allocating memory for learned state. Account for tags, reads, updates and in-flight work alongside weights.

## How this changes the A + B design

| Earlier result | Consequence for the next comparison |
|---|---|
| [M10 timing](fast_timing.csv) shows opposite signs of lead for BFS and PageRank at the same distance range. | Test an earlier producer event or an arriving line when consumer commit comes too late. Measure the change in reachable demands before changing the encoder. |
| [M9 distance sweep](../traversal/results/persistence_summary.csv) found another timely distance for 48.91% of D32 residual stall weight. Persistent misses and late merges carried another 47.79%. | Score earlier delivery of a known address separately from finding a missing address or producer. |
| [M9 output study](../traversal/slots.md) found four slots could express 75.04% of the extra reach of unbounded field selection on conventional fills. PageRank dominated that gain. | **A** generates a small set of lines directly. **B** selects a root, relation, distance and fields for bounded traversal. Compare A, B and A + B with equal delivery budgets. Allow an empty set. |
| [M9 performance](../traversal/results/README.md) favored D32 over D64 even with fewer net timely uses. One wide CC setting raised traffic to 2.835 times Fast and lost IPC. | Keep conventional requests moving independently. Share the issuer, deduplicate physical lines and measure displaced timely uses, traffic, pressure and fixed-work IPC. |

The [earlier ChampSim and gem5 measurements](../../README.md) also make a small lookup or timing rule a meaningful control. For A, test whether a causal temporal convolution learns more from local history. For B, compare a tagged lookup, sparse cross-attention over observed producers and a delta update to associative memory. Hold state, latency and throughput budgets comparable. Keep exact values and address arithmetic in integer hardware. No workload names, specific PC pairs, winner distances or fixed 90/10 routing rule belong in the predictor.

Learn weights offline. During replay and online inference, update state in event order from available observations and resolved feedback. Associate each delayed result with its original request and slot version. Recheck timing when a field arrives. Report the fraction of events that activate ML separately from its share of requests and bytes. The proposed 10% is a budget to test.

**Decision for discussion.** How many gaps can we actually reach if we move the observation earlier? I would compare consumer commit, a linked producer and a conventional fill on the same demands, then decide how much history and computation the indicator deserves. Keep the milestone order and review each result before moving on.
