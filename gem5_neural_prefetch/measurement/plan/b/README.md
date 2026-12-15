# Can B discover a producer without being told its PC?

**Yes, for some pointer-plus-displacement accesses. A small comparator table already recovers most of them.** Cross-attention finds 42,453 distinct gap consumers that the comparator misses, and loses 43,339 that the comparator finds. Adding the delta rule further reduces total reach. The apparent advantage in raw match counts comes from forecasting the same consumer more than once. These comparisons precede the [root distance choice](../advance/README.md) and issuer.

[Learning code](../../../analysis/discover_train.py) · [Online state](../../../analysis/discover_online.hh) · [Integer pipeline](../../../analysis/discover_stream.hh) · [Later results](later.csv) · [Pair counts](pairs.csv) · [Original detector inputs](../../feedback/graph_inputs.md)

## What becomes visible at a commit?

A producer can enter the recent history when an eight-byte load returns a value in the low canonical user-address range, from 4 KiB through 2⁴⁷ − 1. This is a cheap filter. Integers can pass it. A consumer commit can teach the learner about any earlier entry in commit order up to 1,024 cycles old. It does not need an existing detector tag, a precomputed PC pair, or the graph's layout.

1. Use the current consumer VA and the recent returned operands. A short comparator checks whether any different-PC operand lies within ±63 bytes. If none fit, skip the neural query entirely. This saves MACs and confines the experiment to direct pointer relationships.
2. Project the consumer query and previously cached producer keys from eight signed bytes. The bytes encode a constant, two width indicators, within-line position, eight-byte alignment, approximate significant width, log service and observed gap. The query encodes the consumer address and each key encodes a returned word. Position embeddings express recency. No PC identity is a neural input.
3. Rank **all** live slots by the query dot product with each key plus its position embedding. A learned null key and calibrated margin can suppress every slot. Otherwise retrieve the winning slot. Verify that specific operand by integer subtraction and reject it on failure. Candidate addresses retain their exact bits.
4. Publish verified observations after compute and four extra cycles. A publication at the current cycle remains invisible. The next accepted producer advances its own stride state and reads the previously published relation. It can propose the current value plus a displacement or ask for a future root. The consumer that trained this update cannot benefit retroactively.

The learning target uses the smallest absolute verified displacement in the 16-slot training history. Nearest ties split mass. If no nearest slot is represented inside the model's history, train the null class. The label is a **proxy**. Two independent pointers can name the same region. An exact nearest comparator would solve this proxy by construction. What matters is how well a learned relation predicts later instances, then whether the resulting request is timely.

## Online update

A 16-entry, four-way table uses the producer PC as a tag. It keeps a majority candidate consumer, support, displacement vote and observed stride. The counter controls choose the most recent compatible operand. Repeated observations of the same root address do not increase support. A new competing consumer first weakens the current vote. The confidence byte packs bounded consumer and stride strengths into a common feature. The byte uses a saturating 12:5 packing of the two four-bit strengths. These fixed coefficients are implementation choices.

The delta variant also stores a signed 4 × 4 matrix per producer. The two phase bits are stride agreement and address bit 6. They select a four-component Walsh key with entries ±½. The supervised value identifies zero displacement, plus or minus the consumer width, or another verified displacement kept in an integer side field. For each accepted observation, read the current prediction and add its residual.

~~~text
predicted = M k
M ← M + β (one_hot(observed class) − predicted) kᵀ
~~~

The implementation uses 16-bit entries, signed adds and shifts. An unseen phase falls back to the integer vote. This is a contextual delta-rule memory inspired by DeltaNet, with fixed orthogonal keys and a swept update rate. There is no online backpropagation, learned update gate or second network that sees future addresses.

## Selection and generalization

The [reservoir census](census.csv) counts 42,631,797 later queries with recent history, of which 6,375,845 have at least one compatible operand and 4,407,308 have multiple. Training and evaluation independently sample up to 8,192 queries per split and window, including negatives. We train on the early prefixes, calibrate on the early suffixes, and evaluate the later windows after freezing. All learned comparisons use seeds 811, 1627, 3203, 6419 and 12829. The omitted-program runs exclude that entire algorithm during weight fitting and threshold calibration. They retain the pooled architecture and memory settings, then initialize online state empty.

The [early sweep](dev_summary.csv) compares history lengths 4, 8 and 16, widths 2 and 4, learning rates 0.006 and 0.015, and epochs 2, 5 and 10. For each integer model, choose the null margin maximizing nearest-slot F1 on the early suffix. The four-slot, width-four fit wins at 0.006 and ten epochs with F1 0.53649 ± 0.01372. Across [later samples](test.csv), F1 is 0.49838 ± 0.01498. Retraining with zero position embeddings lowers it to 0.25828 ± 0.02074. Leave-one-program-out F1 ranges from 0.00695 for SSSP to 0.77373 for BFS. The dense runs below include finite queue effects and evaluate a different target.

For [memory selection](memory_choice.csv), replay the complete early histories. Score only suffix forecasts with a full 1,024-cycle horizon. Maximize the number of exact predictions whose linked consumer is a gap. At two required observations, rates ¼, ½ and 1 produce 118,189, 119,125 and 119,124 such events. Requiring four at ½ gives 119,119. The selected rate and support barely separate from their neighbors.

## Dense forecast audit

For each emitted producer, search up to the next 16 committed loads and 1,024 cycles. Stop when the same producer recurs. A link means the predicted consumer appeared. Exact means its **first** VA equals the current returned operand plus the predicted displacement. An exact gap also requires that consumer to be uncovered or late under conventional prefetching. Multiple producers can predict one consumer. Each count here is a forecast, so it can include repeats. The retrospective search never updates the model.

| Variant | Forecasts | Linked | Exact | Exact gaps ± SD | Occupied cycles |
|---|---:|---:|---:|---:|---:|
| Exact counter, 16 recent | 1,944,713 | 1,180,505 | 941,395 | 196,745 | 0% |
| Exact counter, 4 recent | 1,878,688 | 1,121,584 | 941,385 | 196,737 | 0% |
| Delta only | 2,141,993 | 1,248,104 | 956,707 | 198,019 | 3.25% |
| Attention only | 2,720,296 | 1,396,570 | 983,901 | 208,740 ± 350 | 6.18% |
| Attention + delta | 2,855,152 | 1,470,019 | 970,144 | 207,851 ± 250 | 8.14% |
| Remove position and retrain | 3,663,774 | 2,046,876 | 1,040,256 | 203,612 ± 3,168 | 7.86% |
| Leave program out | 2,984,417 | 1,611,310 | 959,417 | 207,177 ± 671 | 8.05% |

Only the long exact counter uses 16 recent values. All other variants use four. The exact controls pay no learned MACs. They still need comparators, stride logic and tag state. The dense results use all later commits including the window tail. The logging study excludes incomplete horizons.

### How much of the gain is duplication?

For a geometric control, choose the compatible operand with the smallest absolute verified displacement and resolve ties in favor of the newest. This gives the exact training proxy when all 16 slots are present. Use the same vote table, support of two and publication delay. Count each correctly forecast gap **consumer ordinal** once. Gained and lost compare the resulting sets with the four-slot geometric control within each window.

| Method | Distinct gap consumers | Gained | Lost |
|---|---:|---:|---:|
| Minimum displacement, four slots | 196,718 | — | — |
| Minimum displacement, 16 slots | 196,718 | 0 | 0 |
| Recent compatible counter, 16 slots | 196,713 | 0 | 5 |
| Recent compatible counter, four slots | 196,713 | 0 | 5 |
| Delta only | 196,702 | 1,328 | 1,344 |
| Attention only | 195,833 ± 4 | 42,453 | 43,339 |
| Attention + delta | 194,297 ± 128 | 33,931 | 36,352 |
| Leave program out | 194,279 ± 185 | 33,382 | 35,821 |

[Paired consumer sets by window](consumers.csv) · [Pooled means and seed spreads](distinct.csv)

The two learned paths change **which** consumers they find. A gain of 33,931 here concerns current-address agreement. Only an issuer replay can show how many independent requests would arrive in time. We added the geometric comparison after training as a diagnostic. No learned threshold was changed.

### What happened on the two original loads?

For each later C event from the [earlier detector study](../../feedback/graph_inputs.csv), inspect the last preceding dynamic instance of its audited producer. Look up exactly that ordinal in the model's already exported producer stream. Require the predicted consumer tag and VA to match. The named PCs enter this retrospective analysis only. The older C snapshot and the new producer stream have different write and lifetime rules.

| Consumer | C events | Prior snapshot exact | Counter exact | Attention + delta exact | Available before commit | Before demand issue | Service fits |
|---|---:|---:|---:|---:|---:|---:|---:|
| BFS `0x4042be` | 352,626 | 0 | 260,521 | 257,794 | 247,393 | 27,894 | 6,384 |
| CC `0x4047cb` | 370,301 | 43,641 | 370,299 | 364,439 | 345,781 | 285,420 | 71,521 |

The final three columns use attention + delta. “Service fits” means the producer's rounded commit cycle plus discovery delay and the recorded consumer service would fit by demand issue. It assumes immediate handoff and includes consumers already covered by conventional prefetching. This optimistic check omits issuer, translation and competing work. [Full audit](audit.csv)

In BFS the value at `0x4042b4` gives the current consumer VA. In CC the value at `0x4047ac` plus four gives the audited address. The online table must discover both relations from operand observations. The BFS result illustrates the key limitation of waiting for a producer commit. The predictor can often name the consumer by the time it commits, but its demand is already in flight. That is why the next experiment tries reading a future root.

## Hardware and timing assumptions

The integer predictor uses 84 signed byte weights and a signed 32-bit margin. It schedules a 32-MAC projection for each accepted producer and each queried consumer, then 4 MACs per active slot and another 4 for the null key. Charge 16 MAC-equivalents each for a delta read and write on a verified update, and another 16 for a supported source read. The fixed Walsh signs could use simpler hardware. A FIFO admits eight compute jobs. A separate finite queue holds eight delayed writes. Snapshots use only observations available at admission. Queued key work precedes dependent query work. A full queue drops work. Busy cycles include partly occupied final rounds. The independent trace assumes no additional competing work.

| Lanes | Mean MACs per cycle | Occupied cycles | Dropped queries | Dropped producer jobs | Exact gaps ± SD |
|---:|---:|---:|---:|---:|---:|
| 8 | 1.745 | 22.32% | 997,446 | 4,088,772 | 180,167 ± 715 |
| 16 | 1.966 | 13.14% | 794,196 | 2,172,198 | 199,214 ± 187 |
| 32 | 2.122 | 8.14% | 255,502 | 909,135 | 207,851 ± 250 |

Even the 32-lane case drops work during bursts. The [per-window records](main.csv) show another 33,439 delayed writes discarded on average across the eight later windows. These are modeled resource counts. They do not measure silicon area, energy, clock frequency or IPC.

A packed allocation for the selected model uses 638 bits per producer row including 256 matrix bits, 290 per recent operand with its projected key, 246 per pending write and 32 per compute completion stamp. With the weights and cutoff this totals **14,296 bits or 1,787 bytes**. Reserving another 192 bytes per queued job for private snapshots of all four recent operands and current context brings that to 3,323 bytes before arithmetic scratch, ports and control. This estimate excludes [the distance head](../advance/README.md), the issuer and root payload buffers. Replay container and debug fields are outside the packed estimate.

## Reproduction on Sacramento

Run from the study root after preparing the load streams, frozen C anchors and original [graph audit](../../feedback/graph_inputs.csv). The standalone verification checks C++ against NumPy for 1,966,080 integer slot and margin decisions. It also checks export consistency, including 1,036,407,434 scheduled MAC cycle records in the primary and ablation streams. The generated traces remain under the ignored raw directory.

~~~sh
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 15 python analysis/discover_data.py
nice -n 15 python analysis/discover_train.py
nice -n 15 python analysis/discover_replay.py
nice -n 15 python analysis/discover_verify.py
nice -n 15 python analysis/discover_minimum.py
nice -n 15 python -m unittest discover -s analysis -p 'test_discover*.py'
~~~
