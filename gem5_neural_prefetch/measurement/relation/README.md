# Fetching a pointer before the dependent load

**The pointer value is useful, but waiting for it leaves almost no lead time.** An early pointer read adds **42,524** timely whole loads over the compact commit rule. Waiting for demand return loses 176 on balance. Both results include competition with the existing issuer.

There is a catch. The frozen commit gate admits the producer on only **2 of 1,629,688** eligible later opportunities. Both admissions yield zero incremental coverage. The positive result requires a separate trigger on the learned producer relation. It measures the opportunity for this path before building a neural selector. We keep the indicator weights, scores and original decisions intact.

[Three figures](Pointer-Paths.pdf) · [Link discovery and address validation](root_probe.md) · [Per-window admission audit](root_edges.csv) · [Shared replay](root_shared_later.csv) · [Joint comparison](root_joint_summary.csv) · [Distance predictor](../feedback/README.md)

![Existing gate, compact A, speculative pointer path and two shared handoffs](paths.png)

## Why these two instructions?

The earlier [instruction breakdown](../feedback/oracle.md) traced 94.67% of the original neural ranker's net gain to two loads. The most frequent qualifying pointer pairs in the early training prefixes independently recover the two relations. Program and address literals are absent from the issue policy. This experiment is limited to BFS and CC. One active pair per program does not test selection among unrelated producers.

| Program | Producer | Consumer | Learned early stride | Observed later address |
|---|---|---|---:|---|
| BFS BUStep | `0x4042b4` | `0x4042be` | 8 B | Returned pointer |
| CC Afforest | `0x4047ac` | `0x4047cb` | 8 B | Pointer + 4 B |

Both displacements start at zero. Only a prior adjacent consumer commit can update the displacement. The current producer address and learned stride generate the root. The replay uses the immutable graph image to model response data, with a check against every observed pointer. It does not look ahead in the demand stream for the value. A mutable array would require a real memory response. Future labels are stored [separately](../../analysis/root_edges.py) and read only after issue.

Among 261,477 gaps at the two target PCs, the original return identifies 261,044 exact targets before checking deadlines. Only 296 remain timely before queueing. The early root names 111,503 exact targets, of which 80,358 are timely under estimated root service. A fixed 128-cycle root trip leaves 62,736. These are pre-issuer counts, including overlaps with other predictors.

![Pre-issuer exact targets and shared-issuer incremental coverage](gains.png)

## Which policy did early validation choose?

1. Compare lookaheads of 1 through 256 words in powers of two. Maximize mean timely stall ticks across the early validation suffixes, four transform delays and two root service models. Eight words wins over 16 by a small margin on ticks. This is 64 bytes at the learned stride. [Distance table](root_distance.csv)
2. Keep the conservative 16-record count rule at C. For B, vary the sampling interval across 1, 2, 4 and 8 qualifying producers and the root buffer across 0, 1, 4 and 8 entries. Each candidate runs at transform delays 2, 8, 16 and 32 cycles and with historical or fixed 128-cycle root service. Choose mean incremental net, then stall ticks, fewer handoffs and smaller storage. Trying every producer with four retained lines ties eight entries and wins the storage tiebreak. One entry is close at +46,559 versus +46,729 in early validation. [16 policies](root_shared_choice.csv) · [128 timing cases](root_totals_dev.csv)
3. Score the locked plan and controls on the four later BFS/CC windows. The other four windows retain their own unchanged A/P/F results. Unless otherwise indicated the transform takes eight cycles, each translation takes three, and root service uses a quarter-weight running mean through the current completed producer. The joint study holds these B choices fixed across A variants.

## How much survives the shared issuer?

The first two columns below count **issued lines**, before cache and translation outcomes. Gained and lost compare paired whole demands with the same compact A/P/F replay. The latter reaches 37,581 gaps in these four windows.

| Additional path | Root lines | Child lines | Gained | Lost | Net |
|---|---:|---:|---:|---:|---:|
| Wait for the producer value | 0 | 765,949 | 107 | 283 | −176 |
| Early root only on original producer C admission | 2 | 2 | 0 | 0 | 0 |
| Separate trigger, no reuse | 1,333,087 | 741,105 | 41,794 | 2,678 | 39,116 |
| **Separate trigger, four entries** | **344,893** | **773,806** | **44,275** | **1,751** | **42,524** |
| Same plan, fixed 128-cycle root trip | 343,794 | 670,348 | 36,975 | 1,686 | 35,289 |

The four entries merge or reuse 1,227,286 plans. There are 1,748 plan capacity refusals, 55,761 root launch refusals and 157,530 child launch refusals. The four-line child filter removes 640,832 duplicates. Eleven out-of-image requests reach response handling and cannot produce a child. A and the prior P/F paths lose 119,204 and 18,592 issued lines respectively. Total handoffs rise by 980,903 after displacement.

B alone hits 55,321 distinct eligible demands in the combined run. Of these, 44,182 were missing in the A-only reference. Other changes in the schedule also affect coverage. Simultaneous coverage by A and B is counted once. [Full timing table](root_totals_later.csv)

| Later window | A/P/F only | With B | Increment | Increment if C stays off |
|---|---:|---:|---:|---:|
| BFS kron | 2,116 | 5,220 | +3,104 | +4,143 |
| BFS urand | 20,761 | 50,851 | +30,090 | +51,128 |
| CC kron | 7,735 | 16,395 | +8,660 | +11,440 |
| CC urand | 6,969 | 7,639 | +670 | +2,499 |

At transform delays 2, 8, 16 and 32, incremental net is +42,773, +42,524, +42,128 and +41,048. A 33-cycle translation on both legs leaves +39,034 at transform 8. Combining that translation with fixed 128-cycle root service leaves +32,415. The replay cannot infer actual TLB outcomes from these records.

## Does A still pay for itself?

Compare each configuration to the original preset across all eight later windows. The baseline is 749,118 reached gaps. The four BFS/CC windows are the only ones where B can issue.

| Commit policy | Without B | With B | Total handoffs with B in BFS/CC |
|---|---:|---:|---:|
| Disable C proposals | +7,428 | +76,638 | 3,723,579 |
| Compact count rule | +36,932 | **+79,456** | 4,380,287 |
| Tree, hold until resolution | +36,488 | +78,094 | 4,250,038 |
| MLP, immediate release | +35,478 | +78,394 ± 641 | 4,213,887 |
| MLP, hold until resolution | −22,138 | +20,610 ± 994 | 4,171,356 |

The gap between the two MLP timing models comes primarily from PageRank, where B never runs. Within BFS/CC the conservative MLP with B covers 81,713 loads, slightly more than the count rule's 80,105. Even within these four windows the incremental benefit of A is uneven. On BFS urand the count rule plus B reaches **279 fewer** loads than B with C disabled. On CC kron the rule adds 2,010.

Across all windows the compact rule adds only **2,818** loads once B runs. In the targeted four windows it adds 4,060 at the cost of 656,708 more handoffs. The remaining four lose 1,242 compared with releasing C. This makes a selective decision between A, B and no extra work worth testing. It would be premature to assign an independent MAC array to A.

![Marginal coverage when either path is removed](joint.png)

## Hardware assumptions and limits

The [scheduler](../../analysis/root_replay.cc) merges old C/P/F events, producer opportunities and root responses in time order. At ties the existing path goes first, followed by queued responses, then new roots. Each probe pays two lookup cycles and a six-cycle decision allowance. This is a separate producer check. It does not execute another copy of the neural indicator. The simple transform has a modeled latency and assumes sufficient pipelining. No second MAC array is modeled. Handoffs use the same queue, launch interval and residual Fast tokens as A. A root takes a stride cycle plus translation and handoff. A child can request an issue slot only after its root responds. The root line buffer retains completed lines and joins outstanding requests. New work cannot evict an in-flight root. At most eight waiting plans are live. A refused leg stops.

Four retained lines require at least **256 B of data**, plus four 41-bit line tags and status. A four-line child filter needs another 166 bits. Each of eight waiting plans needs at least a two-bit root index, three-bit word selection and a seven-bit signed displacement. That is a lower bound of 2,474 bits before validity, PC tags, relation and stride state, age, replacement, translation and response identifiers. The immutable graph serves as simulated memory and is excluded from hardware storage. Service time and deadlines come from the Fast trace. Loaded cache state, congestion, IPC and energy still require closed-loop simulation. No neural B selector or generalization to other programs is claimed.

## Reproduction

Use the [distance experiment](../feedback/methods.md) outputs. The C++ replay checks every no-B row against the original reference. The [joint sweep](../../analysis/root_joint.py) also checks five MLP seeds before adding B. In the CSVs, `s0_3` means historical root service and three translation cycles, while `s128_33` fixes root service at 128 cycles with 33 translation cycles per leg.

~~~sh
cd /home/qianruw/cache/gem5_neural_prefetch
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python analysis/root_probe.py --jobs 4
python analysis/root_edges.py --jobs 4
python analysis/root_replay.py
python analysis/root_joint.py
python -m unittest discover -s analysis -p 'test_root*.py'
~~~

Run `python analysis/root_charts.py` locally to redraw the checked-in tables.
