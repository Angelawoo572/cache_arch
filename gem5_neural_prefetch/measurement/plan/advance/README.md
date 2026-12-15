# How far ahead should B read the pointer array?

**The learned head often knows which root to read, but its no-send threshold fails in the later windows.** The threshold fires 73,541 times on 1,944,673 offers and reaches 1,881 distinct timely fragments. Allowing the same model to choose a distance on every offer reaches 50,660. A constant eight strides on those offers reaches 59,638. This test holds the relation stream and logging timing fixed. The joint replay charges the actual work and memory traffic.

[Training and evaluation sizes](data.csv) · [Early search](summary.csv) · [Individual fits](dev.csv) · [Later by window](later.csv) · [Later totals](aggregate.csv) · [Selected models](selected.csv) · [Program exclusions](omit.csv)

## The task

At a producer commit, a mature [discovered relation](../b/README.md) supplies a consumer tag, an integer displacement and the producer address stride in bytes. The network chooses among the current operand and a root at **1, 2, 4, 8, 16, 32, 64 or 128 strides**. A tenth logit represents no send. On a positive distance, the request address is the current producer VA plus distance times observed stride. When the word returns, its integer value plus the displacement yields a candidate address. A zero distance uses the current operand.

The head gets 18 signed bytes from the producer offer. Each group is removed and retrained in the input experiment.

| Group | Information visible at the trigger | Best early score with the group removed |
|---|---|---:|
| Relation | Confidence, support, age and alternatives | 0.37076 |
| Movement | Producer byte stride, latest byte change and line offset | 0.39386 |
| Feedback | Two gap counts, late and conventional coverage counts, history occupancy | 0.39437 |
| Timing | Consumer interval, service, time since access and gap, producer service | 0.39475 |
| All inputs retained | | **0.39559** |

Only link quality has a large effect here. The reserved queue delay byte is zeroed and left out of the projection. PC and absolute address bits, payloads from speculative requests and future service times do not enter the network. Online histories use the bounded tables in [the trace builder](../../../analysis/plan_trace.cc). The network weights stay fixed.

## How we chose the model

We logged root alternatives with the exact 16-slot counter on every program. The fixed label rule uses the logging delay plus 25 cycles, then an estimated root service for nonzero distances. The eventual candidate must match an eligible gap fragment at the predicted consumer within 1,024 cycles, with no intervening line use. It must arrive by the service-adjusted deadline. The offline memory image reconstructs immutable graph pointer arrays. Unavailable words receive no positive credit.

Each timely (trigger, distance) pair gets one divided by the number of timely pairs for that same future fragment. Sharing is local to each window and split. A trigger with no positive gets unit mass on no-send. We train with weighted softmax cross-entropy. Positive rows retain their total shared mass. At inference, the best distance must beat the no-send logit by the learned integer margin. The margin maximizes twice the selected credit divided by total available credit plus launches, with ties kept together. This is a weighted F1 proxy. Duplicate selections can divide credit among many candidates.

Training used 1,211,335 prefix offers. We withheld any prefix label horizon reaching the split. The early suffix supplied 554,952 offers for parameter and threshold selection. We swept three widths, learning rates 0.002, 0.006 and 0.015, and epochs 2, 5 and 10 over five seeds. The four group exclusions reuse the winning width and rate and rescan epochs. Each reported score uses the quantized integer path. Model selection maximizes the mean early score with smaller storage breaking ties. Program exclusions refit weights and thresholds without that program while retaining the pooled architecture.

| Width | Best rate | Epoch | Mean early score ± SD | MACs | Cycles / initiation interval | Stored bits |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.006 | 10 | 0.39032 ± 0.00194 | 112 | 7 / 5 | 1,242 |
| 8 | 0.002 | 10 | 0.39482 ± 0.00058 | 224 | 10 / 8 | 2,202 |
| 16 | 0.015 | 10 | 0.39559 ± 0.00036 | 448 | 16 / 14 | 4,122 |

The selected 18 → 16 → 10 network buys just 0.00077 over eight hidden units at twice the MACs. The hardware estimate uses 32 lanes, separate layer issue rounds, two cycles for ReLU and final selection, byte weights and activations, signed 16-bit biases, a 32-bit cutoff and five bits per input index. Intermediate sums use 32 bits. State, queueing, discovery and returned words have separate costs.

## Why the gate fails to transfer

All five selected fits launch **only distance eight** on the early suffix. Of its 107,051 reachable fragments, CC on the uniform random graph alone supplies 68,155. In the later windows, that workload supplies 15,154 of 148,046. BFS on the uniform random graph moves from zero reachable fragments in both early splits to 76,595 later. The learned gate spends 64,832 of its 73,541 later launches on CC uniform random and just 17 on BFS uniform random. Distance eight alone could reach 24,699 BFS uniform random fragments. The gated head reaches three.

| Frozen policy | Mean launches | Distinct timely fragments ± SD |
|---|---:|---:|
| Current operand only | 1,944,673 | 97 |
| Eight strides | 1,944,673 | 59,638 |
| Sixteen strides | 1,944,673 | 41,880 |
| Learned distance, forced to choose | 1,944,673 | 50,660 ± 3,532 |
| Learned distance and no-send | 73,541 | 1,881 ± 748 |
| Leave program out, forced | 1,944,673 | 40,292 ± 8,803 |
| Leave program out, gated | 62,957 | 1,426 ± 1,404 |

The forced choice helps BFS on Kronecker, reaching 16,693 vs 8,639 for eight strides. It loses on BFS uniform random and CC Kronecker. The gated comparison has a very different launch count. It diagnoses the cost of rejection and does not establish an equal-bandwidth ranking. These figures count unique gap **fragments** on a common logging stream. They exclude contention, wrong-path effects and changes in cache occupancy. They cannot establish IPC.

## Reproduction

From the study root on Sacramento after preparing the counter trace and [training the discovery model](../b/README.md), run the following with CPU-only NumPy. The verification step compares all ten C++ logits with integer NumPy on every 64th later offer, including a nonzero delay stress test.

~~~sh
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 15 python analysis/advance_train.py
nice -n 15 python analysis/advance_verify.py
~~~
