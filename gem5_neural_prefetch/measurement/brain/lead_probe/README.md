# Why Gate A usually chooses 16

[Methods and commands](methods.md) · [Distance sweep](screen.csv) · [Eight-action models](wide_screen.csv) · [Paired executions](paired.csv) · [Results](effects.csv)

**Keep the revised six-distance gate for this comparison.** Its effective policy is to start 16 searches ahead when the detector has enough evidence. We found little evidence that it adjusts the distance for individual queries. Moving farther ahead makes some reads more timely, but a finite number of active walks can prevent other searches from starting.

Here **16** counts positions in a regular stream of search keys. Suppose the current load reads key *i* and prior loads advanced by eight bytes. A lead of 16 requests the key 128 bytes ahead, waits for the actual value and then uses that key to choose pointer fields. The number of links traversed, the number of active walks and the depth of an entry point are separate parameters. The [BST path](../compare/README.md) handles searches where this trigger is unavailable.

## What did the network learn?

The detector first requires a stable root, a key stream and evidence that key bits distinguish pointer fields. Only then does the MLP score six candidate distances. Across the four active test inputs and five fits it chose 16 on **339,220** occasions and skipped 14. Three observations explain the pattern.

1. **The replay label saturates.** An earlier launch gives the same target more time without charging for tying up a walker. Among the [5,187 validation targets reachable at every distance](labels.csv), leads 8 and 16 each earned all 20,293 available timely-hop credits for the same 65,477 modeled reads. At the original source positions the means mix different future queries. The apparent raw advantage for 16 there was just one credit.
2. **The integer scores strictly increased with distance.** The same MLP scores all candidates using a numerical distance input. In all [26,095 validation decisions](margins.csv), across 106 distinct input contexts and five fits, the largest candidate won outright. No tie-break was involved. The scoring function permits other rankings on other inputs.
3. **The cutoff rarely vetoes a launch.** Each fitted cutoff equaled the lowest winning score seen during calibration. Replacing every validation context by the most common one changed zero actions after eligibility. This test leaves the upstream detector intact.

![Matched labels and measured distance sweep](distance.png)

## What changes in live execution?

On two training prefixes, forcing 8 reduced geometric mean IPC by **19.76%** relative to the revised gate. The execution itself speeds up once searches overlap. On the four-way input the CPU spent 510 cycles per eligible key at distance zero, compared with 122 with the revised gate. An eight-key head start buys less time on the faster execution. This is one reason a recorded timeline can be optimistic.

The best fixed training distance was 32 at **+1.08%**. It gained 3.17% on the four-way input and lost 0.97% on the two-way input. At 64, late first uses fell almost to zero, while the mean number of starts blocked by full walk slots rose from 0.4 to 95.1 per run and IPC fell 7.12%. The [controls](screen_live.csv) override the output after inference, including skips. They preserve the network cost and apply during warm-up too. Identical decisions inside the measured window can therefore start with different cache and queue contents.

## Would a smaller gate work?

We [trained 330 integer models](fits.csv) with distances through 64. We varied the inputs, target, width and training settings. The new targets included a time-compression experiment and a throughput prior from the same two training prefixes. The best new variant kept the observed fanout at the first two levels, the number of distinguishing bits at the root and the proposed distance. It removed inter-key time and recent path statistics. All costs below include the full input projection even when weights are zero.

| Gate | MACs per decision | Cycles before contention | Image + scratch | Early IPC change | SD across fits |
|---|---:|---:|---:|---:|---:|
| Revised, 6 distances, 8 hidden units | 184 | 16 | 124 + 104 B | Reference | — |
| 8 distances, 2 hidden units | 54 | 8 | 34 + 54 B | −1.07% | 3.90 pp |
| 8 distances, 4 hidden units | 108 | 11 | 64 + 78 B | −43.80% | 29.85 pp |
| 8 distances, 8 hidden units | 216 | 18 | 124 + 126 B | −3.34% | 5.66 pp |

Even the smaller winner was sensitive to initialization. On the four-way prefix three fits chose 32 and two chose 64. The four-unit model skipped every decision in one fit and often changed distance midstream in others. A change from 32 to 16 at consecutive triggers can revisit targets. Switching back leaves holes. The [calibration results](chosen.csv) count those duplicates. All [737,880 integer logits](parity.csv) in the parity check matched the simulator implementation.

## What transferred?

![Effects on the four active inputs](branch.png)

The four test inputs were excluded from this training and selection. Earlier work had already examined them. Each cell combines five matched fits of the full prefetcher on each of those four inputs. Rates pool counts. Gains and losses count loads that changed timely status among original NoPF misses. DRAM compares bytes per instruction. All changes use the revised gate as reference.

| Gate | IPC change | Accuracy | Timeliness | Coverage | Timely gains / losses | DRAM change |
|---|---:|---:|---:|---:|---:|---:|
| Revised | — | 93.59% | 96.75% | 81.90% | — | — |
| Forced 16 | +0.17% | 93.58% | 96.75% | 81.94% | 21,228 / 21,142 | +0.012% |
| Forced 32 | −6.87% | 96.26% | 99.74% | 80.24% | 30,578 / 34,660 | −0.009% |
| Eight distances, 2 units | −5.14% | 96.25% | 99.85% | 81.13% | 31,495 / 33,400 | +0.001% |

**Forced 16 nearly tied the trained gate.** Its advantage of 0.17 percentage points was smaller than the across-fit SD of 0.29 points. It won ten pairs, tied three and lost seven. The experiment leaves open whether the neural distance scorer is necessary. Removing the network entirely would change contention and needs a separate timing test.

**Forced 32 made the requests that went out look better, but fewer searches could start.** Across the four windows, full walk slots blocked an average of 5,058 launches per fit, up from 731. Accepted key reads fell from 67,113 to 62,608. The shared issuer and job queue recorded zero full events, and MSHRs recorded zero blocked cycles. The scarce resource here was the set of 16 active walks. Total pending time at the ROB head increased by 769,092 cycles. The CPU ran for 825,921 more cycles per fit.

**The smaller gate helped one layout.** On the [radix input](../../../workloads/micro/trie.c) with the route field at byte offset zero, it won all five pairs and improved IPC by 9.75%. Time queued for MACs fell from 3.88 million to 3.16 million cycles per fit. On the layout with the route field at byte offset 32, it lost all five and reduced IPC by 14.15%. Full walk slots blocked 4,624 launches per fit there. Both layouts had similar mixtures of leads 32 and 64. The smaller model changed the computation time and the distance together, so this contrast cannot isolate their individual effects.

A useful next input would be the number of free walk slots alongside a recent count of blocked launches. A useful target would charge for displaced searches as well as missed deadlines. The current data motivate this test. They do not establish that a pressure-aware policy would win.
