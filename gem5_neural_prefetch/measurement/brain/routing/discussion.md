# When should we read an index to help a later load?

[Measurements](README.md) · [Earlier controls](evidence.md) · [Position networks](positions.md) · [Figures](Routing-and-Wait.pdf)

**The strongest result comes from moving a decision earlier.** With the same neural permissions and 32-step lead, acting at load completion when a decision was already available gained 3.54% over waiting until commit. PageRank improved by more than 14% on both graphs. The fixed completion system gained 6.76% over D32, with six wins in eight windows. The early-selected wait model gained 3.78% with five wins. The remaining losses and extra traffic rule out a broad superiority claim.

![Data flow from a load to its dependent addresses](producer_path.png)

## Two instructions, one timing problem

Consider a loop that reads `v = index[i]` and then `weight[v]`. The processor may know where the next index sits long before it knows which weight it will need. Reading the correct cache line for the index still leaves a choice of which **element** to follow. Two four-byte indices in one line can name weights thousands of lines apart.

Our local predictor A can use history to predict nearby lines. Even if it could rank the next 32 lines perfectly at any recent commit, only 1.36% of the valid demands that D32 alone reached in time were in range on the Fast timeline. PageRank has an even smaller fraction on Kron. Its neural root gate already approves over 99% of completed queries. Opening the gate further or adding more heads to the same local search leaves little room to reach those demands.

We gave A a second task. It can choose which future index B should read. B learns a relation between instructions, waits for the actual index value and uses the learned address transform. A producer can supply two consumers. The two MLP gates independently grant the local and producer paths. A position decision only runs after a grant on the producer path, so the four choices at the gates describe **permissions**. The actual work and packet counts also depend on reuse and available resources.

## What the CPU tells us

In BC, two consumers use the index from `0x4043e1`. Originally, the first consumer could cause the Indicator to reject the shared read even if the second was repeatedly stalling. Supplying the larger recent need to the same root network increased BC child packets from 0.69M to 2.14M. The BC IPC deficit to D32 narrowed from 43.91% to 15.78%. Masking children individually saved fewer packets than the number of denied edges would suggest. Two siblings can share a cache line. Some potential requests are already present or in flight.

The rejection policy also changes what the predictor can learn online. The local MLP looked useful on logged data but initially approved zero queries in eight early live windows. It needed evidence that a future gap was within range. Only approved queries were leaving the anchors used to collect that evidence. Recording an anchor on a decline when the histogram is empty broke this loop. We left the weights fixed. A later real demand supplies the evidence. The measured IPC effect of restoring observations was modest at +0.40% in the paired separate-gate test.

## How should we train the predictor?

A timely use is a clear target. It loses information when the prefetch arrives late. Suppose two equally useful lines take 150 cycles to fetch. One demand finds the request 140 cycles into service and waits ten. The other waits almost the full 150 cycles. Both are late. The ten-cycle wait may still block retirement while the long wait might overlap useful work. We need to examine what was happening at the head of the reorder buffer.

With the original pooled policy, 340,756 Fast gaps went from a miss with D32 to a late merge with ML. Together they accumulated 20.13M fewer cycles in the retirement-wait proxy. Other loads moved in the opposite direction. The program-level difference was 5.55M fewer elapsed CPU cycles per 160M retired instructions. We cannot assign that difference to the late merges. In particular, a load may wait for its operands or for an earlier instruction to retire. PageRank Urand averaged 10.15 outstanding retiring-load L2 misses when busy under Fast. BFS and CC averaged about 1.1.

We tried two targets for choosing a position. The first splits timely credit across predicted indices that could reach the same residual gap. The second compares the summed wait of the same following loads across six executions with different producer leads. The second target includes other changes in execution and contention. Its early score describes how well it can pick intervals from six different runs. A live predictor must switch leads, compute the answer and compete with other requests in one run.

The deployed wait model reached 929,734 Fast gaps that D32 did not reach in time. The mean original wait on those loads was 58.68 cycles. The 1,371,575 gaps only D32 reached averaged 39.08. ML gained 11.05M elapsed cycles over D32 in the matched runs, including an 11.46M cycle loss in BC alone. An eight-window average hides the scale of that regression.

## What a paper can claim so far

* The unit of a producer decision matters. A single neural permission can affect two future loads. Including both consumers' needs improved the current policy in a paired experiment. A cheap maximum supplied the extra information. We still need evidence to separate its value from the need for neural scoring.
* The input distribution changes after deployment. A decision can prevent observation of its own future training signal. The empty-histogram experiment shows a concrete way to keep collecting useful evidence with frozen weights.
* Higher packet quality alone can select a slower design. Changing from 48 to 64 steps improved accuracy, timeliness and recovery of Fast gaps, but reduced the average IPC advantage over D32 from 4.52% to 0.77%. The speed and bandwidth tradeoff needs a per-workload explanation.
* The five training seeds capture initialization variability. These eight later windows reuse known algorithms, and we have seen earlier experiments on them. Omitting an algorithm during a single refit tests that head under fixed upstream choices. Whole-system transfer remains open.

Matching D32's 32 output slots barely changed the ranking. The fixed completion policy improved 0.12% relative to its eight-slot version. BC still trailed D32 by 13.36% and PageRank Kron by 1.24%. I would next measure when the two BC consumers first become predictable, how often the chosen element supplies each one, and how much time each has left when the field returns. Another broad ranking model would have little leverage if the relevant field is already too late.

## Questions for a faculty discussion

1. Would recording the oldest unresolved load, its dependency chain and overlapping misses be the most useful next check on exposed latency? Which observations could we afford online?
2. For the grouped Fast and Slow replay, should we preserve the original inter-arrival times and show a second, compacted replay? Removing intervening loads changes the available memory parallelism and contention. The intact execution should remain the IPC reference.
3. Which independent workload family would best test a shared producer with multiple consumers? A suite with similar index streams but different reuse distances would help separate address learning from timing calibration.
