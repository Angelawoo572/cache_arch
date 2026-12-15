# Where should learning help a prefetcher?

## The question for our meeting

I’m trying to figure out which part of dependent prefetching is worth learning. Stride and SPP stay on. Our small network can either predict nearby lines or follow a producer that supplies the index for later loads.

The L2 configuration improves IPC 34.27% over Stride plus SPP. It trails D32 by 0.31% on average with a 2.47 percentage point spread across seeds. On the same set of Fast gaps it covers 31.20% in private caches, compared with D32’s 60.36%. I want to understand why those differences in coverage and IPC are so different in size.

In betweenness centrality, one index feeds two arrays. We can read that index early once and compute both addresses. The current Indicator uses the leading consumer to make one decision for the entire list. Across training seeds, we see similar numbers of eligible lists but very different admission rates. In BFS, two predicted addresses often share a cache line, so paying for another prediction may add little.

I’d like to separate two questions. Is it worth fetching the producer early? Once its value arrives, which additional lines are worth issuing? My first experiment would hold the detector fixed and estimate how much timely coverage a better decision could recover under the same timing and issue limits.

Would you start there, or first compare learned discovery with a simple matcher using the same multi-consumer table and issuer? What result would convince you that learning earned its hardware cost?

## How we could tell

* **Separate discovery from admission.** Give attention and a simple matcher the same input history, legal transforms, table capacity and issuer. Compare both at their actual latency, then charge the same compute delay to isolate selection quality.
* **Separate a shared read from a second request.** Hold the discovered relations fixed. Count how often the second line differs from the first, arrives on time and covers a load that Fast or the first line would miss. Include requests that would have to give up their slots.
* **Test the value of A.** Repeat the L2 comparison with the same gate queries and compute schedule but suppress A’s packets. This helps separate direct local predictions from schedule effects. Record the changes to B as the memory stream evolves.
* **Check the whole system.** Use replay to estimate opportunity on a fixed trace. Confirm any selected causal policy in gem5 against both Stride plus SPP and D32. Report IPC, DRAM traffic, latency, storage and variability across seeds.

These are proposed experiments. The [current study](README.md) compares one versus two outputs, A on versus off, routing thresholds and cache destinations.

## What I would change first

![Proposed routing and feedback](proposal.png)

### Give A its own feedback

There is a mismatch between what we want A to learn and what the live hardware currently teaches it. The [load-use callback](../../../sim/np_ext/brain_path.hh) counts the sources separately, then collapses them into a rescue bit and timestamp. The [distance history](../../../analysis/distance_core.hh) can then give a positive count to a line that B already supplied. This can happen even if A never launched that line. Changing only the offline label leaves this update in place.

I would keep the spatial filter for the first test. A line near a previous prediction can still be a useful target. At the next commit, publish miss and late feedback once the access has completed. Preserve the source of each tagged fragment. A timely use of A’s own line should reinforce it. Keep a separate observation of B’s success for the gate. Compare that against the current common rescue signal. A late B request must leave the door open for an earlier A. We can never observe the exact execution without A during an ordinary run.

An initial storage estimate for distinguishing local and linked rescues is one extra bit per fragment for two fragments in 256 in-flight records, or 64 bytes. Both fragments currently share a timestamp. If each needs its own 32-bit timestamp, add another 1,024 bytes. A second eight-bit history for each of 32 PC entries would add 32 bytes. These are design alternatives, outside the published totals. Measure how often two timestamps are needed before committing the storage.

### Ask the MLP when inference pays off

For a local decision, start with the current need, recent gaps, late uses, service and spacing. Test whether a summary of recent successful local predictions, the leading distance count and separate B-use history improves the decision enough to justify reading those fields. The target should be an accessible, distinct line the frozen A could actually return in time on a Fast plus B gap. Use predictions made on data excluded from that A fit to construct the gate targets. Otherwise an overfitted address head can teach the gate to open too often.

For a producer, keep B’s relation discovery and ask whether at least one confirmed consumer can justify reading the next root. Compare the current lead-consumer input to an order-independent maximum over evidence from the confirmed consumers. A useful root gets credit once. A child gets credit for each distinct remaining demand it could supply in time. Same-line children share one request and retain both continuations.

Start with one small MLP for the commit decision. Compare issuing all distinct children after that decision against a shared per-child score. If learned scoring helps, try computing the score from individual consumer histories while the root is outstanding. This keeps the dependency on the real field value in the address calculation. Any score that needs the returned address must pay the extra delay. Charge every lookup, arithmetic slot and wait in both cases. No policy needs a target A/B ratio.

### Keep the first useful request

Let A go as soon as it has an address. An unresolved index in B cannot reserve a line whose address is unknown. Once both addresses are concrete, compare pending lines at the appropriate translation stage and combine duplicates. Preserve the earliest ready request and the downstream reads that depend on it. Log same-line proposals before merging, queue or MSHR matches, already resident lines and late merges separately. A benefit from waiting less can show up even when a request arrives too late to count as a timely hit.

### Before another full run

1. Measure the current duplicate and source breakdown. Run the same A computations while suppressing only their packets as a scheduling control. Compare that with bypassing A completely.
2. Compare the original A, the same A retrained on the paired target and the candidate readout at equal opportunities. Cross the label change with source-specific feedback. Keep B and the existing Indicator fixed in this step.
3. With A fixed, compare the current Indicator against the revised root decision. Then add the child decision alone. Include a simple history rule at the same list width, and a timing-matched control for any extra neural pass.
4. Select thresholds and widths in early windows, freeze them and rerun the later workloads at L2 with the same seeds. Compare to Fast, D32, B alone and the previous full model. Report IPC, useful accuracy, gained and lost timely loads, timeliness, bandwidth, pressure and hardware cost together. Show BC and BFS Urand separately and test transfer with complete algorithms excluded.
