# Discussion for the architecture meeting

[Matched loads](../groups/README.md) · [Consumer forecasts](README.md) · [Decoder timing and labels](methods.md)

## What would be worth claiming?

In the [retirement study](../groups/README.md), adding the wait-trained system to Fast reduced pending cycles at the ROB head by 135.34M across eight windows. Recovered Fast gaps accounted for 136.39M fewer pending cycles. The remaining Fast gaps spent 4.49M more cycles pending. Other loads spent 3.44M fewer. Counting timely lines misses these changes in waiting time.

The evidence for a critical-path explanation is incomplete. The register links show which later loads may have depended on a stalled load. To test causality, we could delay a sample of results in gem5 and measure the change in retirement time while preserving the program and its resource limits. The sample should include requests that never produce timely hits.

## Questions for the professor

1. **How should we test attribution?** Would the disjoint ROB cycle budget and a small set of controlled request-delay interventions be sufficient, or would the claim require a full dynamic critical-path graph including memory dependencies?
2. **Which input should establish transfer?** Repeating a group defined by one seed under four other fits tests consistency on the same input. Would a new graph family, an excluded algorithm, or both be most convincing before treating those groups as predictable?
3. **How should the hardware comparison be matched?** The neural design adds shared compute and eight output slots to Fast. Should we compare model variants at equal storage and DRAM bandwidth, or report a performance versus bandwidth curve?
4. **What would justify a decoder?** In BC a real index often feeds two arrays, but very few triggers have two viable consumer targets. Should we test a cheap predictor of the conditional second access before spending more cycles on the position model?

## What would change the interpretation?

* Address-group retention supports repeatability across training seeds on the same trace. An early context predictor must also recognize those groups to support a claim about online routing.
* If a fixed distance with the same scheduling cost matches a learned decoder, the evidence favors the earlier source or trigger decision. A gain over an uncharged constant is the stronger deployment test.
* If the local gate learns to rank exposed loads but already covers almost all available exposure, the remaining limitation is the set of addresses available to A.
* An average IPC win can coexist with lower coverage, higher traffic and large losses on some windows. The report should show every window and the spread across fits. These eight windows are not an independent test suite.
