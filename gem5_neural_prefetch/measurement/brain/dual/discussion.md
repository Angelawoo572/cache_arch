# Discussion for the architecture meeting

[Matched loads](../groups/README.md) · [Consumer forecasts](README.md) · [Decoder timing and labels](methods.md)

## What would be worth claiming?

A fast conventional stream predictor and a slower value-dependent predictor can change retirement in different ways. Measuring how frequently a line arrives before demand misses part of the story. In the wait-trained system, the number of miss-to-late transitions was nearly equal to the number of late-to-miss transitions against D32. The former group shed 16.78M pending ROB cycles and the latter added 10.63M. The remaining comparisons and the elapsed-cycle ledger matter because a different instruction can become the next bottleneck.

The result that I would put first is the paired observation at the ROB head. The evidence for a longer downstream dependence chain is weak. The subset with an observed downstream load actually lost a little time. A useful next intervention would separately delay a sampled root or child in gem5 and measure the change in total retirement time with the same instructions and queues. The sample must include requests that never produce timely hits.

## Questions for the professor

1. **How should we test attribution?** Would the disjoint ROB cycle budget and a small set of controlled request-delay interventions be sufficient, or would the claim require a full dynamic critical-path graph including memory dependencies?
2. **Which input should establish transfer?** Repeating a group defined by one seed under four other fits tests consistency on the same input. Would a new graph family, an excluded algorithm, or both be most convincing before treating those groups as predictable?
3. **How should the hardware comparison be matched?** The primary system pays for shared compute and has eight output slots. Conventional D32 has 32. We have a separate matched queue experiment. Should the next comparison also equalize state bytes and DRAM bandwidth, or report a performance versus bandwidth curve?
4. **What would justify a decoder?** In BC a real index often feeds two arrays, but very few triggers have two viable consumer targets. Should we test a cheap predictor of the conditional second access before spending more cycles on the position model?

## What would change the interpretation?

* Address-group retention supports repeatability across training seeds on the same trace. An early context predictor must also recognize those groups to support a claim about online routing.
* If a fixed distance with the same scheduling cost matches a learned decoder, the evidence favors the earlier source or trigger decision. A gain over an uncharged constant is the stronger deployment test.
* If the local gate learns to rank exposed loads but already covers almost all available exposure, the remaining limitation is the set of addresses available to A.
* An average IPC win can coexist with lower coverage, higher traffic and large losses on some windows. The report should show every window and the spread across fits. These eight windows are not an independent test suite.
