# Why B loses the hottest BC relation

**Attention found the relation 182,882 times. The table never stored it.** On the later betweenness centrality trace, producer `0x4043e1` returns a value used by two loads. The first relation accounts for 86.26% of Fast's residual stall cycles. The second appears much more often.

| Consumer | Address from returned value `v` | Fast residual loads | Eligible roots with one record | With two records |
| --- | --- | ---: | ---: | ---: |
| `0x4043ca` | `0x82ac70 + 8 × v` | 248,170 | 0 | 1,525,504 |
| `0x4043e9` | `0x17e9050 + 4 × v` | 204,837 | 1,525,782 | 1,525,781 |

The deployed B table holds one relation per producer. Evidence for a different relation first reduces the current entry's support. When that entry is already weak, the new relation can replace it. Here the frequent four-byte scale kept replenishing the counter. Every one of the 182,881 completed updates for the eight-byte scale merely decremented that counter. One additional update was still queued at the end. That leaves no published link for the Indicator to authorize, even with a perfect decision.

![Competing BC consumers and sensitivity of projected timely matches to the replay horizon](competition.png)

## A second entry fixes retention. Lead still matters.

We replayed the same admitted updates into a shadow table with room for two relations per producer. It preserves the original producer replacements and publication times. Each relation builds support independently from distinct observations. A third relation evicts the older one. Both BC relations become eligible together at 1,525,503 producer commits. This measures what the table could expose before Indicator gating. The experiment holds the neural workload fixed, so it omits any changes to refresh bypasses, scheduling and traffic that an actual second record might cause.

The [lead sweep](lead.csv) shows why eligibility alone is insufficient. These are possible timely matches to Fast gaps for the blocked consumer in the two-record shadow.

| Producer lead | Future address matches | Matches within the 1,024-cycle screen and timely | Timely with no commit cutoff |
| ---: | ---: | ---: | ---: |
| 8 | 1,464,311 | 109,536 | 144,872 |
| 16 | 1,408,405 | 78,870 | 230,253 |
| 32, frozen | 1,309,086 | 2,460 | 231,429 |

At lead 32, just 76,585 of the 1,525,504 predicted roots have their corresponding future producer commit within 1,024 cycles. The original offline screen also requires the consumer to commit within that horizon. In [gem5](../../../sim/np_ext/m9_engine.hh), the lifetime limits pending work and issue. A line already issued can remain cached longer. Removing the commit cutoff shows the effect of this assumption, while granting optimistic retention. **The trace establishes the table conflict. It leaves the live lead choice open.** These later-window diagnostics never change the frozen settings.

Across 85 ranked relations in eight later windows, only four show a higher bounded match count with two records at the frozen leads. BC gains 2,460 at the top site. Three BFS sites gain 31, 1 and 1. CC has a different limitation. Its leading `0x4047cb → 0x40415d` relation was selected 198,356 times on Kronecker and 76,608 on uniform random. Even with no cutoff, stepping to the 32nd future occurrence reproduces the producer address in only 12 of 150,518 and 176 of 81,988 cases. The preceding `0x4047ac → 0x4047cb` root address matches 592,247 of 592,255 and 155,573 of 155,581 times. This suggests testing two-hop traversal from the earlier stream.

## Measurement details

- [Sites](site.csv) come from every later Fast row with a known producer in the [M9 stall ranking](../../traversal/results/sites.csv). PCs, base and transform identify a monitored relation. They enter the observer only. `recent` checks algebraic matches among the past 32 loads, `in_history` restricts that check to the selected eight, and `offered` requires the actual generator's validation. `selected` includes unambiguous cached refreshes, 1,521,769 of them for the frequent BC consumer and zero for the blocked one. These counts are per consumer occurrence. Eligibility counts producer commits with a supported edge, matching width and usable step.
- [Conflicts](rival.csv) identify the resident and incoming rank at publication. Rank zero groups unlisted relations. The separate `eligible_instead` column counts producer reads exposing one relation in place of another.
- [Timing](lead.csv) follows the [one-hop reference](../b/README.md) on a stream. At the requested future producer occurrence, the projected address and width must match. The logged word supplies an offline label for the following 16 loads. Both timing columns require time for 27 handoff cycles and both observed services before the target issues. `original` and `d32` count bounded matches inside the original miss cohort and its D32 residual subset. The `prescribed` diagnostic grants a known relation on any valid producer step. Counts deduplicate a target per relation and lead. They can overlap across relations. They do not measure live requests, coverage gains or IPC.
- [Replay checks](audit.csv) match the frozen seed-811 [integer replay](../b/later.csv) on all 49,991,121 loads, including MACs, discovery queries, drops, full queues, rejections, cached matches and root counts by form. The observer runs the unchanged [learner](../../../analysis/typed_b.hh). Synthetic tests cover conflicting updates, the second record, exact deadlines and duplicate targets.

From the study root on Sacramento with the project environment active, run the following commands. The first includes the tests and streams one window at a time.

```sh
nice -n 19 python3 -B analysis/brain_fanout.py
nice -n 19 python3 -B analysis/brain_fanout_plot.py
```
