# What an indicator can recover under a shared issue cap

[Replay code](../../analysis/indicator_replay.cc) · [Boundary tests](../../analysis/test_indicator_replay.cc) · [M11 address rules](../triggers/methods.md)

## What the gate sees

Every committed consumer load, linked producer return and conventional L2 fill has a position in the dense event stream. The indicator produces one byte of score per position. It selects scores at or above the configured cutoff. A cutoff of zero admits even zero scores to the selection set. A cutoff of 256 disables selection. Unsupported fills remain in the event count. Use an eligibility mask and a positive cutoff to exclude them. There is no fixed activation fraction or token bucket.

The [M11 event graph](../../analysis/trigger_events.cc) contains candidate matches on future demand lines. The replay joins by trigger time, tap and ordinal within that tap. It uses only three compact routes.

| Trigger | Allowed output | Earliest handoff after the trigger |
|---|---|---:|
| Consumer commit | Signed direct offset of 1–64 lines at the same PC | Decision latency + 7 cycles |
| Linked producer return | Scalar transformed through a published relation | Decision latency + 8 cycles |
| Conventional L2 fill | Aligned field matching a published relation and observed producer page | Decision latency + 18 cycles |

Round the trigger up to a core cycle. All routes pay two cycles for lookup, three for translation and one for handoff. Address work adds one, two or twelve cycles. The decision latency is a separate sweep parameter. The service screen uses a fixed number of cycles or the observed service of the corresponding demand. The latter is a retrospective sensitivity check. Neither service label nor any match enters admission.

## Three measurements on the same demands

**Free reach** credits every timely, expressible fragment at a selected event, with unlimited output width and no queue. It measures what survives selection alone.

**Packed reach** first reserves the launch and output times. For K outputs, a launch needs K pending entries and at least the larger of K and the initiation interval since the preceding accepted launch. Pending entries are held from the aligned trigger cycle through their respective handoffs and can be reused on that handoff cycle. A width file may request a different K at each event, clipped to one through the configured maximum. The clipping counter counts selected events only. Each accepted event consumes all its reserved entries, including events with no matching future gap.

The FIFO can deliver at most one supplemental line per cycle. An aligned 16-cycle epoch supplies two total handoffs minus the [original Fast credits](../triggers/issuer.csv). The first partial epoch stays closed. The trace fixes the residual supply exogenously, including later Fast handoffs in the same epoch. This is not a live arbitration model. Slots after the final commit are recorded separately and cannot rescue an earlier demand.

Only after reservation does the evaluator assign eligible fragments by earliest deadline, skipping previously covered fragments. Decisions never receive a refund for an empty or late output. This charges false launches conservatively while granting perfect line choice inside each accepted launch. The two effects point in opposite directions. The packed estimate uses future information for line selection. A real address generator could abstain or send wrong lines. The replay does not measure end-to-end IPC, traffic or contention after injection.

**Fixed-rule reach** uses exactly the same admissions and slot times as packed reach. At C, M11's step rule can use the first slot only if its predicted next distinct line lies within the signed 64-line vocabulary. At P and F, the detector enumerates distinct legal projections in slot and field order. A match in position j must use reservation j, even if an earlier reservation was empty. No future issue time affects that choice. Only the evaluator checks its deadline. Every reservation still incurs the full capacity charge.

All three measurements credit each demand once and require every missing fragment. A split load can draw fragments from different taps. The denominator includes every Fast gap. The D32 flag identifies same-ordinal residuals in the M9 cohort. Onset requires a preceding healthy committed load at the same PC. The first observed load at a PC cannot qualify as an onset.

## Reading the counters

- `selected` counts events passing the cutoff. `accepted` counts actual launches after interval and queue limits. The interval check runs first, so the rejection counters are disjoint. Per-tap suffixes are C, P and F.
- `selected_positive` and `accepted_positive` require at least one timely matching fragment before queuing, even when another event already covers it. `useful_launches` requires a newly assigned fragment after scheduling.
- `reserved` is the sum of accepted output widths. `useful` counts distinct successful fragments. Neither counter is a whole-demand count. `free` and `packed` count completed demands. Suffix `_ticks` sums their Fast ROB-head delay in simulator ticks.
- The queue and initiation checks apply to the heavy path. All input scores are assumed available after their configured delay, without extra front-end stalls.

The [paired driver](../../analysis/indicator_compare.py) keeps one query per cycle and compares identical dynamic demands. In paired.csv the reference is the first eligible event each cycle with one output. Each C, P or F prefix widens only that tap. In same_paired.csv the reference has the same widths as the learned gate. The driver chooses the width pattern with highest mean early stall-weighted packed share across the two service screens, considering the best gate for each pattern that all controls tested. This follow-up explores a hypothesis raised by the later phase. It is not an independent confirmation.

## Reproduction

Run from the study directory on Sacramento. Each whitespace-delimited profile has a unique name, score file, cutoff, decision cycles, service cycles, maximum output count, initiation interval and pending capacity. An optional ninth field names a width file. Files are unsigned bytes in dense event order, relative to the window directory. Use service −1 for observed demand time.

```sh
source sim/env.sh
c++ -std=c++17 -O3 -Wall -Wextra -Werror analysis/indicator_replay.cc -o raw/m12/replay
c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=undefined -fsanitize-undefined-trap-on-error -D_GLIBCXX_ASSERTIONS analysis/test_indicator_replay.cc -o raw/m12/test_replay
raw/m12/test_replay
raw/m12/replay "raw/m11/$window" "raw/m12/$window" "$period" "$enable_tick" "$profiles" "$output"
```

For the all-eligible audit, set the score to one for a nonzero stream tag and zero otherwise. With cutoff one, 16 decision cycles and 128 service cycles, free reach reproduces M11’s 5,960,163 compact demands and 84,325,479,112 stall ticks across 16 windows. Changing only the service assumption leaves every admission unchanged. Directed tests cover false launches, disabled scores, changing width, split demands, duplicate fragments, FIFO backpressure and simultaneous trigger ordering.
