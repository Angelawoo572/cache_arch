# Which events give the compact design time to help?

[Label census by window and tap](labels.csv) · [M11 action definitions](../triggers/methods.md) · [Label construction](../../analysis/indicator_labels.cc) · [Boundary tests](../../analysis/test_indicator_labels.cc)

Consider a returning index that names a consumer line precisely. If the consumer issues six cycles later, the transform works but a memory request started here cannot help it. A useful indicator must distinguish **having an address** from **having time to act**.

## How often do we have a timely address?

We paired 124,550,810 events with the M11 action graph, including all events with no matching address. A conventional fill without a published producer on its physical page cannot use compact B. Those 3,979,955 untyped fills stay in the dense records with zero action labels. The table uses the remaining 120,570,855 eligible events.

| Tap | Eligible events | Can name a gap | Timely at 128 cycles | Timely at observed service | Multiple targets among fixed-service positives |
|---|---:|---:|---:|---:|---:|
| Consumer commit · A | 92,796,399 | 7,322,311 | 7.03% | 6.63% | 68.55% |
| Producer return · B | 26,230,223 | 10,510,368 | 9.73% | 5.89% | 0.03% |
| Typed conventional fill · B | 1,544,233 | 273,297 | 17.44% | 17.43% | 92.04% |
| Pooled | 120,570,855 | 18,105,976 | 7.75% | 6.61% | 50.52% |

At producer return the two service assumptions disagree on 1,454,923 events. At typed fills they disagree on 2,848. Of 269,356 positive fills at fixed service, 247,906 can contribute to multiple demands. A single yes/no score at a fill loses information about potential output width. At a return, just 735 of 2,551,740 positives have multiple targets. These rates describe observed opportunities. They set no activation target.

## How the labels work

The compact routes inherit [M11 settings](../triggers/options.csv) from `compact_unlimited`. A can name nonzero signed offsets of up to 64 lines at commit. B can apply an active scalar relation at return or a page-typed field relation at fill. A trigger earns a contribution only for a matching demand issued strictly later, within 1,024 cycles, without an intervening committed demand to that virtual line. The first eligible dynamic load owns a tie. A relation is eligible only when already published. The action labels examine every eligible relation. The separate stream-risk label follows the selected consumer and can flag an access outside the action vocabulary.

Round the decision start up to the next cycle boundary, retaining already aligned starts. Add two lookup cycles, 16 decision cycles, one, two or twelve cycles of address work for C, P or F, three translation cycles and one handoff cycle. The fixed-service screen then adds 128 cycles for total costs of 151, 152 and 162 cycles. The second screen substitutes the Fast demand's measured service in ticks. A hypothetical prefetch may experience a different latency. Both tests accept equality at the deadline. Future issue and service times belong only to supervision.

Each `labels.bin` row aligns with the corresponding `anchors.bin` row and contains eight little-endian unsigned 32-bit integers. The fields in order are

| Fields | Meaning |
|---|---|
| `can_name` | Distinct future gap loads that the event can name before issue |
| `timely128`, `timelyObs` | Distinct gap loads with sufficient time under each service assumption |
| `stall128`, `stallObs` | Corresponding total Fast head-of-ROB waiting time, converted to cycles and rounded once per event |
| `lead`, `service` | For the first nameable gap in issue order, lead rounded down and observed service rounded up, in cycles |
| `leadObs` | Lead to the first nameable gap that also passes the observed-service deadline, rounded down |

Use the counts to mask missing timing targets. A subcycle lead can round down to zero. A single missing fragment is enough to label an event as contributing to a split load. Multiple matching fragments of the same load count only once at that event. A future load can appear at several events, so summing contribution counts or stall labels across anchors would overstate the opportunity. The full census includes 3,142 end-of-window observations with fewer than 1,024 remaining cycles. Their missing future time is censored.

For whole-demand evaluation we require every missing fragment and count each load once across all taps. With ideal selections and no issue limits, the fixed-service union reproduces the M11 compact result of 5,960,163 complete demands and 59.57% of Fast stall weight. Counts and stall ticks match in every window and in each tap's pooled total. With observed service, the union falls to 4,952,248 complete demands and 38.70% of stall weight. These are opportunities before indicator errors, traffic and queueing.

## Discounting repeated opportunities

[Credit by window](credit.csv) · [Assignment code](../../analysis/indicator_credit.cc) · [Validation](../../analysis/indicator_credit.py)

A future gap can be reachable from many commits and only one producer return. Counting every positive pair gives that gap more influence than another gap with a single opportunity. The additional label divides one unit of credit for each dynamic load equally among **all events in its window that can contribute in time**. Sum those fractions at the event. Count a load at most once per event, including when both lines of a split load qualify. A timely fragment can earn credit even when its other fragment is out of reach. Only the whole-demand evaluation above requires both.

For each window, compute the labels over all events and save only the rows selected by `sample.bin`, in that order. The two columns in `sample_credit.bin` are little-endian float32 values. Column 0 uses 128 service cycles. Column 1 uses the observed service for each target. Each column uses its own set of eligible pairs. Several different targets may contribute to one event, so values can exceed one. The sum across a complete window equals its distinct contributing demand count to floating-point precision. This identity does not apply to a sampled subset. The count of opportunities uses future observations and remains strictly on the offline label side.

| Service model | Timely event–demand pairs | Distinct demands with a timely fragment | Reachable from multiple events | Only partially reachable |
|---|---:|---:|---:|---:|
| 128 cycles | 48,713,961 | 6,170,613 | 1,550,929 | 210,450 |
| Observed | 49,566,262 | 5,089,347 | 1,447,988 | 137,099 |

Observed service admits more pairs while reaching fewer distinct demands. Each reachable demand has 9.74 chances on average, up from 7.89. All partially reachable demands come from the four PageRank windows. The discounted label measures contribution potential. It cannot tell us how often the deployed policy will recover the other line of a split demand.
