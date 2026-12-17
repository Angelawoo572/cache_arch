# Reproduce the original scalar Indicator

The original address experiments used this [weight image](weights.txt). The current gem5 system uses separate local and producer permissions. The scalar MLP has 21 inputs, four hidden units and two output scores. The integer gate admits a queried event to the issuer when utility ≥ 1 and future gap risk ≥ 32 on the 0–255 scale. Admission still depends on available capacity. The fixed seed of 811 identifies the fit. No random generator or training step runs at inference time.

[How we selected it](../flat/README.md) · [Runner](../../../analysis/frozen_indicator.py) · [Online state](../../../analysis/indicator_state.cc) · [Integer model](../../../analysis/neural_infer.cc) · [Reservations](../../../analysis/frozen_schedule.cc)

## Inspect on either machine

From `cache/gem5_neural_prefetch`, these commands verify the bundle and read the published later counts for that one fit. Use Python 3.11 with NumPy.

~~~sh
python3 analysis/frozen_indicator.py
python3 analysis/flat_report.py --frozen
python3 analysis/flat_report.py --frozen --no-pr
~~~

The manifest digest begins with `3370bf15ea41`. It pins the weight image, feature order, input files, seven C++ sources, state configuration, timing, thresholds and output fingerprints. The runner rebuilds the settings in memory from [selection](../flat/selection.csv), [thresholds](../flat/thresholds.csv) and the [measured stream audit](../flat/stream_audit.csv). It checks the result against the [address experiment](../../address/predictor.json).

## Reuse existing schedules on Sacramento

~~~sh
cd /home/qianruw/cache/gem5_neural_prefetch
source sim/env.sh
python analysis/frozen_indicator.py --check-streams
~~~

This checks the event anchors and all three cached outputs per window, then prints the cache directory. Compare address predictors using the same accepted event IDs, widths and handoff cycles. Keep a missed or unused opportunity charged to its original event. A predictor that misses its deadline loses that opportunity. A later timing study can vary the latency explicitly.

To independently reproduce every byte from the recorded inputs, run the following command in that same environment.

~~~sh
python analysis/frozen_indicator.py --replay --jobs 6
~~~

The runner verifies all four inputs per window, recompiles the two integer programs, starts each trace with empty state and compares the fresh scores, gate marks and handoffs against the saved hashes and counts. It needs no labels. It never replaces an existing schedule. A missing cache is populated only after all windows pass. The large traces and schedules stay on Sacramento. Two independent replays matched across 124,550,810 events, 19,367,373 admitted triggers and 22,150,404 slots in 16 windows.

## How to read the replay

The directory is `raw/neural/frozen/<manifest SHA-256>/<window>/`. Event index is the zero-based row in that window's `anchors.bin`. The anchor contains tick, ordinal, commits, size and tap as defined in [trigger_common.hh](../../../analysis/trigger_common.hh).

| File | Format | Meaning |
|---|---|---|
| `scores.u8` | Two bytes per event, utility then risk | Dense diagnostics. Only a queried event can use its scores. |
| `gate.u8` | One byte per event | Bit 0 queried, bit 1 passed both thresholds, bit 2 admitted. A value of 7 owns slots. |
| `slots.bin` | Little-endian unsigned 32-bit words | Each admitted event ID followed by one handoff cycle at commit or producer return, four at fill. Add `16 * floor(enable_tick / (16 * period))` to each stored cycle for the trace cycle. |

Each window uses a cold 32-entry table indexed by consumer PC. Commits update the table via an eight-entry FIFO. The smoothing shift is two and the publication delay is three cycles. A query reads only earlier publications and the current event. The six-cycle neural decision can start every four cycles. Lookup, address choice and handoff add further delay. The issuer has eight queue entries and a four-cycle launch interval. Stride and SPP keep their recorded priority.

**The state still evolves.** A new workload or a closed-loop gem5 run can change the order and timing of commits, fills and feedback. In that setting the same weights and rules compute fresh decisions. Only identical recorded inputs should reproduce this exact schedule.
