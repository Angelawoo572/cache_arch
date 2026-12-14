# What changes when the gate has to spend real slots?

[Calibration curves](issuer_calibration.csv) · [Frozen cutoffs](issuer_cutoffs.csv) · [Later results](issuer_summary.csv) · [Individual windows](issuer_windows.csv) · [Replay driver](../../analysis/neural_issuer.py) · [C++ evaluator](../../analysis/neural_issuer.cc)

## Keep the conventional path moving

Each model writes two interleaved bytes per trigger, utility first and gap risk second. This includes triggers with no matching future line. The [existing replay](../indicator/replay.md) supplies the demand graph, Fast handoffs, deadlines and split-load accounting. This comparison reuses the earlier [width study](../indicator/paired.csv). Hold one output at commit and producer return, four at a typed conventional fill, a minimum launch interval of four cycles and a queue of eight pending outputs. Every admitted launch pays for its full width. The first aligned epoch remains closed. Later epochs provide two shared handoffs per 16 cycles after accounting for recorded Fast traffic.

The frontend accepts the first eligible trigger on or after the next available query cycle. Untyped fills use no port. At a tie, the original order is fill, producer return, then commit. The frontend advances its next query time **before reading the score**. A negative prediction consumes the query opportunity. A positive prediction requests an issuer reservation. A shortage of queue space or a recent launch can still prevent acceptance. The state update path continues through all recorded commits independently.

The no-filter control requests a launch at every query. The reactive control tests a Fast gap at the current commit or the latest published gap bit at the linked consumer for a return or fill. Both controls use the same frontend and issuer constraints as the learned scores. At sixteen decision cycles we check every applicable counter against the earlier [matched control results](../indicator/same_paired_windows.csv) in every later window.

## Freeze the operating points before evaluating later windows

Fit and calibrate each model separately for each of five initializations. Freeze these weights before the calibration suffix. During calibration, include all anchors at or after the tick of the first validation sample in each early window. This is the tick of `sample.bin[floor(train_fraction × sample_count)]` in the chronological split. Input history is already warm. Start with an empty query port and issuer queue at this boundary, preserve the recorded Fast supply, and count only Fast gaps issued from that tick onward. The replay uses every eligible event in this interval, including those omitted by training subsampling.

For each model, pool scores from its validation queries at the matched one-cycle query interval. Build a grid from the 10th, 25th, 50th, 70th, 85th, 93rd, 97th and 99th percentiles of each head, plus 0 and 1. Coalesce duplicate byte values. A query passes if **utility ≥ utility cutoff AND gap risk ≥ risk cutoff**. Zero disables the corresponding test.

- `utility` searches positive utility cutoffs with risk disabled.
- `risk` searches positive risk cutoffs with utility disabled.
- `and` requires strictly positive cutoffs for both heads and searches their Cartesian product.
- `best` records the unrestricted calibration optimum, including the axes. This row identifies the winning rule among those above and the no-filter control. It is omitted from the later replay to avoid duplicating an existing policy.

For each candidate, sum the ROB-head stall ticks of complete Fast gaps reached by ideal choices after scheduling. Divide by the total Fast gap stall ticks across validation windows. Maximize the mean of this share under the 128-cycle and recorded-demand screens. Ties favor fewer reservations, then higher utility and risk thresholds in that order. The search sets no target launch fraction.

Each [seed](design.json) retains its own pair of thresholds across all later windows and both service screens. In the matched run every model and both controls use 16 decision cycles and a one-cycle query interval. The hardware run applies the same AND thresholds with model-specific decision latency and query interval. No-filter and reactive controls repeat at each hardware setting. The tree reference always runs at its own hardware cost. Slots have identical supply and cost across gates. Actual spending can differ, so compare `reserved` alongside reach.

## Read the counters

Each row counts complete dynamic demands. Both missing parts of a split load must arrive by issue. A line with multiple opportunities earns credit once. Service 128 adds a fixed number of cycles. Service −1 uses the recorded demand's elapsed time as a retrospective proxy for the hypothetical request. Neither future addresses nor service labels affect admission.

| Column | Meaning |
|---|---|
| `subset`, `seed` | Pooled over all later windows or excluding PageRank (`nonPR`), with a row per initialization. Deterministic controls use seed 0 |
| `gate`, `policy`, `timing` | Score source, threshold search and matched or hardware timing |
| `decision`, `query_ii` | Decision latency and frontend spacing in cycles |
| `utility_cutoff`, `risk_cutoff` | Frozen or swept inclusive byte thresholds |
| `events`, `eligible`, `queries` | Full trigger population, supported triggers, port admissions |
| `selected`, `accepted`, `reserved` | Scores passing the cutoff, actual launches and their total output slots |
| `accepted_positive` | Launches with at least one possible timely contribution before queue delay |
| `choice=preset` | Fixed direct step or distinct projections in detector order, each in its own reserved slot |
| `choice=packed` | Ideal line assignment after reservations, ordered by deadline |
| `free`, `hit`, `gaps` | Reach before capacity limits, reach after scheduling, all Fast gaps |
| `gained`, `lost`, `common` | Dynamic loads reached only with the gate, only without filtering, or with both |
| `vs_tree_*` | Same paired accounting against the learned tree under the corresponding policy. Blank where unavailable |
| `hit_onset`, `hit_d32` | Reached first gaps after healthy loads, reached members of the earlier D32 intersection |
| `fragments_C`, `fragments_P`, `fragments_F` | Newly assigned fragments by trigger. These can differ from whole loads |

Use accepted divided by eligible for launch rate, hit divided by gaps for coverage and hit ticks divided by stall ticks for stall share. Compare the two choices on the same admissions. The trace fixes the future Fast schedule and demand stream. It cannot establish IPC, actual memory traffic or displaced conventional hits.

## Reproduction

From the study directory on Sacramento, start after score export. Under `raw/neural/<window>/`, both phases use `<model>_<seed>.u8`. The default models are `tree`, `mlp`, `tcn` and `shuffled`. Compile and test with

```sh
source sim/env.sh
mkdir -p raw/neural
c++ -std=c++17 -O3 -Wall -Wextra -Werror analysis/neural_issuer.cc -o raw/neural/issuer
c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=undefined -fsanitize-undefined-trap-on-error -D_GLIBCXX_ASSERTIONS analysis/test_neural_issuer.cc -o raw/neural/test_issuer
raw/neural/test_issuer
python analysis/neural_issuer.py --phase smoke
python analysis/neural_issuer.py --phase calibrate --jobs 8
python analysis/neural_issuer.py --phase test --jobs 8
```

The test reads [model-specific schedules](stream_cost.csv) automatically. `hardware` gives queries 32 MAC lanes, with a separate update engine. `split` caps the combined allocation at 32 lanes. `pipe` fully unrolls the query path. See [storage and timing](stream_cost.md). The shuffled control always receives the ordered TCN's schedule so it isolates the information in order. Its real recomputation cost is higher. The historical reactive comparator reads the original one-cycle state. All four fitted models use the same three-cycle publication delay.
