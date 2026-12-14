# Prefetching dependent memory accesses in gem5

Stride and SPP keep running. A supplemental engine can predict a nearby line at consumer commit, transform a value at producer return, or select fields from a conventional fill. The **indicator** decides when to spend a slot.

[Neural indicator](measurement/neural/README.md) · [Eight figures](measurement/neural/Neural-Indicator.pdf) · [Earlier tree baselines](measurement/indicator/README.md) · [Simulator results](measurement/traversal/results/README.md) · [Model comparison](measurement/traversal/architecture_review.md)

## What runs today?

| Question | Implementation | Evidence |
|---|---|---|
| How does the engine issue prefetches? | [Relation detector](sim/np_ext/m9_detector.hh), [bounded traversal and issuer](sim/np_ext/m9_engine.hh), [gem5 integration](sim/np_ext/np_m9.cc) | [Closed-loop IPC and traffic](measurement/traversal/results/README.md) |
| When will Stride and SPP fall behind? | [Joint feedback](analysis/warning_fast.py), [early warning](analysis/warning_levels.py) | [Warning accuracy](measurement/warnings/README.md) |
| Which addresses can arrive in time? | [Candidate generation](analysis/trigger_events.cc), [deadline scoring](analysis/trigger_score.cc) | [Three trigger points](measurement/triggers/README.md) |
| Which launches are worth the slots? | [Online state](analysis/indicator_state.cc), [labels](analysis/indicator_labels.cc), [tree training](analysis/indicator_train.py), [integer inference](analysis/indicator_infer.cc), [replay](analysis/indicator_replay.cc) | [Matched gains and losses](measurement/indicator/same_paired.csv) |
| Does the indicator need ordered history? | [Network](analysis/neural_model.py), [training](analysis/neural_train.py), [incremental inference](analysis/neural_infer.cc), [issuer](analysis/neural_issuer.cc) | [Five-seed comparison](measurement/neural/README.md), [hardware](measurement/neural/stream_cost.md) |

Only the table-based engine has run in closed-loop gem5. The tree, MLP and causal TCN run on recorded events with frozen integer weights and bounded online state. Learned address generation and end-to-end IPC evaluation remain open.

## See the results on either machine

From `cache/gem5_neural_prefetch`, use Python 3 with the checked-in tables. These commands read existing measurements.

```sh
python3 analysis/neural_report.py
python3 analysis/neural_report.py --no-pr
python3 analysis/neural_report.py --timing split
python3 analysis/indicator_report.py --by-window
python3 analysis/indicator_report.py --cycles 8 --service 128
```

On Sacramento, refit the two main tree baselines from saved samples and compare every split, leaf and per-window score with the published results. This leaves the existing runs intact.

~~~sh
cd /home/qianruw/cache/gem5_neural_prefetch
source sim/env.sh
PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps" OPENBLAS_NUM_THREADS=1 python analysis/indicator_train.py --verify
~~~

For the simulator and training runs on Sacramento, see [build and capture](sim/README.md), [neural experiments](measurement/neural/methods.md), [tree reproduction](measurement/indicator/methods.md) and [paired replay](analysis/indicator_compare.py). Original capture IDs, raw data paths and gem5 object names retain their historical identifiers so the saved runs stay readable.

## Next question

The MLP transfers best in the omitted-algorithm test, but a shared 32-lane array misses many triggers. Can a small front end identify which events deserve a neural query? At commit, can a learned address choice recover more of the opportunities that the fixed rule misses?

[Initial measurements](measurement/FINDINGS.md) · [Design memo](DESIGN.md) · [Trace schema](DATA_COLLECTION.md) · [Hardware accounting](measurement/indicator/hardware.csv)
