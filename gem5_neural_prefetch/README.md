# Prefetching dependent memory accesses in gem5

Stride and SPP keep running. A supplemental engine can predict a nearby line at consumer commit, transform a value at producer return, or select fields from a conventional fill. The **indicator** decides when to spend a slot.

[Early pointer reads](measurement/relation/README.md) · [Pointer path figures](measurement/relation/Pointer-Paths.pdf) · [Distance feedback and issuer timing](measurement/feedback/README.md) · [Five new figures](measurement/feedback/Distance-Feedback.pdf) · [Commit address generation](measurement/address/README.md) · [Five address figures](measurement/address/Address-Generation.pdf) · [Frozen indicator](measurement/neural/frozen/README.md) · [Flat vs. scalar MLP](measurement/neural/flat/README.md) · [TCN and tree study](measurement/neural/README.md) · [Eight figures](measurement/neural/Neural-Indicator.pdf) · [Earlier tree baselines](measurement/indicator/README.md) · [Simulator results](measurement/traversal/results/README.md) · [Model comparison](measurement/traversal/architecture_review.md)

**Current choice.** The indicator is a frozen 21 → 4 → 2 scalar MLP. The early-selected distance MLP improved total reach but missed the six-window test. A per-load count rule passed. With that rule, early pointer reads add 42,524 more timely loads in replay. They require a separate trigger for the producer.

## What runs today?

| Question | Implementation | Evidence |
|---|---|---|
| How does the engine issue prefetches? | [Relation detector](sim/np_ext/m9_detector.hh), [bounded traversal and issuer](sim/np_ext/m9_engine.hh), [gem5 integration](sim/np_ext/np_m9.cc) | [Closed-loop IPC and traffic](measurement/traversal/results/README.md) |
| When will Stride and SPP fall behind? | [Joint feedback](analysis/warning_fast.py), [early warning](analysis/warning_levels.py) | [Warning accuracy](measurement/warnings/README.md) |
| Which addresses can arrive in time? | [Candidate generation](analysis/trigger_events.cc), [deadline scoring](analysis/trigger_score.cc) | [Three trigger points](measurement/triggers/README.md) |
| Which launches are worth the slots? | [Online state](analysis/indicator_state.cc), [labels](analysis/indicator_labels.cc), [tree training](analysis/indicator_train.py), [integer inference](analysis/indicator_infer.cc), [replay](analysis/indicator_replay.cc) | [Matched gains and losses](measurement/indicator/same_paired.csv) |
| Does the indicator need ordered history? | [Network](analysis/neural_model.py), [training](analysis/neural_train.py), [incremental inference](analysis/neural_infer.cc), [issuer](analysis/neural_issuer.cc) | [Five-seed comparison](measurement/neural/README.md), [hardware](measurement/neural/stream_cost.md) |
| Which line should a commit predict? | [Causal inputs](analysis/address_history.cc), [labels](analysis/address_targets.cc), [training](analysis/address_model.py), [inference](analysis/address_infer.py) | [Address comparisons](measurement/address/README.md), [timing and costs](measurement/address/methods.md) |
| Can each load learn a distance? | [Online counters](analysis/distance_state.hh), [neural and rule decisions](analysis/distance_policy.hh), [calendar](analysis/rebook.hh) | [Rebooking and input tests](measurement/feedback/README.md), [CNN, TCN and residual models](measurement/feedback/matched.md) |
| Can an earlier pointer fetch help? | [Learned links](analysis/root_probe.py), [shared issuer](analysis/root_replay.cc), [joint ablation](analysis/root_joint.py) | [Paired outcomes](measurement/relation/README.md) |

Only the table-based engine has run in closed-loop gem5. The tree, MLP and causal TCN run on recorded events with frozen integer weights and bounded online state. Learned commit addresses have been tested on the same traces. Two early-learned pointer relations now run through the same replay issuer. A general neural relation selector and end-to-end IPC evaluation remain open.

## See the results on either machine

From `cache/gem5_neural_prefetch`, use Python 3 with the checked-in tables. These commands read existing measurements.

```sh
python3 analysis/frozen_indicator.py
python3 analysis/address_report.py
python3 analysis/address_report.py --no-pr
python3 analysis/flat_report.py --frozen
python3 analysis/flat_report.py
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

Once the pointer path is active, compact A contributes 2,818 more timely loads across eight windows. Can a low-cost selector suppress redundant C requests and reserve the issuer for the more useful path?

[Initial measurements](measurement/FINDINGS.md) · [Design memo](DESIGN.md) · [Trace schema](DATA_COLLECTION.md) · [Hardware accounting](measurement/indicator/hardware.csv)
