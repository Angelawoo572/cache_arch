# Prefetching dependent memory accesses in gem5

**[Selected Indicator, A and B](measurement/brain/admission/README.md)** · [Online datapath](measurement/brain/schedule/path.pdf) · [Graph measurements](measurement/brain/groups/fixed_system.csv)

On the eight later graph windows, the full system gained **44.75% IPC over Stride + SPP** and **7.47% over D32**. It used 22.63% more DRAM traffic per instruction than D32. Against rules using the same paths and modeled compute delays it gave up 0.32% IPC and reduced traffic by 3.54%. The transfer and delayed-load tests use this same neural policy.


**[Fixed neural design, conventional baselines and internal rule controls](measurement/brain/groups/neural_vs_rules.md)** · [IPC by workload](measurement/brain/groups/baselines.csv) · [Accuracy, coverage, timeliness and costs](measurement/brain/groups/fixed_system.csv)

**[B launch timing and the pressure Indicator](measurement/brain/schedule/README.md)** · [Whole-window tests and additional workloads](measurement/brain/transfer/README.md) · [One table across designs](measurement/brain/producer/comparison_dual.csv)

**[Fast, A and B in gem5](measurement/brain/groups/README.md)** · [Address replay and ROB figures](measurement/brain/groups/Fast-Slow-and-Retirement.pdf) · [Two-consumer forecasts](measurement/brain/dual/README.md) · [Neural architecture](measurement/brain/dual/architecture.png) · [Discussion](measurement/brain/dual/discussion.md)

[Which decisions require ML?](measurement/brain/producer/README.md) · [Load readiness and retirement](measurement/brain/critical/README.md)

## Earlier routing and timing study

**[Routing and timing results](measurement/brain/routing/README.md)** · [Figures](measurement/brain/routing/Routing-and-Wait.pdf) · [Methods](measurement/brain/routing/methods.md) · [Discussion](measurement/brain/routing/discussion.md)

The neural Indicator observes selected declines to keep the local predictor active. Its producer gate considers both consumers before granting a shared read. A predicts nearby lines and can also choose a future index position. B uses the returned value to generate consumer addresses. The early-selected wait MLP improved IPC by **39.78% over Stride plus SPP and 3.78% over conventional D32** across eight later windows and five seeds. It beat D32 in five windows and used 21.40% more DRAM traffic. Keeping the three neural components and using a fixed lead at producer completion gained 6.76% over D32 and won six windows. Matching D32's 32 output slots brought that gain to 6.89% with the same six wins. [Design](measurement/brain/routing/producer_path.png) · [Per-window results](measurement/brain/routing/scorecard.png)

[Online decisions](sim/np_ext/brain_path.hh) · [Indicator](analysis/route_fit.py) · [Local attention](analysis/route_attention.py) · [Index selection](analysis/route_position.hh) · [Wait training](analysis/route_block_fit.py) · [gem5 trials](sim/route_adaptive.py) · [Matched outcomes](analysis/route_coverage.py)

## Previous address-list and placement study

**[Address lists at L2 and LLC](measurement/brain/lists/README.md)** · [Figures](measurement/brain/lists/Address-Lists.pdf) · [Run the comparison](measurement/brain/lists/methods.md) · [Design questions](measurement/brain/lists/discussion.md)

Across eight later GAP windows and five seeds, the neural prefetcher at L2 improved IPC 34.27% over Stride plus SPP. It finished 0.31% behind conventional D32 on average, with a 2.47 percentage point spread across seeds. The new B can follow two consumers from one returned value. In BC, the first consumer often determines whether both get a chance. The study separates relation storage, list width, gate calibration, local prediction and L2 versus LLC placement.

## Original joint model

**[Full gem5 comparison](measurement/brain/README.md)** · [English briefing](measurement/brain/Neural-Prefetching.pdf) · [Reproduce on Sacramento](measurement/brain/methods.md)

Across eight later windows and five training seeds, the joint model raised IPC 23.43% over Stride plus SPP and increased DRAM bytes per thousand instructions by 14.32%. It beat D32 on BFS and connected components, but finished 8.36% behind D32 overall. In a follow-up, the neural Indicator with B alone gained 28.98% over Stride plus SPP, 4.24% behind D32.

**Neural prefetching** · [Design and dataflow](measurement/brain/design.md) · [One-page diagram](measurement/brain/architecture.pdf) · [Indicator](measurement/brain/c/README.md) · [A spatial CNN](measurement/brain/a/README.md) · [B relation attention](measurement/brain/b/README.md) · [Live path](sim/np_ext/brain_path.hh)

The joint implementation predicts whether local or linked addresses need help, generates a set of lines and reads future index or pointer values through the simulated cache. The analyses below document the earlier designs.

## Earlier experiments

Stride and SPP keep running. A supplemental engine can predict a nearby line at consumer commit, transform a value at producer return, or select fields from a conventional fill. The **indicator** decides when to spend a slot.

[Online IPC and traffic](measurement/online/README.md) · [Hardware estimates](measurement/online/storage.md) · [Shared indicator and new address heads](measurement/routing/README.md) · [Execution diagram](measurement/routing/flow.png) · [Joint prefetch study](measurement/plan/README.md) · [Architecture and results](measurement/plan/Joint-Prefetching.pdf) · [Distance feedback and issuer timing](measurement/feedback/README.md) · [Five new figures](measurement/feedback/Distance-Feedback.pdf) · [Commit address generation](measurement/address/README.md) · [Five address figures](measurement/address/Address-Generation.pdf) · [Frozen indicator](measurement/neural/frozen/README.md) · [Flat vs. scalar MLP](measurement/neural/flat/README.md) · [TCN and tree study](measurement/neural/README.md) · [Eight figures](measurement/neural/Neural-Indicator.pdf) · [Earlier tree baselines](measurement/indicator/README.md) · [Simulator results](measurement/traversal/results/README.md) · [Model comparison](measurement/traversal/architecture_review.md)

**Earlier pilot.** In the [short gem5 runs](measurement/online/README.md), IPC improved 7.09% with gated B alone, 2.40% with the selected A and B pair, and 39.07% with the table-based D32 control. All three run alongside Stride and SPP. [Measured IPC by workload](measurement/online/ipc.png) · [Compute pressure](measurement/online/pressure.png)

**Trace evidence.** The frozen MLP checks both A and B. The pair recovered 85,076 additional timely loads on the longer records. Cross-attention with a displacement vote beat Delta on five of five seeds. [Paired comparisons](measurement/routing/paired.png)

## Where to find the earlier implementations

| Question | Implementation | Evidence |
|---|---|---|
| What actually runs online? | [Live inference](sim/np_ext/online_path.hh), [cache feedback](sim/np_ext/online_feedback.hh), [model export](analysis/path_export.py), [run script](sim/run_online_study.sh) | [Measured IPC](measurement/online/README.md) · [Counter definitions](measurement/online/methods.md) |
| Does B have permission to read a pointer? | [Indicator](analysis/b_indicator.hh), [permit](analysis/path_admission.hh), [sweeps](analysis/path_eval.py) | [Producer gate](measurement/routing/c/README.md) · [B ablation](measurement/routing/b/README.md) |
| Can A recognize the first missed opportunity? | [Timely labels](analysis/lead_a_targets.cc), [TCN](analysis/lead_a_fit.py), [distance convolution](analysis/lead_a_conv.py) | [A timing and accuracy](measurement/routing/a/README.md) |
| Can a learned address plan complement the frozen indicator? | [A distance state](analysis/stream_a.hh), [B attention](analysis/discover_stream.hh), [root selection](analysis/advance_model.hh), [C gate](analysis/route_mlp.hh), [joint replay](analysis/plan_engine.hh) | [Findings](measurement/plan/README.md) · [Commands](measurement/plan/methods.md) |
| How does the engine issue prefetches? | [Relation detector](sim/np_ext/m9_detector.hh), [bounded traversal and issuer](sim/np_ext/m9_engine.hh), [gem5 integration](sim/np_ext/np_m9.cc) | [Closed-loop IPC and traffic](measurement/traversal/results/README.md) |
| When will Stride and SPP fall behind? | [Joint feedback](analysis/warning_fast.py), [early warning](analysis/warning_levels.py) | [Warning accuracy](measurement/warnings/README.md) |
| Which addresses can arrive in time? | [Candidate generation](analysis/trigger_events.cc), [deadline scoring](analysis/trigger_score.cc) | [Three trigger points](measurement/triggers/README.md) |
| Which launches are worth the slots? | [Online state](analysis/indicator_state.cc), [labels](analysis/indicator_labels.cc), [tree training](analysis/indicator_train.py), [integer inference](analysis/indicator_infer.cc), [replay](analysis/indicator_replay.cc) | [Matched gains and losses](measurement/indicator/same_paired.csv) |
| Does the indicator need ordered history? | [Network](analysis/neural_model.py), [training](analysis/neural_train.py), [incremental inference](analysis/neural_infer.cc), [issuer](analysis/neural_issuer.cc) | [Five-seed comparison](measurement/neural/README.md), [hardware](measurement/neural/stream_cost.md) |
| Which line should a commit predict? | [Causal inputs](analysis/address_history.cc), [labels](analysis/address_targets.cc), [training](analysis/address_model.py), [inference](analysis/address_infer.py) | [Address comparisons](measurement/address/README.md), [timing and costs](measurement/address/methods.md) |

The online pilot compares learned and table-based paths in closed-loop gem5. Fixed-trace work measures which demands were recovered or lost. These views have different warmups, region lengths and timing assumptions.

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

Will the extra timely loads outweigh root traffic, translation and cache pressure once the processor can change its schedule?

[Initial measurements](measurement/FINDINGS.md) · [Design memo](DESIGN.md) · [Trace schema](DATA_COLLECTION.md) · [Hardware accounting](measurement/indicator/hardware.csv)
