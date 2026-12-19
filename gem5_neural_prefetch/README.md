# Prefetching dependent memory accesses in gem5

**[Walking a remembered list in parallel](measurement/brain/far/README.md)** · [By path](measurement/brain/far/paths.csv) · [By input](measurement/brain/far/inputs.csv) · [By group](measurement/brain/far/groups.csv) · [Byte ledger](measurement/brain/far/hardware.csv) · [Commands](measurement/brain/far/methods.md)

Path C now starts eight pointer walks from a checkpoint row that remembers eight lines far ahead. Five repeated lists ran 1.95 to 12.90 times faster, and geometric mean IPC on 35 inputs rose from 29.19% to 75.09% over Fast. The other 30 inputs never hit a checkpoint and all 150 of their runs repeat the committed cycles. **The selected plan** adds the checkpoints and leaves out the timeline: **75.12% over Fast** with 93,231 bytes above Fast. B adds 12.62% to Fast, A adds 15.19% to that and C adds 34.99% to both. The five lists are one program at five sizes and no network was added.

**[Which path does which job?](measurement/brain/split/README.md)** · [Architecture](measurement/brain/split/architecture.png) · [Four arms on 35 inputs](measurement/brain/split/paths.png) · [Effects by input](measurement/brain/split/window_effects.csv) · [Byte ledger](measurement/brain/split/hardware.csv) · [Commands](measurement/brain/split/methods.md)

The earlier path A is now two paths with one job each. A follows a key down a trie or tree and C replays a traversal it has seen. No weight changed and all 175 complete-system runs repeat the committed ones. Added to Fast, the Indicator and B, A alone raised geometric mean IPC by **15.19%** and C alone by **0.65%**. A without C reaches **29.73% over Fast** against 29.19% for both, because C takes a third of A's speed on one radix layout. C holds 36.7% of the storage above Fast.

**[What A learns from a timeline](measurement/brain/timeline/README.md)** · [Architecture](measurement/brain/timeline/architecture.png) · [Repeated walks and scheduling](measurement/brain/timeline/paired.png) · [All 35 inputs](measurement/brain/timeline/priority_ipc.png) · [Eight encoders](measurement/brain/timeline/focus_ipc.png) · [Commands](measurement/brain/timeline/methods.md)

A TCN over historical matches with priority for active key walks raised geometric mean IPC by **0.327% over the prior system**, **29.19% over Fast** and **57.28% over NoPF**. Repeated lists gained 2.24% over the prior system. They accounted for 97.4% of the additional cycles saved. The original pass without priority lost 0.213% overall. The scheduling follow-up revisits the same inputs after diagnosing contention on the branching workloads.

**[Full-system IPC on 35 inputs](measurement/brain/compact/README.md)** · [Every input and fit](measurement/brain/compact/ipc.csv) · [IPC chart](measurement/brain/compact/ipc.png) · [How A finds a subtree](measurement/brain/compact/design.png) · [MLP and attention](measurement/brain/compact/trees.md) · [Gate A](measurement/brain/lead_probe/README.md) · [Commands](measurement/brain/compact/methods.md)

Fast plus the learned paths improved geometric mean IPC by **28.77% over Fast** and **56.76% over NoPF** across 35 evaluation inputs. The eight graph windows gained 44.62% over Fast. Five training-only inputs are reported separately. A follow-up on three tree sizes found that a 24 KiB prefix directory with a small MLP could reach deeper nodes and increase hit rate compared with the earlier 32 KiB directory. That variant gained 1.19% over the earlier system on those trees. The 35-input result keeps the choice from the initial sweep.

**[How A chooses a pointer and finds a subtree from a register key](measurement/brain/compare/README.md)** · [21 inputs](measurement/brain/compare/families.png) · [Gate and field effects](measurement/brain/query/joint_factorial.png) · [Tree design](measurement/brain/compare/design.png) · [Results](measurement/brain/compare/live.png) · [Retirement](measurement/brain/compare/retirement.png) · [Commands](measurement/brain/compare/methods.md)

The revised Gate A paired with a two-hidden-unit field MLP raised geometric mean IPC by **30.56% over Fast** on 21 inputs. It beat the original gate and cross-attention pair by 10.62%, with all the difference concentrated in four branching layouts. Gate B and B stayed fixed. A separate comparison detector learned which register held a persistent key and which node field each comparison selected. Remembering a subtree entry and continuing the walk gained another **0.94% IPC** on three tree inputs excluded from model selection at an additional cost of about 34.2 KiB. With the extension enabled on all 21 inputs, IPC rose 30.80% over Fast. The 85 non-tree comparisons had identical cycles with and without it.

**[Reading future keys to start pointer walks](measurement/brain/query/README.md)** · [Architecture](measurement/brain/query/architecture.png) · [Six networks](measurement/brain/query/runtime.png) · [Gate A](measurement/brain/query/gate.png) · [21 inputs](measurement/brain/query/scope.png) · [Commands](measurement/brain/query/methods.md)

The earlier query experiment learned which bits of a possible search key distinguish observed pointer fields. It reads a future key and starts following real pointers while the CPU finishes earlier queries. Gate B and B stay unchanged. With single-head cross-attention, geometric mean IPC rose 18.03% over Fast and 12.00% over the previous temporal A on 21 microbenchmark inputs. Four radix-style inputs accounted for nearly all the additional speedup. No new walk launched on the other seventeen. On the four branching inputs the same evidence gave 1.81× the previous IPC with cross-attention and 2.33× with a smaller per-field MLP. Those two comparisons use the original lead gate.

**[Learning which pointer paths to retain](measurement/brain/retain/README.md)** · [Design](measurement/brain/retain/architecture.png) · [15 inputs and five fits](measurement/brain/retain/runtime.png) · [Old-path intervention](measurement/brain/retain/age_effects.csv) · [Tries and double indexing](measurement/brain/retain/transfer.md)

On a new shuffled list, allowing GRU to read paths older than 65,536 loads saved 1.48 million CPU cycles per run. Across all 15 inputs, adding temporal A to Fast+B raised geometric mean IPC by 0.766% with a CNN over hops and by 0.759% with an independent MLP. The tree and trie tests separate the ability to recover an old address from the ability to choose a branch for a new key. The graph results farther down this page used an earlier A.

**[Following pointers from returning lines](measurement/brain/relay/README.md)** · [Architecture](measurement/brain/relay/architecture.png) · [Twelve windows](measurement/brain/relay/admission.png) · [Separate tree](measurement/brain/relay/confirm_effects.csv)

A combines temporal jumps with a learned pointer field. It raised IPC by 1.01% to 2.02% over Fast+B on three large repeated lists and 0.49% on a separate search tree. First walks gained no timely loads. The 98,304-node list needed 9.92 MACs per load versus 0.92 with the previous A.

**[Temporal memory for pointer chasing](measurement/brain/paths/README.md)** · [Design](measurement/brain/paths/architecture.png) · [Ten gem5 windows](measurement/brain/paths/live.png) · [Paired key and pointer delays](measurement/brain/paths/delay.png)

The previous A recovered paths across 196,608 load positions on a 98,304-node shuffled list. Adding it to Fast+B improved IPC by 0.932% on this input. The graph and IMP comparisons below use the earlier spatial A.

[Earlier temporal A for lists and hash chains](measurement/brain/temporal/README.md) · [MLP, CNN and attention](measurement/brain/temporal/rank.png) · [Effect of removing spatial A](measurement/brain/temporal/removing_spatial.csv)

**[Selected Indicator, A and B](measurement/brain/admission/README.md)** · [Online datapath](measurement/brain/schedule/path.pdf) · [Graph measurements](measurement/brain/producer/comparison_dual.csv)

On the eight later graph windows, the full system gained **44.75% IPC over Stride + SPP**. DRAM bytes per instruction rose by **27.07%**. The transfer and delayed-load tests use this same neural policy.

**[IPC by workload and Fast baseline](measurement/brain/groups/baselines.csv)** · [Accuracy, coverage, timeliness and costs](measurement/brain/producer/comparison_dual.csv)

**[Fast + IMP comparison](measurement/brain/imp/README.md)** · [Figures](measurement/brain/imp/IMP.pdf) · [Methods](measurement/brain/imp/methods.md) · [Detector](sim/np_ext/imp_detector.hh) · [Shared issuer](sim/np_ext/imp_path.hh)

Against our full-line Fast + IMP implementation with 96 training slots, full ML raised graph IPC by **23.04%** and DRAM bytes per instruction by **18.81%**. On seven other kernels the IPC gain was **1.94%**. With eight training slots the corresponding IPC gains were 30.23% and 3.51%. Both configurations have eight output slots.

**[B launch timing and the pressure Indicator](measurement/brain/schedule/README.md)** · [Whole-window tests and additional workloads](measurement/brain/transfer/README.md) · [Figures](measurement/brain/transfer/Whole-Windows.pdf)

**[Fast, A and B in gem5](measurement/brain/groups/README.md)** · [Address replay and ROB figures](measurement/brain/groups/Fast-Slow-and-Retirement.pdf) · [Two-consumer forecasts](measurement/brain/dual/README.md) · [Neural architecture](measurement/brain/dual/architecture.png) · [Discussion](measurement/brain/dual/discussion.md)

[Which decisions require ML?](measurement/brain/producer/README.md) · [Load readiness and retirement](measurement/brain/critical/README.md) · [Tacoma replication](measurement/brain/critical/replica/README.md) · [Delay and dependency figures](measurement/brain/critical/replica/Load-Readiness.pdf)

A second gem5 build reproduced the gain over Stride + SPP at **44.70%**. For loads without timely coverage, delaying results that arrived sooner under ML slowed all 40 window and fit pairs. In the [matched test](measurement/brain/critical/replica/README.md#does-a-previous-stall-help-identify-a-critical-load), delays on loads that had blocked retirement under Fast cost more CPU cycles in seven of eight windows.

## Which experiments shaped the current design?

[Prefetch timing and misses](measurement/traversal/README.md) · [Neural model review](measurement/traversal/models.md) · [Prediction opportunities](measurement/warnings/level3.md) · [Trigger study](measurement/triggers/README.md)

| Question | Evidence and design decision |
|---|---|
| What should the Indicator learn? | [Input and label tests](measurement/indicator/README.md), [tree and causal TCN](measurement/neural/README.md) and [flat versus scalar MLP](measurement/neural/flat/README.md) evaluated earlier gates. The [current Indicator](measurement/brain/admission/README.md) has separate local and producer MLPs. Both may pass on one trigger. We train offline and update history online. |
| Should B admit fewer requests under pressure? | [108 offline settings and 16 live tests](measurement/brain/schedule/README.md) found less than 0.001% aggregate IPC difference between using and masking the pressure inputs on the early windows. We kept the two existing gates. The B gate admits 99.76% of eligible decisions. Its independent value remains open. |
| Which requests should A add? | [Offset and timing tests](measurement/address/README.md) and [distance feedback](measurement/feedback/README.md) led to a [local gate targeting gaps left by Fast and B](measurement/brain/routing/methods.md). A spatial CNN ranks nearby lines. Adding A to B helped in [16 of 40 graph pairs](measurement/brain/transfer/README.md), including all five BFS Urand fits. |
| Does attention improve address prediction? | We tested [one and two heads on A and one, two or four on B](measurement/brain/producer/README.md). Running two heads on each with separate weights and shared compute reduced early IPC by [3.29%](measurement/brain/producer/early_rank.csv). The earlier [delta memory experiment](measurement/plan/b/README.md) measured reach in replay. The installed B uses single-head cross-attention and validates candidate relations against subsequent accesses. |
| Can one returned index serve several loads? | [Address lists](measurement/brain/lists/README.md) and [fanout tests](measurement/brain/producer/README.md) support two consumers. The [position decoder](measurement/brain/dual/README.md) and [launch timing experiments](measurement/brain/schedule/README.md) led us to retain a lead of 32 producer strides for scaled relations. The output queue has eight slots. |
| Where should packets go? | The [L2, LLC and mixed-placement comparison](measurement/brain/lists/README.md#where-should-ml-prefetch) selected L2 on early windows. In that design, sending all supplemental lines to LLC reduced later IPC by 2.50% relative to L2. |
| Can Fast handle a regular stream? | [Varying work between accesses](measurement/brain/transfer/README.md#a-regular-stream-with-a-measurable-fast-benefit) found two rates at which Fast accelerated execution and full ML tied it. At four rounds per load, ML raised coverage and lost 1.04% IPC. |
| Which loads affect retirement? | [Comparisons with IMP](measurement/brain/imp/README.md#where-do-the-cycles-change) locate changes in stall cycles by load PC. [Delaying selected results in gem5](measurement/brain/critical/README.md) tests how sensitive execution is to data availability under Fast and ML. |

The eight graph windows informed development. They cover five algorithms. The seven additional kernels test transfer with the same weights and settings. Each timing result refers to the design and hardware budget used in that study. Changing a component can change memory traffic, so the individual gains cannot be added together.

## Earlier routing and timing study

**[Routing and timing results](measurement/brain/routing/README.md)** · [Figures](measurement/brain/routing/Routing-and-Wait.pdf) · [Methods](measurement/brain/routing/methods.md) · [Discussion](measurement/brain/routing/discussion.md)

The neural Indicator observes selected declines to keep the local predictor active. Its producer gate considers both consumers before granting a shared read. A predicts nearby lines and can also choose a future index position. B uses the returned value to generate consumer addresses. The wait MLP improved IPC by **39.78% over Stride plus SPP** across eight later windows and five seeds. Using a fixed 32-stride lead at producer completion gained 43.79% on the same inputs. [Design](measurement/brain/routing/producer_path.png) · [Per-window results](measurement/brain/routing/scorecard.png)

[Online decisions](sim/np_ext/brain_path.hh) · [Indicator](analysis/route_fit.py) · [Local attention](analysis/route_attention.py) · [Index selection](analysis/route_position.hh) · [Wait training](analysis/route_block_fit.py) · [gem5 trials](sim/route_adaptive.py) · [Matched outcomes](analysis/route_coverage.py)

## Previous address-list and placement study

**[Address lists at L2 and LLC](measurement/brain/lists/README.md)** · [Figures](measurement/brain/lists/Address-Lists.pdf) · [Run the comparison](measurement/brain/lists/methods.md) · [Design questions](measurement/brain/lists/discussion.md)

Across eight later GAP windows and five seeds, the neural prefetcher at L2 improved IPC 34.27% over Stride plus SPP. The new B can follow two consumers from one returned value. In BC, the first consumer often determines whether both get a chance. The study separates relation storage, list width, gate calibration, local prediction and L2 versus LLC placement.

## Original joint model

**[Full gem5 comparison](measurement/brain/README.md)** · [English briefing](measurement/brain/Neural-Prefetching.pdf) · [Reproduce on Sacramento](measurement/brain/methods.md)

Across eight later windows and five training seeds, the joint model raised IPC 23.43% over Stride plus SPP and increased DRAM bytes per thousand instructions by 14.32%. In a follow-up, the neural Indicator with B alone gained 28.98% over Stride plus SPP.

**Neural prefetching** · [Design and dataflow](measurement/brain/design.md) · [One-page diagram](measurement/brain/architecture.pdf) · [Indicator](measurement/brain/c/README.md) · [A spatial CNN](measurement/brain/a/README.md) · [B relation attention](measurement/brain/b/README.md) · [Live path](sim/np_ext/brain_path.hh)

The joint implementation predicts whether local or linked addresses need help, generates a set of lines and reads future index or pointer values through the simulated cache. The analyses below document the earlier designs.

## Earlier experiments

Stride and SPP keep running. A supplemental engine can predict a nearby line at consumer commit, transform a value at producer return, or select fields from a conventional fill. The **indicator** decides when to spend a slot.

[Online IPC and traffic](measurement/online/README.md) · [Hardware estimates](measurement/online/storage.md) · [Shared indicator and new address heads](measurement/routing/README.md) · [Execution diagram](measurement/routing/flow.png) · [Joint prefetch study](measurement/plan/README.md) · [Architecture and results](measurement/plan/Joint-Prefetching.pdf) · [Distance feedback and issuer timing](measurement/feedback/README.md) · [Five new figures](measurement/feedback/Distance-Feedback.pdf) · [Commit address generation](measurement/address/README.md) · [Five address figures](measurement/address/Address-Generation.pdf) · [Frozen indicator](measurement/neural/frozen/README.md) · [Flat vs. scalar MLP](measurement/neural/flat/README.md) · [TCN and tree study](measurement/neural/README.md) · [Eight figures](measurement/neural/Neural-Indicator.pdf) · [Earlier tree baselines](measurement/indicator/README.md) · [Simulator results](measurement/traversal/results/README.md) · [Model comparison](measurement/traversal/architecture_review.md)

**Earlier pilot.** In the [short gem5 runs](measurement/online/README.md), IPC improved 7.09% with gated B alone and 2.40% with the selected A and B pair, both measured against Stride and SPP. [Measured IPC by workload](measurement/online/ipc.png) · [Compute pressure](measurement/online/pressure.png)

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
