# Does the prefetch indicator need ordered history?

**Follow-up.** The [flat-history comparison](flat/README.md) selected a four-unit scalar MLP for the [frozen indicator](frozen/README.md). The MLP below is the original eight-unit baseline.

**Keep the small MLP as the neural candidate. Keep the credit tree as the system baseline.** The MLP transfers better when the fit excludes an entire algorithm. The ordered TCN fails to beat both the MLP and a retrained shuffled TCN on timely reach outside PageRank at any tested length. Even the best gate here leaves a large gap between knowing when to act and finding the right line.

[Eight figures](Neural-Indicator.pdf) · [Methods and commands](methods.md) · [Integer models](models/) · [Five-seed results](comparison.csv) · [Architecture search](stream_search.csv) · [State updates](history.md) · [Hardware](stream_cost.md)

All experiments ran on Sacramento CPUs. We used recorded gem5 traffic with L1D Stride and L2 SPP always on. The replay holds demand timing and conventional handoffs fixed. **These numbers measure prediction quality and scheduling opportunities. They cannot establish IPC, pollution, energy or net traffic.** The [later online study](../online/README.md) measures IPC and traffic in closed-loop execution.

![Indicator from commit feedback to the common issuer](architecture.png)

## What does the network learn?

The [earlier evidence](../triggers/evidence.md) led to three trigger points and two different questions. A consumer can need help soon even if the current load was healthy. A trigger can also see a future gap and still be too late or unable to supply its address.

- **Future gap risk.** Will the linked consumer issue any uncovered or late Fast load in the next 1,024 cycles? This is a binary label.
- **Timely utility.** How much unique help could this trigger provide? Each demand shares credit across all its timely triggers. We average credit under fixed 128-cycle and recorded demand service, then cap at one. This score is a ranking signal. We evaluate it against the existence of an actionable, timely contribution.
- **Decision.** Compare each byte score to its own inclusive threshold. Both must pass for the primary policy. Learn thresholds separately for each seed on the early suffixes. Offer one output at commit, one at return or four at typed fill. Fast continues independently. Neither a launch fraction nor an ML share enters the objective.

The [input transform](../../analysis/neural_data.py) supplies 21 scalar inputs. Current commit gap bypasses the update queue. The age of the last access and the age of the last gap come from published timestamps. The latter can refer to a gap older than the sequence. Linked producer returns and typed fills cannot read a future consumer result. A full PC tag locates the history. Raw PC and value summaries stay out of the main network.

The [C++ path](../../analysis/neural_infer.cc) runs the ordered TCN once per published commit, including commits that do not launch. A query reads the cached vector. There is no temporal rebuild at a normal trigger. The shuffled diagnostic deliberately rebuilds after permuting valid steps. The [MLP](../../analysis/neural_model.py) uses just the scalar branch, with the same eight-unit hidden layer and both heads. Offline training freezes all parameters before replay.

## Which inputs and labels matter?

![Refitted input and label tests](inputs.png)

The [ablation fits](ablate_inputs.csv) use the same 128,000 screening examples per condition, distinct from the larger final fits. The table shows mean AP for recorded-service actions across later windows and five seeds.

| Change from the core inputs | MLP | Ordered TCN |
|---|---:|---:|
| Core with shared credit | 0.239 | 0.252 |
| Drop joint feedback and gap age | 0.186 | 0.163 |
| Drop current commit gap | 0.217 | 0.249 |
| Drop age since last access | 0.227 | 0.259 |
| Drop age since last gap | 0.243 | 0.261 |
| Drop timely SPP history | 0.219 | 0.233 |
| Drop timely Stride history | 0.235 | 0.233 |
| Drop relation count | 0.217 | 0.241 |
| Drop service | 0.223 | 0.242 |
| Drop all timing | 0.249 | 0.235 |
| Replace credit with blended binary actions | 0.188 | 0.208 |

The signal that travels most clearly from the [tree study](../indicator/README.md) is the combined feedback. The earlier tree's reliance on one timing feature does not carry over uniformly. For the MLP, omitting service alone hurts while omitting all timing slightly improves this metric. Inputs can substitute for each other. A single refit comparison is insufficient to establish necessity.

On the smaller [transfer refits](ablate_transfer.csv), credit beats blended targets for both networks. Raw PC features change the MLP from 0.195 to 0.192 but improve the TCN from 0.179 to 0.204. This is mixed evidence. The PC-free decision follows the earlier portability concern and is worth challenging on truly new binaries.

## Does order survive transfer and scheduling?

![Phase change and omitted algorithm comparison](generalization.png)

[Later windows](later_windows.csv) · [Omitted algorithms](unseen_windows.csv) · [Original tree refits](reference.csv)

| Quantized model | Gap AP | Action AP | Gap AP, algorithm omitted | Action AP, algorithm omitted | Action AP, algorithm omitted and PR excluded |
|---|---:|---:|---:|---:|---:|
| Dual tree | 0.794 | 0.269 | 0.684 | 0.195 | 0.231 |
| MLP | 0.763 | 0.250 | 0.763 | 0.214 | 0.267 |
| Ordered TCN | 0.773 | 0.260 | 0.757 | 0.205 | 0.251 |
| Shuffled TCN | 0.782 | 0.262 | 0.757 | 0.208 | 0.255 |

Mean AP gives each window one vote. Each omitted-algorithm fit excludes every early graph of the tested algorithm. Hyperparameters were chosen on the common early pool. This is weight transfer within five algorithms. It is not independent validation on new applications.

![Matched history lengths and publication delays](order.png)

The [order experiment](order.md) retrains each architecture at each publication delay. Below, reserve the same available slots under a 16-cycle decision, one query per cycle, recorded service and the calibrated AND. The ideal picker assigns useful lines retrospectively after queueing, prioritizing deadlines. It measures opportunity with knowledge the hardware lacks.

| History / update cycles | MLP ideal | Ordered ideal | Shuffled ideal | MLP fixed | Ordered fixed | Shuffled fixed |
|---|---:|---:|---:|---:|---:|---:|
| 4 / 3 | 23.224% | 23.203% | 23.293% | 2.182% | 2.148% | 2.055% |
| 8 / 4 | 23.280% | 23.214% | 23.166% | 2.136% | 2.146% | 2.182% |
| 16 / 5 | 23.234% | 23.210% | 23.217% | 2.096% | 2.129% | 2.100% |

All six columns exclude PageRank. Order gives a small eight-step AP advantage, but the MLP has higher mean ideal reach at all three lengths. The 16-step ordered model leads fixed reach in that row by less than one seed standard deviation. These observations do not support paying for a temporal encoder yet. The [four-step](issuer_windows.csv), [eight-step](h8_windows.csv) and [sixteen-step](h16_windows.csv) replays are paired by exact dynamic load. The last two were triggered by looking at the longer-history diagnostics. They do not change the early selection.

## What actually passes the gate?

![Reserved slots and whole loads reached](reach.png)

The [calibration grid](issuer_calibration.csv) maximizes reached ROB-head stall weight under both service screens with ideal address choices. For the primary four-step comparison, the [strict AND cutoffs](issuer_cutoffs.csv) choose utility byte 1 in all 20 model and seed pairs. For the MLP the risk cutoff ranges from 27 to 51. When either head can be disabled, risk alone attains the unrestricted optimum in 15 of 20 fits. A low utility cutoff still excludes zero-credit scores.

| Four-step policy outside PageRank | Risk only | Utility only | AND |
|---|---:|---:|---:|
| MLP, ideal | 22.961% | 23.434% | 23.224% |
| MLP, fixed | 2.311% | 2.140% | 2.182% |
| Ordered TCN, ideal | 22.973% | 23.556% | 23.203% |
| Ordered TCN, fixed | 2.278% | 2.174% | 2.148% |

Shared credit helps ranking. The two-head veto does not consistently improve both address policies. This is a reason to test utility as a priority signal among competing requests. It does not justify retuning on the later traces.

The matched MLP selects 29.46% of eligible events and launches on 18.39%. It reserves 14.27M slots compared with 20.75M for no filter. Under fixed rules it gains 130,659 and loses 42,620 whole demands relative to that control, for a mean net gain of 88,039. Under 128-cycle service its fixed-rule reach is 15.60%. Recorded service gives 10.64%. The scores and reservations are identical across these service checks.

[Policies by seed](issuer_summary.csv) · [Prior tree comparison](reference_windows.csv) · [Dual thresholds and issuer protocol](issuer.md)

## What does a smaller architecture buy?

![Selection budget and publication loss](sizing.png)

The [five-seed screen](stream_search_seeds.csv) selects four steps, two channels, eight hidden units, INT8 and ten epochs within the measured early query-spacing budget. If we lift the throughput limit, a wider TCN raises the best four-step early score from 0.3915 to 0.4161 and doubles the query interval. Only the chosen four-step model and matched controls receive the hardware-specific replay. The scalar state delay stays matched even though the scalar models could publish earlier.

![Impact of query spacing and decision latency](throughput.png)

| Implementation under a 32-lane total cap | Indicator bits | MACs per update | MACs per query | Decision / spacing, cycles | Fixed reach, all |
|---|---:|---:|---:|---:|---:|
| Dual tree, 613 nodes | 54,796 | 0 | 0 | 12 / 1 | 10.93% |
| MLP, 194 parameters | 22,562 | 0 | 184 | 9 / 7 | 9.07% |
| Ordered TCN with lookup, 254 parameters | 30,408 | 12 | 200 | 15 / 13 | 5.99% |

The tree requires pipelined comparators and node reads. The hardware comparison holds multiplier count to a ceiling, without equating die area or power. The TCN leaves 20 lanes for queries, of which 16 form complete reduction groups. Giving it a separate update engine restores a seven-cycle query interval. Fully unrolling the MLP costs 208 query lanes and raises its fixed reach to 11.22%. Throughput can outweigh a small gain in ranking quality. [Hardware schedules and bit counts](stream_cost.csv) · [Storage assumptions](stream_cost.md)

## What is still missing?

![Non-PageRank gains and line fragments](workloads.png)

Outside PageRank, fixed selection at commit supplies just 158 useful fragments for the MLP, compared with 252,246 under ideal selection with the same reservations. At producer return these counts are 5,993 versus 65,545. At fill they are 30,609 versus 73,372. A split load may require two fragments. The whole-load net is only +1,669 outside PageRank and both CC windows regress. Even the earlier credit tree reaches only 2.25% outside PageRank under the fixed rules.

**Decision for discussion.** I would keep joint Fast feedback, the two separate training targets and the scalar MLP. I would retain the credit tree as the low-cost comparator. The first question is whether a cheap first stage can preserve enough useful triggers for the MLP, and whether utility should rank competing launches. The largest address opportunity is at commit. No new address generator or learned relation selector has been trained here.

## Verification

The incremental integer evaluator matched direct evaluation on all 172,800,000 sampled score bytes across three lengths, four models, two heads, five seeds and 1,440,000 event positions. The [early](audit_early.csv), [later](audit_later.csv), [eight-step](h8_audit.csv) and [sixteen-step](h16_audit.csv) audits record each window. The original trees reproduced their reference images and counters at seed 811. The no-filter and reactive counters also match the previous replay.

For the code, start with [selection](../../analysis/neural_select.py), [training](../../analysis/neural_train.py), [integer inference](../../analysis/neural_infer.cc) and [the issuer](../../analysis/neural_issuer.cc). Use the [terminal report](../../analysis/neural_report.py) to inspect the checked-in results.
