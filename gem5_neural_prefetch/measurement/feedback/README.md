# Which distance should a load predict?

**Keep the per-load count rule for the next experiment.** Among the three policies on the early-selected distance bank, only the rule cleared all three thresholds. The neural model beat the old global list in total and missed three individual windows. The evidence supports remembering what worked for each load. It gives little reason to put a larger network on the commit path.

[Five figures](Distance-Feedback.pdf) · [Setup and commands](methods.md) · [Network comparison](matched.md) · [Single-slot oracles](oracle.md) · [Confidence output](third_output.md) · [Graph inputs](graph_inputs.md) · [Original study](../address/README.md)

## What changed?

The frozen indicator still decides when to consider a consumer commit (C), producer return (P) or conventional fill (F). A late address can now take a later slot in the same issuer. A refusal releases its slot. A uses a feedback record indexed by the consumer PC to predict a forward distance or decline. Stride and SPP continue throughout.

The original preset reached 749,118 of 7,036,964 gaps left by Stride and SPP. A whole load counts once, after every missing line qualifies. The [decision criteria](criteria.json) require at least 30,000 net additional loads, at most 1.5 million C proposals and at least six of eight later windows at or above the global list. Numbers are means of five integer fits or one deterministic run. Seeds vary the address predictor only.

| Policy | Gained | Lost | Net ± seed SD | C proposals | Windows ≥ list | Net outside PageRank |
|---|---:|---:|---:|---:|---:|---:|
| Release every C slot | 7,508 | 80 | 7,428 | 0 | 2 | −44 |
| Global list | 22,789 | 70 | 22,719 | 4,055,672 | 8 | 22,426 |
| Old 8 → 4 → 8, original overlap | 23,744 | 70 | 23,674 ± 1,954 | 4,055,672 | 6 | 23,364 |
| Distance MLP | 38,922 | 3,444 | 35,478 ± 235 | 856,225 | 5 | 32,224 |
| Same-size tree | 36,734 | 113 | 36,621 | 761,495 | 5 | 29,213 |
| **Highest count** | **37,097** | **166** | **36,931** | **1,164,207** | **6** | **30,777** |

The MLP minus rule difference is **−1,453 ± 235** loads. Its magnitude exceeds the two-SD threshold of 469 loads. The rule wins the pooled comparison. The MLP gains 1,825 more loads but loses 3,278 more. It sends 26.5% fewer proposals. Outside PageRank it leads by 1,447 loads. The tree sends the fewest proposals of the three, and trails the rule by only 310 loads. Seed variation measures training repeatability on these traces. Workload variation is much larger.

![System gain and traffic against the fixed criteria](results.png)

## What did the network learn?

The selected bank has four adjacent eight-line bins, 32 remembered commits per tagged load and counter halving every 16 visible gap updates. Its seven inputs are the four normalized counts, recent proposal reward, byte step and current service. A 16-unit hidden layer feeds four bin logits and one no-send logit. A choice emits the first eligible line in the winning bin that has not appeared in the four recent proposals accepted by the issuer. This lets A generate an address outside the conventional candidates.

**Retraining without the histogram collapses net gain to −2,744.** Removing reward gives +32,814. Removing byte step gives +35,884, close to the full model. Removing service gives +39,274 but only +32,090 outside PageRank versus +32,224 for the full network. A current service input useful for the old ranker can interfere with the new abstention decision. We kept the early choice throughout. [Input refits](probes.csv) · [Every window](windows.csv) · [Every seed](fits.csv)

The MLP falls short of the list in BC kron by 7 loads, BFS kron by 297 and SSSP kron by 9. BFS urand contributes +21,777 of the +35,478. Refitting without the test algorithm reduces the aggregate MLP result to **+30,052 ± 3,269** and the tree to +35,373. Those refits share the pooled early bank, thresholds and frozen indicator. They measure transfer of weights, with a separate [encoder transfer test](encoders_transfer.csv) that also omits the algorithm from calibration.

![Window differences and input ablations](inputs.png)

## Should A use a CNN, TCN or residual network?

The [architecture comparison](matched.md) uses a separate common reference bank. It has eight four-line bins, 16 remembered commits and a decay interval of four. The models have the same inputs, credit target, shared MAC resource and early proposal limit. Their actual rates vary. All chose the early 75th percentile of their own margin. This comparison isolates the architecture better than comparing them to the separately tuned four-bin model.

| Encoder | Learned operation | MACs | Model bytes | Extra history | Cycles | Positive top-1 | Any-bin AP | Net | Free compute |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | Mix all bins and context once | 160 | 232 | 0 | 10 | 27.06% | .370 | 26,866 | 36,769 |
| Deep MLP | Second 8-unit layer | 224 | 329 | 0 | 13 | 26.44% | .381 | 23,563 | 37,030 |
| Residual MLP | Add the hidden input back | 224 | 329 | 0 | 13 | 27.13% | .405 | 22,630 | 36,843 |
| 1D CNN | Slide a three-bin filter over distance | 336 | 375 | 0 | 19 | 27.62% | .371 | 11,030 | 37,122 |
| Causal TCN | Combine eight prior snapshots at dilations 1, 2, 4 | 544 | 355 | 2,816 B | 26 | 25.98% | .454 | −341 | 35,627 |
| Highest count | Read the strongest nonempty bin | 0 | 0 | 0 | 2 | 30.24% | .361 | 38,736 | 38,916 |

AP asks whether any bin has credit. Top-1 asks whether the chosen bin has credit on a positive example. Both use the [logged sample](encoders_later.csv). Dense net uses actual feedback and rebooking. Free compute reruns all decisions with zero extra latency and no MAC contention. Even then the CNN's apparent lead over the other networks is small relative to their seed spread. TCN detects opportunities well but picks the address less accurately. A wider temporal receptive field cannot compensate for a blocked issuer here. The residual model is one skip block.

**A GNN needs observable neighbors.** The current C interface retains one compressed return and no producer list. At the dominant BFS PC none of 352,626 later admitted commits has a retained relation. On CC only 12.07% of the retained records come from the required producer. Masking these fields changes held-out credit by less than the seed spread. We tested the inputs and did not train a GNN on fabricated edges. A producer-to-consumer predictor can expose the missing edge explicitly. [Graph audit](graph_inputs.md)

![Network gains, losses and added computation](networks.png)

## What does a late result cost?

Of 4,055,672 C slots, 2,698,580 were already at the first eligible cycle. The old forfeit rule made one cycle look prohibitive. Here the original seed-811 actions are rebooked through the frozen FIFO. P and F keep their choices. Their handoffs can move.

| Added cycles | Deadline check alone | FIFO net | P/F gains | P/F losses |
|---:|---:|---:|---:|---:|
| 0 | 25,644 | 25,644 | 0 | 0 |
| 1 | 25,625 | 24,924 | 11 | 709 |
| 6 | 25,529 | 19,594 | 39 | 5,967 |
| 16 | 25,286 | −1,378 | 158 | 26,806 |
| 32 | 24,873 | −56,953 | 196 | 81,992 |

The deadline check reproduces 99.55% retention at +6 and 96.99% at +32. FIFO order makes a delayed C postpone following P/F traffic. P/F-only gains and losses overlap with C coverage and cannot be added to system net. [Full +1 through +16 and lane sweep](rebook.csv)

![Rebooking and lane study](timing.png)

**When a refusal becomes visible matters.** The main calculation charges all A work and releases a refused reservation immediately. A conservative FIFO holds the pending entry through resolution. The selected MLP then falls to −22,138 while the rule stays at +36,913 and the tree at +36,488. Allowing previously rejected P/F events to retry under immediate release instead gives +56,642 for the MLP, +54,721 for the rule and +59,251 for the tree. Even disabling C gives +30,165 in that version. Keep the original admission population for the decision. Do not charge those extra P/F wins to A or reserve a private MAC array based on these numbers.

**A smaller rule is practical.** With conservative release, 16 remembered commits tie 32 at +11,616 in the early suffix and win on stall ticks. At 2, 6 and 10 modeled cycles, early validation selects 16 each time. Later gains are +36,932, +36,274 and +34,819 respectively. Four records fall to +27,543 at two cycles. With a zero reward cutoff the rule needs no reward storage, division or neural weights. [Storage selection](capacity_choice.csv) · [Later sensitivity](capacity_later.csv) · [Bit counts](methods.md)

## Confidence and the next address source

A third readout trained on the four frozen hidden activations gives AP .034 versus .170 for the depth-six confidence tree. With the old ranker sharing MACs, the extra output gives +5,948 versus +21,017 for the tree. Both release refused slots. **All 249,101,620 original score bytes match.** [Confidence experiment](third_output.md)

![Consumer PC contributions and hindsight limits](instructions.png)

With one line per commit, retrospective choices yield +110,607 for eight offsets and +279,649 for 128. Exact assignment adds only a little more. BFS and CC account for 235,153 of the latter greedy gains. Two PCs supply 94.67% of the original seed-811 neural gain. BFS consumes the returned pointer directly. CC uses the pointer plus four bytes in the later windows. These links motivate fetching the pointer array early. [Instruction and pointer checks](oracle.md)

Everything here measures **timely opportunities in recorded executions**. Queue changes cannot alter the demand trace. These numbers do not establish IPC, actual DRAM traffic, energy or a closed-loop speedup.
