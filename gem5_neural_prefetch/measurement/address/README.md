# Which line should a consumer commit predict?

> **Follow-up.** The parallel and serial numbers here hold the original slots fixed. [Rebooking late requests](../feedback/README.md) changes the timing conclusion. This table alone cannot justify a separate MAC array.

**Keep a training-frequency list as the low-cost control. Carry the small neural ranker as a challenger.** The neural version recovered 23,674 extra loads over the old step rule. Frequency order with the same eight distances and the same duplicate filter recovered 22,719. The difference of 955 loads is smaller than the neural model's 1,954-load standard deviation across fits. The largest practical change came from learning when to leave an address slot empty.

[Five figures](Address-Generation.pdf) · [Experiment and commands](methods.md) · [Predictor](predictor.json) · [Measured outcomes](summary.csv) · [Frozen indicator](../neural/frozen/README.md) · [C++ inference](../../analysis/address_runtime.cc)

![Later whole loads reached and proposals per policy](comparison.png)

## What did we change?

The experiment changes only the virtual line chosen at an admitted consumer commit (C). Stride and SPP run throughout the recorded execution. The frozen indicator keeps its exact scores, admission history and handoff times. Producer returns (P) and conventional fills (F) keep their original address rules. The primary comparison gives C one usable line. A trigger that cannot meet its handoff forfeits the slot.

A gap is a demand that the conventional pair left uncovered or served late. A split demand must receive every missing line on time. Under recorded service the original system reached 749,118 of 7,036,964 later gaps, including 749,038 reachable with P and F alone. Commit was adding only 80 whole loads. These measurements are replay opportunities. They say nothing definitive about IPC, pollution or actual DRAM bytes.

| Address rule at C | Proposals | Gained | Lost | Net | Whole-gap reach | Without PageRank |
|---|---:|---:|---:|---:|---:|---:|
| Original address rules | — | — | — | 0 | 10.645% | 2.330% |
| Constant +13 lines | 4,055,672 | 21,998 | 72 | +21,926 | 10.957% | 3.615% |
| Online displacement table | 1,912,431 | 22,385 | 54 | +22,331 | 10.963% | 3.539% |
| Frequency order | 4,055,672 | 22,789 | 70 | +22,719 | 10.968% | 3.662% |
| Neural order | 4,055,672 | 23,744 | 70 | **+23,674** | **10.982%** | **3.717%** |
| Frequency + confidence | 1,249,599 | 22,170 | 71 | +22,099 | 10.960% | 3.642% |
| Neural + confidence | 1,249,599 | 23,007 | 71 | +22,936 | 10.971% | 3.692% |

All gains and losses are paired against the original address rules on identical dynamic loads. Neural counts are rounded five-seed means. Against frequency order directly, neural order gains 8,164 and loses 7,209. Four of five seeds improve net count. One loses 1,743. These seeds share the same traces. With a fixed 128-cycle service assumption the neural net gain is 26,885, with 26,009 after confidence filtering. [Individual outcomes](windows.csv) · [Direct pairs](pairs.csv)

## What does the selected predictor do?

~~~text
                       Current consumer commit
                                  |
                    Published state + current load
                   /              |                \
       Frozen indicator     Address ranker       Optional confidence
         21 → 4 → 2           8 → 4 → 8              depth 6
         INT8 weights        INT4 weights           8-bit score
               |                   |                      |
          Keep C slot       Rank line offsets       Permit a proposal
               |                   |                      |
               +-------------------+----------------------+
                                   |
                     Skip the four recent C proposals
                     Add the best offset to the VA line
                                   |
                    One line at the original handoff
~~~

1. Read the current and prior line steps, byte step, repeated-step run length, mean interval, elapsed time since the last published access, current load service and elapsed time since the last published gap. The online table evolves on every published commit, including events with no neural query.
2. Learn the eight offsets with the highest total training credit in the sampled fit. The reference fit selected +13, +15, +14, +11, +12, +16, +17 and +10 lines, in that order. The search allowed both signs up to 64 lines. No PC-specific mapping or hand-written distance is used.
3. Rank those addresses with one clipped hidden layer. The chosen network has 64 weights and 12 biases. Compare its list with the last four C proposals. Take the highest ranked remaining line. The frequency baseline uses the same initial offset order for every event. Ranking only the first choice recovers 22,420 net loads.
4. In the optional confidence experiment a small tree estimates whether any of the eight offsets could help. It reads the same eight inputs. It can suppress the address while leaving the gate and slot charged. The early calibration chose a 10/255 cutoff on a quantized score. The comparison keeps the original unfiltered model visible.

The optional tree reduces later proposals by **69.19%** while retaining **96.88%** of the net gain and 97.95% of the net stall weight. The fraction of C proposals with at least one timely match rises from 0.61% to 1.88%. Most proposals still lack a timely match in this evaluation. Some may refer to data outside the measured targets. This is an exploratory follow-up motivated by the low match rate. [Calibration curve](confidence_curve.csv) · [Filtered windows](confidence_later.csv)

## Which labels and inputs helped?

![Predicted target and single-input ablations](learning.png)

Predicting the next same-PC access recovers 7,603 net loads. Predicting the next Fast gap reaches 11,666. Predicting the nearest actionable line reaches 19,030. Learning the set of lines that could arrive on time reaches 24,171. Shared credit assigns one unit to a missing line across all timely C triggers and was selected on earlier windows. Two-service supervision reached 25,104 on later windows. We retained the early choice. Changing the target relearns the offset dictionary and may change which positive examples are sampled.

The byte step and current service were the only individual removals that reduced average net reach on both splits. Several other effects changed sign. Removing gap age hurt the early suffix by 64 loads and helped the later phase by 1,845. The evidence for any one indispensable input is weak. The wider feature probes include current Fast outcome, values, cross-PC history and published producer information. The captured instruction semantics are limited to width, position and relation form. Full decoded operands were unavailable at this interface. [Input and target refits](ablation.csv) · [Search](screen.csv)

## Does ordered history help?

![Timing and ranking with the full offset vocabulary](history.png)

On positive samples with a 128-offset output, GRU has the highest later top-1 hit rate at 5.42%. The scalar MLP reaches 5.12%. With PageRank removed, GRU retains 4.266% of the best single-choice credit versus 4.245% after shuffling and retraining. Causal TCN reaches 4.095% versus 4.160% shuffled. Local cross-attention has the best omitted-algorithm credit score among these five encoders at 2.82%. The full GRU computation fits only 149 of 28,727 positive slots even under an optimistic throughput assumption. Incremental state updates or smaller readouts could change the cost of these encoders. [Temporal results](temporal_summary.csv) · [Timing](temporal_timing.csv)

## How much hardware does A require?

![Address delay sensitivity and array size](timing.png)

The ranker costs an estimated **235 additional bytes** with recent-proposal state, excluding the existing indicator and shared engine. It needs a separate 32-lane MAC array to match the six-cycle gate under the study model. The array runs for 11,034,004 queried C events in later windows, including queries that the gate rejects. That is 706,176,256 extra MACs. The optional tree needs separate comparators and storage for 125 nodes. A simple 16-bit heap layout with 127 positions takes 254 bytes before pipeline registers.

At 16 lanes, the net gain drops to 2,933. At 64 lanes it stays at 23,674. Waiting for gate approval before starting arithmetic yields 2,504. Even one added parallel cycle lowers the gain to 3,606 because 2,698,580 of the 4,055,672 slots have no extra cycle of slack. A different issuer that can reschedule requests may behave differently. The additional array, comparison bandwidth, clock feasibility and energy need physical validation. [Timing configurations](budget.csv) · [Prediction hashes and query counts](inference.csv)

## What still gets missed?

![How many lines fall outside the eight learned distances](opportunity.png)

BFS urand alone contributes 16,399 of the 23,674 additional loads. Both CC windows favor frequency order. SSSP, BC and PageRank receive little additional help from this C path. Across all later windows the unrestricted union of the 128 legal offsets adds 288,880 loads with fixed P and F. The eight learned offsets can name 118,079 of those net additions if every ranked line gets a free output. The actual controller has a single C slot, and its ranking and duplicate handling recover 23,674. The two union figures ignore bandwidth. They isolate vocabulary loss and competition between possible addresses. [Ranked sets](rank_union.csv)

With one line per commit, [retrospective earliest-deadline selection](../feedback/oracle.md) adds **110,607** loads from the same eight offsets and **279,649** from 128. Exact global assignment adds 110,836 and 279,741. Choosing the right address matters much more than adding issue slots here.

When we omit the evaluated algorithm from A's fit, the mean gain is 27,224. Each fold learns its own vocabulary. The upstream indicator, model choice and comparison traces remain shared. This probes transfer within the study. It does not establish that withholding data improves performance.

**Decision for discussion.** Keep the low-cost frequency list with the recent-address check, the online displacement table and neural ranking in the next comparison. Preserve the confidence experiment separately. The current evidence is too small and too timing-sensitive to justify a dedicated array solely for the ranker. Producer returns and conventional fills remain unchanged here.
