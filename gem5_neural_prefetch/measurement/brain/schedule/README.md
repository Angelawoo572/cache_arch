# When should B start a producer read?

[Methods and commands](methods.md) · [Original graph comparison](../groups/README.md) · [Generalization experiments](../transfer/README.md)

These diagnostics ask whether the main obstacle is permission to start a read, the time it starts, or the order in which its dependent requests enter the queue. All three comparisons use the original `fixed` configuration, `return_lead32_s4`, as their **parent**. The main generalization experiments use `root_broad`, which keeps the learned root score and applies a more permissive cutoff.

## Why timing matters

In the [archived BC Kron window](../groups/elements.csv), the index load at `0x4043e1` feeds `0x4043e9` on every observed iteration. A second load, `0x4043ca`, uses about one fifth of the indices. In the 52,009 cases where Fast missed or was late for both consumers, their demand issue times were a median of 343 cycles apart. A single index can identify both addresses, yet each line has its own deadline. The parent already attempts both children when the relations are available and it grants the shared read. [Shared uses](../groups/shared.csv)

In the [PageRank Kron data](../groups/elements.csv), the dependent demand typically issues one cycle after its index returns. Reading a future index gives B a chance to start earlier. A longer lead can also fetch a line too early or consume a queue slot needed by a more urgent request.

## How much does B permission matter?

[16 gem5 runs](pairs_runs.csv) · [Execution checks](pairs_audit.csv) · [Aggregate changes](pairs_rank.csv)

Opening the root gate raised geometric IPC by **7.10%** and DRAM bytes per instruction by **0.72%**. Four of eight early windows improved. The largest effect came from BC Kron, where the original model passed only 145,287 of 640,408 linked decisions. Letting the eligible roots through helped even though the issuer filled much more often.

| Early window | IPC change | DRAM change | Full-queue events, parent → open |
|---|---:|---:|---:|
| BC Kron | +54.04% | +2.53% | 13,943 → 104,753 |
| SSSP Kron | +10.44% | −3.51% | 2,104 → 2,422 |
| BFS Kron | +2.09% | −0.09% | 1,765 → 3,877 |
| PageRank Kron | +0.11% | −0.03% | 708 → 649 |
| CC Urand | −0.20% | +0.59% | 57 → 45 |

The denominator here is the **original neural parent on the early window**. This is a different question from comparing the installed neural policy with Fast on a later checkpoint. An open cutoff still pays for the root score. A gate bypass also removes the compute reservation.

## What does the small context network learn?

The [108-setting screen](pressure_screen.csv) tested whether to relax B's cutoff in the next period. The best model using all eight inputs chose four 256-load chunks per period, eight hidden units, a learning rate of 0.005 and six epochs. That costs 72 MACs every 1,024 committed loads, 117 bytes for the parameter image and nine idle cycles to first visibility. The history and pending update require additional state.

Across [five offline fits](pressure_selected.csv) the full model reached 0.569 average precision, compared with 0.538 when the four pressure features were masked. The ranking reversed when we weighted decisions by the measured cycle difference. Against always opening B, the projected gain was 25,781 cycles with all inputs and 35,370 with the pressure inputs masked. The top unrestricted setting in the screen also used the masked inputs. These estimates reuse two full trajectories, so the live test checks how a changing policy actually behaves.

[Validation windows](pressure_windows.csv) · [Features, labels and timing](methods.md#root-permission-and-pressure) · [Selected training settings](pressure.json)

### Does queue pressure change the live result?

The [16 gem5 runs](context_runs.csv) keep the periodic network's cost constant. Each version received 41,802 update opportunities. With queue and traffic inputs, 35,601 of 38,594 completed updates relaxed B's cutoff. With those four inputs masked, 33,470 of 38,572 did. The remaining opportunities found the update path busy. A relaxation lets an otherwise rejected request proceed to later checks. It does not guarantee a packet.

| Early windows, fit 811 | IPC vs parent | DRAM bytes per instruction vs parent |
|---|---:|---:|
| Open B cutoff | +7.099% | +0.722% |
| Periodic MLP with pressure | +7.090% | +0.297% |
| Periodic MLP with pressure masked | +7.090% | +0.365% |

Adding the pressure signals raised IPC by 0.24% in BC Kron and 0.20% in PageRank Kron but reduced it by 0.56% in BFS Kron. Across eight windows the geometric mean changed by less than 0.001%. Both periodic models let B issue more often than the original gate. These results give little reason to add a third network to the deployed design. They leave open how the same inputs would behave under heavier bandwidth contention.

[Run checks](context_audit.csv) · [Aggregate changes](context_rank.csv)

## Do an earlier start or a different order help?

![Change in IPC for seven controls on the same eight early windows](diagnostics.png)

The [32 timing runs](timing_runs.csv) changed one setting at a time under the original neural cutoff. Moving the maximum scaled lead from 32 to 64 helped PageRank Kron (+5.02%) and PageRank Urand (+3.11%). It hurt SSSP Kron (−5.61%) and BC Kron (−1.65%). Across eight windows IPC rose 0.14% and DRAM bytes per instruction rose 0.73%.

Letting launches start every cycle helped BFS Kron (+6.04%) but hurt PageRank Urand (−5.92%). The final handoff cap stayed fixed. Full-queue events across the suite rose from 24,108 to 271,959. The issuer delivered 96,083 fewer child packets.

In BC Kron, shorter-separation priority reversed 31,179 decisions and longer-wait priority reversed 58,139. They reduced full-queue events from 13,943 to 12,855 and 12,054, respectively. Neither delivered more child packets or raised IPC. With the same parent, opening the root cutoff let 464,066 additional child packets reach the cache interface in BC. Changing permission had the largest effect on this window.

The common design keeps the 32-stride lead, four-cycle launch spacing and original child order. The timing results give no estimate of how these changes interact with a different cutoff.

[Window results and counts](diagnostics.csv) · [Checks](timing_audit.csv) · [Aggregate ranking](timing_rank.csv)

## What each comparison measures

| Diagnostic | Change from the parent | Question |
|---|---|---|
| `pairs` | Keep both Indicator networks running and open only the B root cutoff | How much does rejecting an eligible root cost or save? |
| `context` | Let a small periodic MLP relax B's decision, then mask the four pressure inputs at equal compute cost | Do shared resource signals help beyond recent miss behavior and progress? |
| `timing` | Separately increase scaled-index lead, reduce launch spacing, or change the priority of the two children | Which timing change affects execution with the original cutoff? |

The gem5 comparisons use eight early graph windows and fit 811. The context model trains on portions of these same windows. We use the results to diagnose the design. Claims about transfer require separate programs or held-out windows.
