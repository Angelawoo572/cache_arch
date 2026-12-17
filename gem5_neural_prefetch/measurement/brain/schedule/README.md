# When should B start a producer read?

[Methods and commands](methods.md) · [Original graph comparison](../groups/README.md) · [Generalization experiments](../transfer/README.md)

These diagnostics ask whether the main obstacle is permission to start a read, the time it starts, or the order in which its dependent requests enter the queue. All three comparisons use the original `fixed` configuration, `return_lead32_s4`, as their **parent**. The main generalization experiments use `root_broad`, which keeps the learned root score and applies a more permissive cutoff.

## Why timing matters

In the [archived BC Kron window](../groups/elements.csv), the index load at `0x4043e1` feeds `0x4043e9` on every observed iteration. A second load, `0x4043ca`, uses about one fifth of the indices. In the 52,009 cases where Fast missed or was late for both consumers, their demand issue times were a median of 343 cycles apart. A single index can identify both addresses, yet each line has its own deadline. The parent already attempts both children when the relations are available and it grants the shared read. [Shared uses](../groups/shared.csv)

In the [PageRank Kron data](../groups/elements.csv), the dependent demand typically issues one cycle after its index returns. Reading a future index gives B a chance to start earlier. A longer lead can also fetch a line too early or consume a queue slot needed by a more urgent request.

## What each comparison measures

| Diagnostic | Change from the parent | Question |
|---|---|---|
| `pairs` | Keep both Indicator networks running and open only the B root cutoff | How much does rejecting an eligible root cost or save? |
| `context` | Let a small periodic MLP relax B's decision, then mask the four pressure inputs at equal compute cost | Do shared resource signals help beyond recent miss behavior and progress? |
| `timing` | Separately increase scaled-index lead, reduce launch spacing, or change the priority of the two children | Which timing change affects execution with the original cutoff? |

The gem5 comparisons use eight early graph windows and fit 811. The context model trains on portions of these same windows. We use the results to diagnose the design. Claims about transfer require separate programs or held-out windows.
