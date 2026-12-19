# Walking a remembered list in parallel

[By path](paths.csv) · [By input](inputs.csv) · [By group](groups.csv) · [Every run](runs.csv) · [Byte ledger](hardware.csv) · [Methods and commands](methods.md)

**A table row that remembers eight far lines, each starting its own pointer walk, makes a repeated list walk 10 to 13 times faster. Nothing else moves.** On 35 inputs and five fits, geometric mean IPC over Fast rose from 29.19% to **75.09%**. The whole gain is on the five repeated lists. The other 30 inputs never hit a checkpoint and all 150 of their runs repeat the committed cycle counts.

**C now uses the checkpoints.** The selected plan adds one line, `farPath 512 640 32 31 8`, and leaves out the timeline and its priority rule. It reaches **75.12%** over Fast with 93,231 bytes above Fast. The plan before it reached 29.19% with 107,357. The 75.09% above keeps the timeline and needs 123,981 bytes. Nothing was trained.

## What does each path add?

| Input group | Inputs | B added to Fast | A added to that | C added to both | All over Fast |
|---|---:|---:|---:|---:|---:|
| Graph | 8 | +44.57% | -0.06% | +0.09% | +44.62% |
| Index and CSR | 3 | +34.18% | +0.10% | 0.00% | +34.31% |
| SpMV | 1 | +24.94% | -0.03% | 0.00% | +24.90% |
| Branching | 4 | -0.14% | +238.14% | -9.04% | +207.15% |
| Search tree | 4 | +1.54% | +1.99% | +0.46% | +4.04% |
| Repeated list | 5 | +1.25% | 0.00% | +774.82% | +785.79% |
| Hash | 2 | -0.51% | 0.00% | +0.41% | -0.10% |
| First walk | 2 | -0.01% | 0.00% | +0.01% | +0.01% |
| Regular | 5 | 0.00% | 0.00% | 0.00% | 0.00% |
| Stencil | 1 | 0.00% | 0.00% | 0.00% | 0.00% |
| **All** | **35** | **+12.62%** | **+15.19%** | **+34.99%** | **+75.12%** |

Each column adds one path to the system on its left: B to Fast, A to Fast and B, C to all three. [`paths.csv`](paths.csv) has the same three steps for every input.

* **B carries the indirect inputs.** The graph, index and SpMV groups gain 24.94% to 44.57% from B and at most 0.11% from A or C.
* **A carries the tries.** The branching group gains 238.14% from A.
* **C carries the repeated lists.** The five lists gain 774.82% from C.
* **C still costs A one trie.** `radix_base` loses 31.55% when C is added. The loss was there before this stage and comes from the parts of C that this stage did not change.
* **Hash chains, first walks, the regular inputs and the stencil stay within 0.52%** at every step.

## Why was C late on a list?

The committed C looks a few visits ahead and then follows returned pointers one hop at a time. Each hop waits for the line before it, so the walk moves at the speed of memory and cannot get ahead of the core. On the five repeated lists it issued 203,693 lines per fit and 85,974 of them arrived late.

## What does a checkpoint do?

A visit is the first retired load of a new line. It is linked when a value loaded from the line before points into it.

1. **Record.** Every 256 visits one visited line becomes a checkpoint. Its row stores the lines visited 640, 672 and so on up to 864 visits later, as eight 18-bit line offsets. A row may span one step that no pointer explains, which is where a walk starts over at its head.
2. **Issue.** An L1 miss on a checkpoint issues the eight lines, one per cycle.
3. **Walk.** Each of the eight lines starts a walk of 31 hops. When a line returns, the pointer-field model of the [relay](../relay/README.md) picks the field that holds the next address. Eight walks run side by side and cover 256 nodes. The next checkpoint covers the next 256.
4. **Keep going.** A walk whose next line is already cached reads the pointer through the field port. A walk whose next line is on its way waits for it. Far walks have 24 watch slots of their own and wait up to 8,192 cycles for a line.

One row covers 256 nodes with 31 bytes. The table holds eight addresses per row and the walks read the other 248 from memory.

The only learned part in this loop is the pointer-field MLP, which already existed. The gain comes from a small memory and from walking in parallel. No network was added or retrained.

## What changed on the 35 inputs?

| Input | Nodes | Committed cycles | With checkpoints | IPC | Cycles per node before | After |
|---|---:|---:|---:|---:|---:|---:|
| `walk_small` | 24,576 | 19,953,593 | 10,212,276 | 1.95× | 39.9 | 20.4 |
| `walk64` | 65,536 | 141,766,699 | 11,208,748 | 12.65× | 283.5 | 22.4 |
| `walk_test` | 98,304 | 147,873,651 | 11,466,778 | 12.90× | 295.8 | 22.9 |
| `unseen_walk` | 114,688 | 149,767,954 | 11,717,726 | 12.78× | 299.5 | 23.4 |
| `walk128` | 131,072 | 150,935,884 | 14,691,838 | 10.27× | 301.9 | 29.4 |

Cycles are means of five fits for a window of 2,000,000 instructions. A node visit is two retired loads.

* **The long lists now run at the speed of a cached list.** `walk_small` fits in L3 and takes 20.4 cycles per node. The four lists that live in DRAM take 22.4 to 29.4.
* **Almost every line is on time.** C issued 2,447,584 lines per fit on the five lists. 2,443,069 were used and 3,719 arrived late.
* **Memory traffic did not grow.** DRAM bytes on the four long lists fell by 1.2%. The same lines are fetched, earlier and side by side. At most 30 of the 32 L2 MSHRs were in service.
* **The other 30 inputs are untouched.** They hit no checkpoint. All 150 runs have the committed cycle counts. First walks, hash chains, trees, tries, graphs and the regular inputs are among them.

| Input group | Inputs | Committed over Fast | With checkpoints |
|---|---:|---:|---:|
| Repeated list | 5 | +5.26% | +784.28% |
| Every other group | 30 | unchanged | unchanged |
| **All** | **35** | **+29.19%** | **+75.09%** |

## Which numbers matter?

Cycles at fit 811.

| Change | `walk64` | `walk_test` | `unseen_walk` | `walk128` |
|---|---:|---:|---:|---:|
| Main: 512 rows, eight lines, first at 640 | 11,187,498 | 11,432,396 | 11,671,269 | 14,703,249 |
| 256 rows | 12,157,111 | 56,058,367 | 65,693,043 | 77,916,998 |
| 1,024 rows | 11,225,578 | 11,214,719 | 11,295,121 | 13,416,750 |
| Four lines, 64 visits apart | 17,665,670 | 18,063,814 | 18,009,737 | 20,557,986 |
| First line at 448 | 14,127,172 | 14,247,203 | 14,437,708 | 17,042,267 |
| Relay not armed on demand misses | 11,257,058 | 11,399,550 | 11,688,895 | 14,710,794 |

* **Rows set the reach.** A row covers 256 visits, so 256 rows reach 65,536 nodes and 512 rows reach 131,072. A longer list loses the part beyond the reach.
* **Parallel walks matter.** Four walks of 63 hops cover the same 256 nodes and take 1.4 to 1.6 times the cycles of eight walks of 31.
* **The lead matters less.** A first line at 448 instead of 640 takes 16% to 26% more cycles.
* `walk_small` stays between 10.17 and 10.24 million cycles in every row.

## Is the timeline still needed?

| Plan | IPC over Fast | C bytes | Bytes above Fast |
|---|---:|---:|---:|
| Committed | +29.19% | 39,428 | 107,357 |
| With checkpoints | +75.09% | 56,052 | 123,981 |
| With checkpoints, without the timeline | +75.12% | 25,303 | 93,231 |

Without the timeline and its priority rule the hash group loses 0.46%, of which `bucket_test` 0.92%. `cc_kron20` loses 0.46% and `key_new2` 0.38%. `radix_base` gains 0.43%. On the five development inputs the same change cost between 0.01% and 1.39%. The timeline is 30,749 of C's bytes.

The selected plan leaves it out. The IPC is the same within 0.03 points and the plan is 30,750 bytes smaller.

## What does it cost?

| Part | Bytes |
|---|---:|
| 512 checkpoint rows of 246 bits | 15,872 |
| Four rows being recorded | 136 |
| 24 more watches and a far bit in all 32 | 556 |
| Three recent words, last line and tile counter | 32 |
| Far bit and walk flag in 112 job records | 28 |
| **Added to C** | **16,624** |

This is a bit count in the convention of the [relay stage](../relay/methods.md). Nothing was synthesized.

## What does this not show?

* **One program.** The five lists are one list program at five sizes. The geometry was chosen on a sixth size of the same program. The mean over 35 inputs counts them as five inputs.
* **Static lists.** Every list keeps its order between walks. No input changes a list between two walks.
* **No first walk.** A checkpoint needs an earlier walk. The two first-walk inputs did not move.
* **Reach.** Beyond rows times 256 nodes nothing is covered.
* **A's loss on one trie remains.** `radix_base` still loses to C's visit memory and ranker, which this stage did not touch. On the branching group this arm is 9.15% below A without C.
* **Not a new idea, and not a learned one.** Remembering addresses several nodes ahead is jump-pointer prefetching (Roth and Sohi, ISCA 1999). Here the addresses sit in a table beside the cache and one row starts eight walks. No comparison with published designs was run.
