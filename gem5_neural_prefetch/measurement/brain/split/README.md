# Which path does which job?

[Architecture](architecture.png) · [Four arms by input group](paths.png) · [Effects by group](effects.csv) · [Effects by input](window_effects.csv) · [Every run](live.csv) · [Byte ledger](hardware.csv) · [Regression against the committed runs](regression.csv) · [Methods and commands](methods.md)

**The earlier path A held two mechanisms with different inputs. Apart, the tree path carries almost all of the gain and the chase path holds the largest share of the storage.** The tree path, now A, follows a key down a trie or a search tree. Added to Fast, the Indicator and B, it raised geometric mean IPC by **15.19%** on 35 inputs. The chase path, now C, replays a traversal it has seen before. It raised IPC by **0.65%**. Both together are the committed system at **29.19% over Fast**. A without C reaches **29.73%**.

The split changes no weight, table or threshold. All 175 runs with both paths repeat the [committed runs](../timeline/priority_live.csv) in cycles, ROB wait, DRAM bytes and learned issue counts. B, Gate B and the Indicator are untouched.

![IPC over Fast for the four arms, and who fetched the useful learned lines](paths.png)

## What was split?

![Tree path A, chase path C and the parts they share](architecture.png)

| | A, tree path | C, chase path |
|---|---|---|
| Starts from | A stream of future keys, or a retired comparison of a key with a pivot | An L1 miss on a line that an earlier traversal recorded |
| First visit | Can act. The key selects the child. | Cannot act. It needs a remembered line. |
| Mechanisms | Key walk from the root. Comparison walk through a subtree directory. | Visit memory with a ranker. Relay through returned pointers. Timeline of later visits. |
| Storage above Fast | 34,928 B | 39,428 B |

The source follows the same line. [`tree_path.hh`](../../../sim/np_ext/tree_path.hh) is A and [`chase_path.hh`](../../../sim/np_ext/chase_path.hh) is C. [`brain_path.hh`](../../../sim/np_ext/brain_path.hh) keeps the Indicator, B, feedback, the 32-MAC unit, the decision queue and the issuer. Each request carries an owner tag that reaches counters only. One rule joins the two paths. When four key walks are live, a timeline hit skips its inference.

Each arm below is the selected plan with whole lines removed. `neither` is Fast, the Indicator and B.

## What does each path add on its own?

| Input group | Inputs | Neither | A only | C only | A and C | A alone | C alone |
|---|---:|---:|---:|---:|---:|---:|---:|
| Branching | 4 | −0.14 | +237.67 | −0.15 | +206.79 | +238.14 | −0.01 |
| Search tree | 4 | +1.54 | +3.56 | +2.12 | +4.09 | +1.99 | +0.57 |
| Repeated list | 5 | +1.25 | +1.25 | +5.26 | +5.26 | 0 | +3.96 |
| First walk | 2 | −0.01 | −0.01 | +0.01 | +0.01 | 0 | +0.01 |
| Hash | 2 | −0.51 | −0.51 | +0.36 | +0.36 | 0 | +0.88 |
| Index and CSR | 3 | +34.18 | +34.31 | +34.04 | +34.10 | +0.10 | −0.10 |
| Graph | 8 | +44.57 | +44.49 | +44.48 | +44.65 | −0.06 | −0.07 |
| SpMV, stencil, regular | 7 | — | — | — | — | within 0.04 | within 0.06 |
| **All** | **35** | **+12.62** | **+29.73** | **+13.35** | **+29.19** | **+15.19** | **+0.65** |

The first four number columns are IPC over Fast in percent. The last two compare a path's arm with `neither`. Each entry is a geometric mean over inputs and the five fits.

* **A owns the branching inputs.** On two tries and two radix layouts A alone reached 3.38× the IPC of `neither`. It issued 276,334 lines per fit and 263,591 of them were used. C issued 2,172 lines there and 229 were used.
* **C owns the repeated lists.** The five lists gained 6.68%, 4.74%, 3.26%, 2.75% and 2.40%, from the smallest to the largest. A never issued a line on them. Timely coverage of NoPF misses rose from 1.73% to 6.32%. C issued 203,693 lines per fit. 117,718 were used and 85,974 arrived late.
* **A first traversal gets nothing from either.** On the two first walks C issued 4,485 lines per fit and every one was late.
* **Hash chains belong to C.** The bucket test gained 1.73% and the smaller hash 0.04%.
* **Search trees use both.** A added 1.99% and C added 0.57%. Together they added 2.51%, so the two effects nearly sum.
* **B's inputs do not need either path.** Index, CSR, graph and SpMV moved by at most 0.10% in either direction per group. Stencil and the five regular inputs did not move at all.

## Do the paths disturb each other?

On 34 inputs the answer is no beyond noise. On one it is yes.

| Input | A alone | A with C beside it | Cost of C to A |
|---|---:|---:|---:|
| `radix_base` | +163.2% | +79.5% | −31.84% |
| `key_new4` | +306.7% | +305.9% | −0.18% |
| `radix4` | +163.8% | +163.3% | −0.23% |
| `key_new2` | +363.0% | +364.5% | +0.38% |

On `radix_base` the timeline matched 15,485 times per fit. The priority rule deferred 14,433 of those matches. The rest, together with the visit memory and the relay, still took 10.41 MACs per load from the shared unit. Failed MAC reservations rose from 360 to 29,195 per fit. A's key walker found the unit busy 6,115 times instead of 359. A sent 71,744 lines instead of 87,051. C sent 368 lines and 13 were used.

Over all 35 inputs C beside A costs **0.42%**. That one input accounts for it. The interaction term of the [group table](effects.csv) is −9.14% on the branching group and within 0.19 percentage points on every other group.

## What does each path cost?

| Part | Bytes above Fast | Share |
|---|---:|---:|
| A: key stream, level table and key walks | 7,834 | |
| A: comparison walks and subtree directory | 27,094 | |
| **A total** | **34,928** | 32.5% |
| C: visit memory, rank, relay and memo | 8,679 | |
| C: timeline table and encoder | 30,749 | |
| **C total** | **39,428** | 36.7% |
| Walk priority threshold | 1 | |
| B, Indicator and shared parts | 33,000 | 30.7% |
| **All** | **107,357** | 100% |

Averaged over the 35 inputs A used 0.59 MACs per retired load and C used 0.48. On the inputs each path owns the load is far higher. A used 30.72 on the branching group. C used 8.16 on the search trees and 6.82 on the hash inputs.

## What follows for C?

C holds 36.7% of the storage above Fast and adds 0.65% IPC. Where it works, on repeated lists, 42% of its lines arrive late and it reaches 6.32% of the misses. On one trie it takes a third of A's speed. The timeline is 30,749 of C's 39,428 bytes.

The split makes this visible and makes it safe to change. C can now be redesigned, measured and removed without touching A or B. The next stage does that for the pointer walk.
