# Does a commit expose a graph?

**The stored C input has at most one previous return, with no list of neighboring producers.** It also contains the active transform count and the first transform's form. Multiple transforms can share a producer. Counting them does not recover an adjacency list.

[Per-window observations](graph_inputs.csv) · [Paired ablations](graph_ablation.csv) · [Individual fits](graph_fits.csv) · [Reproduction](../../analysis/graph_inputs.py)

## How often is a previous return visible?

The first linked producer return in a cycle wins the write port. Its consumer tag becomes readable one cycle later. A later return to the same table slot can replace it. We reconstructed this behavior from recorded P events and checked tag validity, age code and low byte against every admitted C record. The ordinary model receives a low byte, significant-bit count, clipped byte change, age code and validity bit. The full producer PC and returned value below are retrospective checks.

| C observations | Rows | Previous return present | Multiple active transforms | Return from the named pointer load |
|---|---:|---:|---:|---:|
| Early training prefix | 2,803,564 | 47.64% | 15.86% | — |
| Early validation suffix | 974,701 | 64.84% | 13.93% | — |
| Later windows | 4,055,672 | 74.29% | 10.08% | — |
| Later BFS at `0x4042be` | 352,626 | 0% | 0% | 0% |
| Later CC at `0x4047cb` | 370,301 | 99.99% | 88.03% | 12.07% |

For BFS, the [pointer audit](oracle_pointers.csv) links the consumer to producer `0x4042b4`. None of the admitted consumer commits in either phase has even one active detector relation. For CC, 44,691 later C events retain a return from `0x4047ac`. Adding four to its recorded value reproduces the **current** load address in 43,641 cases (11.79% of those 370,301 commits). This check cannot establish whether the address was available early enough for prefetching. A matching tag can refer to a different dynamic instance or an expired relation.

The CSV reports exact elapsed cycles for valid returns before the logarithmic encoding used by the predictor. It counts distinct retained producer PCs over each group separately from the number of concurrent transform candidates. The early split matches the earlier address study's 1,024-cycle exclusion at the training boundary, with complete validation horizons. The later counts include the full windows.

## Does the latest return help a scalar model?

We repeated the [original address screen](../address/screen_seeds.csv) at hidden width four, ten epochs, learning rate 0.006 and INT8 weights. The full and no-relation fits reproduced the original validation metrics across five seeds. A third fit zeroed only the five previous-return fields throughout training and evaluation. It preserves the first transform's form, the transform count, all other fields, the original dimensions and the same initialization.

| Output vocabulary | Early validation, full minus masked return | Later, full minus masked return |
|---|---:|---:|
| Eight frequent offsets | +0.097 ± 0.153 pp | −0.062 ± 0.123 pp |
| All 128 offsets | +0.201 ± 0.202 pp | −0.104 ± 0.422 pp |

Each number is the mean paired difference in normalized top-choice credit ± one standard deviation over five seeds. Credit is measured on sampled positive commits relative to the best single option there. It does not represent additional whole loads, IPC or issuer utilization. The latest-return features have no consistent advantage across phases.

To test a graph model, expose explicit producer and consumer identities, multiple timestamped edges, their live transforms and the available value for each edge. The underlying load stream can support new causal extraction. The current scalar snapshot discards those alternatives. No graph network was trained from the single retained record.

Reproduce on Sacramento from the study directory after generating the frozen C histories and the pointer audit.

~~~sh
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python analysis/graph_inputs.py --jobs 5
~~~
