# Can a previous load explain this address soon enough?

The [reader](../../../analysis/transfer_links.py) tests two separate questions. Does a value in the recent retired load stream explain an address that missed in L2? If the value were available at its observed return time, how much lead would remain before the target issued?

Run `python analysis/transfer_links.py` from the study root. It reads the seven `raw/runs/micro_*__o0__nopf` captures individually. The [measurement windows](../../../sim/transfer_inputs.py) have 500,000 warmup and 2 million measured instructions for list, tree, hash, CSR and stride, and 5 million warmup and 20 million measured instructions for SpMV and stencil. Histories begin empty at the measurement boundary. All values and times come from NoPF. No program name or PC selects a matching rule.

## What counts as a match

The reader joins S2 retired load values and S4 timestamps by load ordinal. It attaches demand L2 misses in S6 by instruction sequence number, following [Arm](../../../analysis/np_join.py). Each retired load owns at most one miss in the count. A second load touching the line may have no miss event of its own. The denominator includes every retired load that owns a demand L2 miss, including those with unusable values.

For each scalar target, search the previous eight retired loads, the [frozen history length](../b/architecture.json). Both loads must have captured data and widths of 1, 2, 4 or 8 bytes with no line split. Choose one explanation, direct first and nearest first within each pass.

1. An 8-byte value in the low user address range, from 4 KiB through 2⁴⁷ − 1, lies within 63 bytes of the target virtual address. Keep the signed difference. `pointer_same` and `pointer_other` separate equal and different instruction PCs.
2. Otherwise require two observations with the same producer PC, consumer PC, operand widths and load separation. Compare with the preceding occurrence of the consumer within 16 loads. Producer addresses, producer values and target addresses must each change. Both instances must give exactly the same base between zero and 2⁴⁷ − 1. In [B's transform order](../../../analysis/typed_b.hh), try the raw value (`base`), then value × 2, 4 or 8 (`scaled`), then packed indexing (`packed`). Packed shifts −6, −5 and −3 map a value to the start of a group of 64, 32 or 8 bits expressed in bytes. Arithmetic excludes address wraparound.
3. Leave all remaining targets `unmatched`.

This is a retrospective comparison. It uses the target address to check a match. Two observations can coincide by chance, and the selected producer may differ from the one used in the address calculation. Register dataflow and an online prediction test are needed to establish that connection. Longer chains, varying load separation and non-affine transforms can escape this test.

## Reading the tables

[Window totals](links.csv) include `all`, `matched` and six disjoint categories including `unmatched`. [PC pairs](link_pairs.csv) include every matched pair grouped by kind and both widths, including pairs with zero target misses. Within each window they are ordered by target misses and then load count. The dominant shift and base describe the most frequent joint transform, with `dominant_count` observations. The lag mode is tabulated separately. In a direct match the base is the signed byte difference.

| Fields | Interpretation |
|---|---|
| `loads`, `misses`, `miss_pct` | Targets in this row, target L2 miss owners, and share of **all** L2 miss owners in this window on a 0–100 scale |
| `matched_loads`, `same_pc`, `same_pc_misses` | Matched targets, those whose source shares the target PC, and miss owners among those |
| `regular`, `regular_misses` | Targets whose source ends two equal, nonzero, same-width address steps at its PC, each below 32,767 bytes in magnitude. The second count restricts targets to miss owners. |
| `cross_regular_misses` | Regular-source miss owners with different source and target PCs and at most 1,024 cycles between their commits |
| `source_no_miss_target_misses` | Target owned a miss while its matched producer owned none |
| `shared`, `repeat` | Targets sharing a 64-byte virtual line under one dynamic producer, then only the second and later targets in each such group |
| `sibling_owns_miss` | Target owned no miss while another target under that same producer on the same line owned one |

Only matched targets contribute to fields beyond the first row of this table. Several fields can describe one target. The regular-source test measures whether earlier source locations suggest a place to look for a future value. Live B has finite state, eligibility checks, confidence, scheduling and translation costs. Even a regular source can change direction on the next step.

### Timing

Require both loads to have an observed cache completion after first issue and no later than commit. `timed` counts these pairs. `lead` is target first issue minus producer data return. `service` is target data return minus target first issue. `slack` is their difference for each pair. The three `_p50` columns are separate medians in core cycles. Empty medians have no observations. Columns prefixed `miss_` repeat these measurements for target miss owners.

| Count | What the observed timing permits |
|---|---|
| `value_late` | Producer data arrived at or after target issue |
| `short` | Positive lead, at most one observed target service interval |
| `fits` | More than one observed target service interval of lead |

These three counts sum to `timed`. The comparison assumes an immediate launch at value return. A real request would pay decision and issue delays. Demand service can include queueing and merged misses and can differ from prefetch service. A partially late request can still reduce waiting. These counts cannot establish timely coverage, retirement savings or IPC.

## Checks against the programs

- In the [list](../../../workloads/micro/list.c), look for a pointer explaining both the next node's key at byte 0 and its next field at byte 16. Check the pairs even if only the key owns a miss. Two target loads can require one line.
- In the [tree](../../../workloads/micro/tree.c), the key comparison selects a child. Seeing both child offsets across visits does not imply that fetching both children on every visit would help. Some probes also read a key separately to construct the search input.
- In [SpMV](../../../workloads/micro/spmv.c), check for a 4-byte column index followed by an 8-byte element at a stable base with shift 3. Compare its source regularity and timing with list and tree. A regular index stream could let B start the producer early even if waiting for the demand index leaves little lead.
