# What can A recover from earlier paths?

A repeated list needs a way to remember a distant line. A search tree needs a way to distinguish two searches at the same node. These traces show the difference even before training a network.

![Path reuse, timing and sensitivity to record age](context.png)

## How much ambiguity is there?

The [development sweep](geometry.csv) chose offsets +2, +3, +4 and +5 visits. For each L1 miss trigger, retrieve up to eight earlier paths with the same 16-bit PC tag and virtual 64-byte line. The table counts **unique residual loads** whose exact line occurs at the matching offset with enough time for service plus 21 cycles. The latest path can be used causally. The oracle may choose a different earlier path for each slot after seeing the answer. The last column discards records older than 65,536 retired loads.

| Evaluation input | Residual loads | Latest | Oracle of 2 | Oracle of 4 | Oracle of 8 | Oracle of 8 with age limit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeated list `unseen_walk` | 497,455 | 380,423 | 380,423 | 380,423 | 380,423 | 0 |
| First traversal `cold_test` | 499,965 | 0 | 0 | 0 | 0 | 0 |
| Deeper hash `bucket_test` | 154,651 | 50,556 | 56,120 | 57,556 | 58,696 | 23,691 |
| Hash `hash` | 95,446 | 559 | 589 | 591 | 591 | 221 |
| Search tree `unseen_tree` | 62,916 | 7,723 | 10,531 | 12,617 | 13,883 | 2,237 |
| 2-way trie `key_new2` | 48,101 | 2,434 | 3,913 | 5,434 | 6,577 | 2,943 |
| 4-way trie `radix4` | 72,964 | 1,110 | 2,086 | 3,714 | 5,770 | 1,855 |
| Double index `index2` | 377,696 | 1 | 1 | 3 | 3 | 0 |

- **Repeated traversal.** All 385,299 usable histories on `unseen_walk` had the right line in every slot, including the 270,611 triggers with multiple records. Every newest record was older than 65,536 loads. A 262,144-load age limit restores the full 380,423. A short sequence encoder could learn when to issue if a separate table retains the address. It has no alternative route to choose here. On a first traversal the table has no record.
- **Branching.** In `unseen_tree`, 46,161 of the 60,837 hits had competing routes. Perfect selection could reach 6,160 more loads than the latest path alone. On `radix4` the gap is 4,660. These differences motivate a query signal. They do not tell us how to infer a branch outcome from the predecessors.
- **Indirect access.** On `index2`, 473,672 triggers had a historical key. Even the oracle matched only 30 of their 1,894,688 slots. Only 15 distinct residual loads matched and three passed timing. A repeated source that supplies a different index on each visit can have very low destination reuse. This supports keeping B's data-dependent address generation.
- **Distance.** Moving the four slots to +4, +6, +8 and +10 increases the latest-path count on `unseen_walk` from 380,423 to 383,329. The same change drops the count on `bucket_test` from 50,556 to 29,531 and on `radix4` from 1,110 to 22. A single fixed distance trades lead time against path divergence.

## Does predecessor order help?

For a matched comparison, read the four most recently retired visit PCs available strictly before the trigger. Choose the newest of the same eight paths with a matching four-PC prefix, falling back to the latest path. One selector uses the sequence. Another sorts the same tags, preserving multiplicity and removing order. Both see the same destinations and receive the same timing budget.

The first two selectors store the predecessors of an old source in retirement order. The next two store the context available at the old source's own L1 miss callback. The latter also restricts context matches to records with that callback. All four selectors can fall back to the same latest path. This control matters because out-of-order execution changes which predecessors have retired when a miss arrives.

| Input | Latest | Ordered | Bag | Callback ordered | Callback bag |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development hash `bucket_train` | 74,567 | 74,933 | 74,994 | 75,291 | 75,329 |
| Development tree `branch_train` | 6,979 | 6,979 | 6,979 | 7,030 | 7,030 |
| Deeper hash `bucket_test` | 50,556 | 50,924 | 51,010 | 51,209 | 51,307 |
| Hash `hash` | 559 | 551 | 557 | 555 | 555 |
| Search tree `unseen_tree` | 7,723 | 7,723 | 7,723 | 7,776 | 7,776 |
| 2-way trie `key_new2` | 2,434 | 2,434 | 2,434 | 2,440 | 2,440 |
| 4-way trie `radix4` | 1,110 | 1,110 | 1,110 | 1,222 | 1,222 |

In the deeper hash, the callback bag gained 1,779 loads and lost 1,028 against the latest path. On the 4-way trie it gained 342 and lost 230. Matching order adds no net advantage over the bag in these examples. Matching the exact four preceding PC and line pairs also gives the same reach as the latest path on these evaluation inputs. The experiment tests exact equality on a short prefix. A learned encoder can use softer correlations, and a query-aware path can see information missing from this prefix.

## How much time can a scorer spend?

Hold the historical candidates and perfect selection fixed. Charge the first-slot delay of the [selected encoders](selected.csv), including four cycles of overhead. The following three columns are upper bounds within this exact-offset experiment. All slots receive the same delay so that only inference time varies. They say nothing about a network's ability to choose the right path.

| Input | 17 cycles, MLP timing | 37 cycles, self-attention timing | 104 cycles, cross-attention timing |
| --- | ---: | ---: | ---: |
| Repeated list | 381,065 | 380,291 | 379,927 |
| Deeper hash | 62,186 | 58,342 | 49,623 |
| Search tree | 13,895 | 12,869 | 8,274 |
| 4-way trie | 5,874 | 4,853 | 3,456 |

The 87-cycle increase costs only 1,138 feasible list loads. It costs 5,621 on the search tree, about 40% of the shorter-delay ceiling. That makes inference delay particularly important on the same workloads where additional route choices appear valuable.

## Measurement boundaries

- The [trace builder](../../../analysis/temporal_inputs.py) joins load ordinals across NoPF, Fast and Fast+B. A residual load missed in the NoPF reference, was late or missed with Fast and was still untimely with Fast+B at seed 811. This denominator includes loads that the previous A might already reach. These counts cannot be added to live A results.
- Each visit starts at the first retired load to a new virtual line after collapsing adjacent equal lines. Include the first load of a visit if it has a recorded L1 miss callback and all four subsequent offsets fit inside the trace. Grouping visits and matching outcomes are offline operations. An old record needs a predecessor and publishes strictly after the last target's retirement cycle plus three. No future visit or outcome is used to select a context. A record's age counts loads retired after its last target and before the new callback.
- `published` counts triggers with history. `old` counts those whose newest record exceeds 65,536 loads. `multiple` counts triggers with at least two records. `different` requires at least one disagreement across their four lines. `exact_latest` and `exact_any8` count matching **slots** out of four per trigger with history. `residual_exact` counts distinct residual targets among those oracle matches, before timing.
- For timing credit, the target must be the first subsequent issue to its line within 4,096 cycles, differ from the source line, and leave time for the positive measured Fast service plus the tested delay. Each target earns at most one credit per method. `any8_free` uses zero added delay. `any8_short`, `any8_medium` and `any8_long` keep ages up to 4,096, 65,536 and 262,144 loads respectively at the common 21-cycle budget.
- The selectors use the last PC (`pc`), last line (`line`), four PC tags (`order`, `bag`), or four PC and line pairs (`path`, `set`). The two unordered controls retain multiplicity. `_switch` counts triggers choosing an older record. `_gain` and `_loss` count unique feasible loads gained and lost relative to the latest path.
- The diagnostic covers whole traces with ideal per-key storage and parallel reads. It excludes collisions, queue contention, translation, the old hop scorer and live feedback. It bounds exact-offset selection from these stored records only. A line used at another offset may still help in gem5. At 48 virtual address bits, eight uncompressed four-line paths alone cost 168 bytes per key, or 84 KiB for 512 keys before tags and metadata. The oracle is an explanatory reference.

Run `python -B analysis/tline_context.py` after creating the temporal traces, [geometry selection](geometry.csv) and [encoder selection](selected.csv). [All measurements](context.csv) include the five development inputs and 21 other inputs at each of five layouts. The original development tree is flagged separately.
