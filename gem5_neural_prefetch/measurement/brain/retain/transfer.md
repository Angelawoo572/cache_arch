# When a past path helps and when a new key changes it

[Main results](README.md) · [Proposed design](proposal.png) · [Runs](transfer_live.csv) · [Paired means and spread](transfer_effects.csv) · [Per-level counts](transfer_levels.csv)

## What the processor actually ran

![Speedup, incremental A and two levels of indexing](transfer.png)

The [index program](../../../workloads/micro/multilevel.c) uses one or two levels of indirection and produces the same checksum in both cases. In the [four-way trie](../../../workloads/micro/trie.c) the first demand to a node reads a route at byte 32 or byte 0. Both layouts use the same keys, physical order of nodes within the array, query count, step count and checksum. These controlled programs expose the returned values in gem5. Each IPC comparison stays within one executable and one measured instruction window.

We reused the fitted models and unchanged B from the [main study](methods.md). There were 100 new five-fit measurements across the four controlled inputs, plus Fast and NoPF references. Ten additional runs put GNN and LSTM on the new binary tree. The other binary tree entries use the main experiment. The tables include one Fast and 25 paired model rows per input. NoPF supplies the miss cohort.

| Program | Fast+B vs Fast | Add GRU | Add cross-attention | Add GNN | Add LSTM |
|---|---:|---:|---:|---:|---:|
| X[I[i]] | +30.916% | 0 | 0 | 0 | 0 |
| X[J[I[i]]] | +32.241% | 0 | 0 | 0 | 0 |
| Binary tree, 393,216 nodes | +1.650% | +0.498% | +0.489% | +0.524% | +0.497% |
| Trie, route at byte 32 | −0.177% | 0 | 0 | 0 | 0 |
| Trie, route at byte 0 | −0.159% | −0.119% | −0.116% | −0.114% | −0.097% |

The four right columns measure the additional IPC change over Fast+B for the same fit. The GNN passes messages along a previously saved chain. The LSTM scans up to four candidate hops. Both start fresh on each hit. Neither receives the search key. On the new binary tree the GNN's 0.524% gain is close to the independent MLP's 0.519% in the main study. They need 33 and 23 cycles respectively for a four-hop handoff.

**Two index levels.** The [PC breakdown](transfer_pc.csv) verifies the base plus scaled producer value for every complete pair. Fast+B increased timely loads at J from 136 to 187,178 and at X from 142 to 82,703. X still accounts for 11.26 million of 11.70 million observed ROB-head pending cycles. These are pending times under each execution. The temporal table saw zero hits. Changing the hop network had no effect on either index program.

**Trie layout.** With route at byte 32 the returned pointer names the node base, while the next demand names base + 32. No exact link survives. Moving the route to byte 0 recovers 72,931 of 72,957 residual transitions as exact links and about 4,440 live path hits per fit. IPC falls slightly and DRAM bytes per instruction rise by 1.02–1.09% when adding A to Fast+B. Even perfect recognition of a past link leaves the new query's branch unresolved.

## What can a different predictor know?

![History capacity at the parent miss](forks.png)

The following diagnostics use complete Fast recordings with residuals defined by NoPF, Fast and Fast+B. They have **no measured IPC**. They use benchmark semantics to quantify specific opportunities. The live predictors above have no access to those semantics.

* [Observed edges](forks.csv) group consecutive demands on a cache line into a visit. On the byte-32 trie, 72,938 of 72,964 residual visits have a line match. Of the 37,478 with a previous departure from this parent, only 5,539 (14.8%) take the same child. A line match is evidence of a possible link. Coincidental matches are possible.
* **At the parent miss**, give the predictor the current key, correct field and layout. The right field's previously retired value and key are available 18,204 times. With unbounded history, 9,513 of those reads could finish in time at zero extra cost and 4,160 after a 49-cycle handoff. Fully associative histories updated at retirement with four child slots per parent reach zero at 64 through 1,024 parents, 241 at 4,096 and 3,445 at 16,384. The tested A has its own smaller path representation and replacement policy.
* **At key return**, [direct jumps](prefix.csv) use a direct-mapped table of observed key prefixes and line addresses. A destination becomes visible five cycles after retirement. Each trial devotes all rows to one depth and issues at most one direct lookup per query. At 256 rows, depth 4 gets 24,038 matches among 24,295 complete queries. Almost all of those nodes are already accessible to the CPU in time. The best single depth at 49 cycles, depth 6, reaches just five residual demands. Longer prefixes identify more nodes than this table can hold.

## Starting before the current query

![Root and saved prefix at equal lead](walk.png)

An early read of the next key and a remembered starting node solve different problems. In this benchmark the keys reside at consecutive addresses. Their **values** are irregular. Predict the next key address, wait for its contents, then use those contents to select a field at each returned node. The [timing study](walk_headroom.csv) varies table size, prefix depth, handoff delay, lookahead and continuation length. It gives the correct route and termination at every node. With 256 rows, depth 4, four queries of lookahead and a 49-cycle handoff, the direct jump reaches 120 timely visits. Allowing two, four or eight more edges raises this to 13,314, 46,394 and 70,360. Query counts at the edges of the recording vary with lookahead.

The [matched comparison](walk_root.csv) uses the same 24,277 queries and 72,891 residual node visits across all leads. Start from a single known root or from depth 4, where the 256 possible prefixes fit exactly into 256 rows. Both pay the same first handoff and can follow the full remaining path. A prefix miss skips the query. These are explanatory cases from a sweep, with no deployed choice of depth or lead.

| Key lookahead | Timely from root | Timely from depth 4 | Root node reads | Depth 4 node reads |
|---:|---:|---:|---:|---:|
| 0 | 12,389 | 14,188 | 246,767 | 148,178 |
| 1 | 36,218 | 39,018 | 246,767 | 148,172 |
| 2 | 54,185 | 55,210 | 246,767 | 148,166 |
| 4 | 70,373 | 70,355 | 246,767 | 148,166 |
| 8 | 72,785 | 71,985 | 246,523 | 148,037 |
| 16 | 72,876 | 72,042 | 246,707 | 148,093 |

At four queries of lead, the remembered start saves 98,601 modeled node reads (40.0%) and reaches 18 fewer timely visits. The byte-0 layout also has 148,166 reads and reaches 70,372 visits from depth 4. With no lookahead, charging another 49 cycles at every branch cuts depth-4 reach from 14,188 to 7,602. Four queries of lead soften the same loss to 70,355 versus 68,368. A future design should separate the time spent planning from the time spent waiting at each edge.

**Limits.** Query boundaries, regular key accesses, branch choice and termination come from the recorded program. The stream is verified in retirement order. A positive lead pays one ideal key read per query, five cycles of preparation and the recorded service. A node read includes the recorded Fast service, even for a cache hit. Eight walks may proceed at once with nodes issued at least four cycles apart. Each next pointer needs the previous node's return plus seven cycles. This model omits contention with other prefetchers, cache eviction, duplicate suppression, wrong branches and translation misses. The count of reads includes cache hits and cannot be converted directly into DRAM traffic. A live system could see quite different service times. Changing the start time does not measure cycles saved on a processor.

## A proposed experiment for branching paths

![Current chain and proposed branching search](proposal.png)

1. **Find a trigger and keep useful paths.** At retirement, match a returned word to a subsequent node line and learn a stable field offset. Track the difference between node base and first demand. Test candidate earlier loads for repeated association with branch choices. For a repeating chain keep high-value jump offsets. At forks preserve a verified common prefix or the root, with confidence and age. Charge all candidates against the same storage budget. For example, 256 key-prefix records with eight prefix bits, a valid bit and a 42-bit line need 1,632 bytes before tags, confidence or ports.
2. **Let Gate A choose when to start.** Compare the current miss trigger with earlier verified key-stream events. Inputs can include observed interval, service, path stability, past late or unused requests, available issue slots and translation pressure. Score skip and several lead choices. A predicted future key address requires observed stride evidence. Only a returned value may supply the key. A single first-time chain without an earlier address source can only follow returned values.
3. **Use attention where a decision exists.** The existing cross-attention scores hops on one past chain. The proposed query encodes the current key, recent branch outcomes and depth. Each key vector represents one previously seen field with its offset, stability and observed relation to key bits. The value identifies that field. A masked score selects a real field or stop. The child address comes from a word in the returned node. A stable one-edge chain can skip branch selection. Compare a learned selector with directly executing a discovered bit extraction when the key mapping is simple. A comparison tree also needs the node's comparison operand.
4. **Train on the missing service.** Learn the chosen field from a verified next visit. For each launch and continuation, label marginal timely coverage of residual Fast+B loads after service and inference. Avoid double credit when two launches reach the same load. Count wrong, duplicate and unused requests separately. Update only observed links, branch confidence and timing after publication. Keep model weights fixed. Use early windows for the memory split, lead, width and cutoff sweep. Test unseen keys, layouts and programs in gem5 with the same B and shared issue constraints. The completed experiments do not establish a learned critical path.

## Reproduce after the main experiment

Use the environment and live models described in [methods](methods.md). Original recordings use the archived images below. A fresh build from current sources may use a common GEM5_BIN for all cases.

```bash
source sim/env.sh
export PYTHONPATH="$PWD/analysis:$PWD/sim"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NP_LOG_ROB=1 NP_LOG_OUTCOMES=1
export MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl"
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/wide.opt" RETAIN_ORIGINAL_BIN="$CACHE_ROOT/.runtime/brain/retain.opt"
export RETAIN_EXTRA_BIN="$GEM5_BIN"
flags="-O2 -march=x86-64 -mtune=generic -fno-tree-vectorize -Wall -Wextra"
for b in multilevel trie
do
    /usr/bin/gcc $flags workloads/micro/$b.c -o raw/workloads/micro/$b
done
/usr/bin/gcc $flags -DTRIE_ROUTE_FIRST workloads/micro/trie.c -o raw/workloads/micro/trie_base
python -B sim/retain_transfer.py capture
python -B sim/retain_transfer.py test --jobs 10
python -B sim/retain_transfer.py test --names unseen_tree --arms gnn lstm --jobs 10
python -B analysis/retain_transfer_results.py
python -B analysis/retain_transfer_plot.py
python -B analysis/retain_forks.py
python -B analysis/retain_fork_plot.py
python -B analysis/retain_prefix.py
python -B analysis/retain_walk.py
python -B analysis/retain_walk.py --root
python -B analysis/retain_walk_plot.py
```
