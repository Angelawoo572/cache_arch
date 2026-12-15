# How much can one address per commit recover?

**The eight learned offsets recover 110,607 extra whole loads with a single line per commit and retrospective earliest-deadline selection.** The full 128-offset vocabulary recovers 279,649. A global assignment can do slightly better. The dominant losses are in address selection and vocabulary, with a smaller loss from width.

[Per load instruction](oracle_pc.csv) · [Per instruction and window](oracle_windows.csv) · [Pointer value checks](oracle_pointers.csv) · [Assignment implementation](../../analysis/offset_oracle.py) · [Original fixed-slot replay](../address/README.md)

These figures isolate the original saved slots, observed service and seed 811. Producer returns and conventional fills keep their original choices. Their fragment masks are credited first. All gains below are relative to the old commit rule plus those same P/F choices, which together reached 749,118 of 7,036,964 later gaps. Address choices do not change any handoff times in this diagnostic.

| Eligible distances | Greedy, one line | Optimal, one line | Unlimited union | Optimum / union |
|---|---:|---:|---:|---:|
| Eight learned offsets | +110,607 | +110,836 | +118,079 | 93.87% |
| All signed offsets ±1 through ±64 | +279,649 | +279,741 | +288,880 | 96.84% |

The greedy procedure visits slots in time order and picks the still-missing fragment with the earliest service deadline. Ties use fragment ID. The optimum uses a bipartite graph between events and whole demands. A fixed-slot event can supply at most one missing line. We discard a demand if any needed fragment has no candidate, after crediting P/F. Components with at most one remaining missing fragment per demand use maximum-cardinality matching. Components touching a two-fragment demand use a binary program. Every chosen whole demand must have exactly one assigned edge for each remaining fragment. Every event may own at most one assigned edge. All such problems solved to a zero optimality gap. The verifier checks that each event and signed offset name at most one eligible fragment. Both procedures see future targets and ignore the online recent-proposal filter.

## Which dynamic loads account for the neural result?

The original fixed-slot neural run gained 25,716 loads and lost 72, a net gain of 25,644. The three largest static instruction contributions are shown below. All PCs are scoped to their own binary.

| Program | Consumer PC | Gained | Lost | Net | Net share | Optimal net, eight | Optimal net, 128 |
|---|---|---:|---:|---:|---:|---:|---:|
| BFS BUStep | `0x4042be` | 20,050 | 31 | 20,019 | 78.07% | 91,695 | 195,677 |
| CC Afforest | `0x4047cb` | 4,259 | 0 | 4,259 | 16.61% | 15,075 | 34,927 |
| CC | `0x4047f8` | 813 | 4 | 809 | 3.15% | 933 | 1,216 |

The first two instructions supply 24,278 net gains (94.67%). Under either one-line oracle the four BFS/CC windows together supply 235,153 net loads at width 128. The two named PCs account for 230,604 of them. Each direct candidate links only to the same load PC, so these instruction counts do not compete across PCs.

## What does each producer actually supply?

The binary instruction checks below are retrospective probes. The predictor uses no instruction constants from this analysis.

* **BFS.** In `BUStep`, `0x4042b4` reads the incoming adjacency start pointer into RSI. After a nonempty-range test, `0x4042be` loads the first 32-bit neighbor from RSI. All 425,496 measured consumer instances across both later windows use exactly the value returned by the latest preceding dynamic instance of that producer in commit order. Other loop iterations use a different static load.
* **CC.** In `Afforest`, `0x4047ac` reads the outgoing adjacency start pointer into RCX. The following code computes degree from the end pointer, clamps the sampling round to that degree and forms the address at `0x4047c2`. The consumer at `0x4047cb` reads from RAX. All 441,316 instances in these two later windows use **the earlier value plus four bytes**. A real implementation needs the correct round or a learned offset. Other phases may use a different round.

| Window | Consumer executions | Median producer return to consumer issue |
|---|---:|---:|
| BFS kron | 97,383 | 10.996 cycles |
| BFS urand | 328,113 | 0.996 cycles |
| CC kron | 285,733 | 15.996 cycles |
| CC urand | 155,583 | 6.996 cycles |

Lead uses the original gem5 ticks for the consumer issue minus the producer issue and service, divided by the CPU period. This is generally a very short interval. Fetching the appropriate pointer-array line earlier could create more lead. Whether that helps after root traffic and resource competition requires a separate experiment.

## Reproduction on Sacramento

Run after the original address replay and the frozen gate checks. The symbol probes use the measured GAP binaries. The pointer audit records their SHA-256 hashes. For the source-level interpretation see `src/bfs.cc` around line 53, `src/cc.cc` around line 109 and `src/graph.h` around line 115 in the local GAP checkout.

~~~sh
cd /home/qianruw/cache/gem5_neural_prefetch
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python analysis/offset_oracle.py --jobs 4
python -m unittest discover -s analysis -p 'test_offset_oracle.py'
objdump -d -C --no-show-raw-insn ../external/gapbs/bfs | grep -B 12 -A 8 '4042be:'
objdump -d -C --no-show-raw-insn ../external/gapbs/cc | grep -B 12 -A 8 '4047cb:'
~~~
