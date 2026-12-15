# Shared producer indicator

The frozen 21 → 4 → 2 MLP scores B when a committed producer has an eligible learned edge. The existing commit, producer and fill events keep their original scores. The B query reads the same delayed state before the range decision. Discovery still learns from observed loads whether or not the gate admits a plan.

## Where filtering works

The original utility ≥ 1 and risk ≥ 32 thresholds keep almost all logging-policy matches. Most filtering comes from PageRank. For pure attention, removing PageRank raises admission from **79.27% to 98.21%** on the later windows. Outside PageRank the utility AP of 0.0610 falls below the 0.0649 positive rate. The frozen indicator provides little evidence for ranking B opportunities within BFS and CC.

| Discovery stream | Risk AP | Utility AP | Utility base | Admitted | Match recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Attention, development | 0.9515 | 0.3876 | 0.2166 | 81.90% | 98.45% |
| Attention, later | 0.8307 | 0.0604 | 0.0522 | 79.27% | 97.91% |
| Attention, later excluding PageRank | 0.8353 | 0.0610 | 0.0649 | 98.21% | 98.43% |
| Attention with memory, later | 0.8233 | 0.0590 | 0.0511 | 79.70% | 98.02% |
| Attention, omitted algorithm | 0.8330 | 0.0587 | 0.0501 | 79.39% | 97.83% |
| Minimum baseline, later | 0.8294 | 0.0606 | 0.0474 | 70.97% | 97.78% |

The [summary](ranking_summary.csv) reports mean and sample SD over five discovery seeds. Minimum is deterministic. The [individual runs](ranking.csv) leave undefined AP and recall blank. Omissions apply to discovery only. All runs reuse the original indicator weights.

**Diagnostic labels.** Risk means a gap at the chosen consumer in the next 1,024 cycles. Utility uses the fixed logging policy in [plan_targets.py](../../../analysis/plan_targets.py). Its early-selected distance is eight producer strides. A matching child fragment must still meet its service deadline after the estimated root service and fixed logging latency. We count entire observation horizons only. These labels omit live contention, duplicate elimination and changes in issue order. Match recall counts eligible proposals, including multiple proposals for one demand. Use the joint replay for end-to-end gains and losses.

## Online inputs and checks

[The C++ header](../../../analysis/b_indicator.hh) accepts the original integer weights and manifest smoothing and delay parameters. Call `commit` once per retired load. At a B trigger, call `producer` with the same cycle, learned consumer PC, producer virtual address, load width and actual producer service in cycles. This uses the producer tap at commit time. The learned edge supplies a single active relation. Current-gap stays zero on producer taps. The table supplies only history published strictly before this cycle. No guessed child address, future memory response or label enters the scorer. The two bytes are utility then risk in exact [edge order](parity.csv).

With B reads interleaved, all 124,550,810 original score pairs matched byte for byte across 16 windows. The standalone scorer reproduced 92,796,399 commits and 9,207,450 dropped FIFO updates. We exported 104,941,215 B scores across 296 streams. The [synthetic test](../../../analysis/test_b_indicator.cc) compares 50,000 mixed taps against the original runtime and checks that same-cycle commits leave producer scores unchanged.

Run from `gem5_neural_prefetch` on Sacramento after preparing the discovery and frozen streams.

```bash
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nice -n 12 python analysis/test_b_indicator.py
nice -n 12 python analysis/b_indicator_run.py --jobs 5
nice -n 12 python analysis/b_indicator_quality.py --jobs 4
```
