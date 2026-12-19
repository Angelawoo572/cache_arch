# Separating the tree path from the chase path

[Results](README.md) · [Architecture](architecture.png) · [Plans](plans.csv) · [Regression](regression.csv) · [Byte ledger](hardware.csv)

**Status.** The code of the split is commit `fb1f349`. The 700 gem5 runs were made with it on Tacoma on 19 December 2026. The three checks below pass.

## What moved

The earlier reports used "A" for every local mechanism outside B. That name covered two jobs with different inputs. This stage keeps the weights, tables and thresholds and gives each job its own path.

| | A, tree path | C, chase path |
|---|---|---|
| Starts from | A stream of future keys, or a retired comparison of a key with a loaded pivot | An L1 miss on a line that an earlier traversal recorded |
| Can act on a first visit | Yes. The key selects the child. | No. It needs a remembered line. |
| Mechanisms | Key walk from the root. Comparison walk through a subtree directory. | Visit memory with a ranker. Relay through returned pointers. Timeline of later line visits. |
| Networks | Key gate and field selector (MLP), subtree ranker (cross-attention) | Visit gate, path ranker and pointer-field model (MLP), additive retention score, timeline encoder (TCN) |
| Plan words | `queryA`, `compactA` | `rankPath`, `retainRows`, `relay1`, `admitField`, `memoField`, `timelineA` |
| Source | [`tree_path.hh`](../../../sim/np_ext/tree_path.hh) | [`chase_path.hh`](../../../sim/np_ext/chase_path.hh) |
| Compute label | `mac_a` | `mac_c` |
| Storage above Fast | 34,928 B | 39,428 B |

[`brain_path.hh`](../../../sim/np_ext/brain_path.hh) keeps the Indicator, B, feedback and the resources that all three share. Those are the 32-MAC unit with its reservation queue, the eight-entry decision queue and the issuer with 96 job slots. [`path_shared.hh`](../../../sim/np_ext/path_shared.hh) is the interface through which A and C borrow them. B, Gate B and the Indicator have the same code and weights as before. The older spatial CNN stays in the shell. The complete plan has it off.

## Three gates

Each path starts with a gate network of its own. They are separate MLPs with separate inputs and the same size in all five fits. All three reserve the Indicator's compute label and share the 32-MAC unit.

| Path | Gate | Network | Reads | Decides |
|---|---|---|---|---|
| B | Indicator, [`brain_c.hh`](../../../analysis/brain_c.hh) | 12 inputs, 8 hidden units, 6 readouts, 144 MACs | Whether the load needs help now, its service time, the interval, gap and Stride history of its PC, its line step, and the learned producer relation with the consumer's gap history | Whether B may read the producer early, and a timing class |
| A | Gate A, [`qgate.hh`](../../../analysis/qgate.hh) | 11 inputs and a lead term, 8 hidden units, 184 MACs | The key stream: interval, service time, depth of the last walk and stability of the first two levels | Whether to start a key walk, and how many keys ahead out of 0, 1, 2, 4, 8 and 16 |
| C | Visit gate, [`successor.hh`](../../../analysis/successor.hh) | 9 inputs, 4 hidden units, 40 MACs | The remembered path: cost of the source load, age of the row, stability, spacing and displacement of the first hop | Whether to act on this remembered path |

The Indicator also has a readout for the older spatial CNN. The complete plan has that path off, so the Indicator serves B alone. The comparison walk has no gate of its own. It starts from a walk that Gate A admitted. The timeline has no separate gate either. Its TCN scores each remembered line and the cutoff can reject all four.

**Names.** In the source, `brain_c.hh` and `measurement/brain/c/` are the Indicator. They predate this stage. Path C lives in `chase_path.hh`.

## Is the hardware model unchanged?

A request now carries an owner tag, either A or C. The tag reaches counters only. Job slots, limits, deadlines, feedback and the output queue never read it. Three checks cover this claim.

1. **Event replay on the host.** [`test_split.py`](../../../sim/tests/test_split.py) plays one stream of a shuffled list, a binary trie, a search tree and an indirect array through eight plans and three interleavings. With `SPLIT_BASE=4840ca4` it builds the same driver against the previous revision. All 24 cases issue the same requests at the same cycles and report the same counters. The driver has a fixed fill latency and a small window. It is not gem5.
2. **Ownership.** In the same test every local request has exactly one owner and every B request has none. Removing a path leaves its counters at zero and leaves the other path working.
3. **gem5.** The arm with both paths has the committed plan's bytes. Its cycle count, ROB wait, DRAM bytes and learned issue counts equal the [committed runs](../timeline/priority_live.csv) on every input and fit. [`regression.csv`](regression.csv) lists all 175 comparisons and none differs.

The old `learned_mac_a` equals the new `learned_mac_a` plus `learned_mac_c`. New fields in `m9.json` are `learned_a_sent`, `learned_c_sent`, `learned_use_a`, `learned_use_c`, `learned_mac_c`, `learned_jump_gate_macs` and `part_<outcome>_<owner>_l<level>` for the outcomes issued, filled, used, late and unused.

The analysis scripts of earlier stages check `learned_macs` against A, B and the Indicator only. Keep running them with their own stamped executable, whose runs have no `learned_mac_c`.

## Arms

Each arm is the [selected plan](../timeline/priority_plans.csv) of one fit with whole lines removed. Nothing is retrained or recalibrated. Fast, the Indicator and B are on in every arm.

| Arm | Lines kept | Meaning |
|---|---|---|
| `both` | All ten | The committed complete system |
| `tree` | `joint1`, `queryA`, `compactA` | A without C |
| `chase` | `joint1` and the six C lines | C without A |
| `neither` | `joint1` | Fast, the Indicator and B |

The walk-priority line needs both paths. It reads how many key walks are live and tells the timeline to skip inference. The single-path arms drop it. Without A no walk is ever live. Without C nothing reads the count.

## Reading the tables

* [`live.csv`](live.csv) has one row per gem5 run. [`windows.csv`](windows.csv) and [`groups.csv`](groups.csv) average the five fits per input and per group.
* [`effects.csv`](effects.csv) and [`window_effects.csv`](window_effects.csv) compare whole executions. **A alone** is `tree` over `neither`. **C alone** is `chase` over `neither`. **A beside C** is `both` over `chase`. **C beside A** is `both` over `tree`. The interaction is positive when the two paths gain more together than their separate effects predict.
* An IPC effect first takes the geometric mean over inputs within a fit, then over fits. The SD is over the five fits.
* Coverage counts NoPF misses that became timely. Accuracy is useful over issued. Timeliness is useful over useful plus late. These three pool Fast's requests with the learned ones, as in the earlier reports.
* The owner columns count learned lines only. A share of useful lines says who fetched the lines that demand later used. It does not divide the speedup among the paths.
* Each path's first gate still reserves the Indicator's label, as it did before. `a_macs_per_load` and `c_macs_per_load` add that gate to the path's own networks.
* [`hardware.csv`](hardware.csv) assigns the committed byte ledgers of the [visit memory](../retain/cost.csv), [key walk](../query/hardware.csv), [comparison walk](../compact/hardware.csv) and [timeline](../timeline/hardware.csv) to their new owner. The total is unchanged at 107,357 B above Fast.

## Running on Tacoma

Use the checkout, checkpoints, captures and reference manifests of the [previous stage](../timeline/methods.md). The new executable has its own stamp, so every run is new. The paths below are relative to the study directory.

```sh
cd /home/qianruw/cache/gem5_neural_prefetch
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/timeline-torch:$PWD/analysis:$PWD/sim"
export MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl" MPLBACKEND=Agg
export NP_LOG_ROB=1 NP_LOG_OUTCOMES=1 NP_HOLD_BUILD=1
export QUERY_CONTROL_BIN="$CACHE_ROOT/.runtime/brain/wide.opt"

SPLIT_BASE=4840ca4 python -B -m unittest sim/tests/test_split.py
bash sim/build_gem5.sh 6
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/split.opt"
cp "$GEM5_ROOT/build/X86/gem5.opt" "$GEM5_BIN"

# Seven short inputs first. Stop if the arm with both paths differs.
python -B sim/split_live.py check --jobs 7
python -B sim/split_live.py all --jobs 36
python -B analysis/split_results.py --jobs 5
python -B analysis/split_figures.py all
```
