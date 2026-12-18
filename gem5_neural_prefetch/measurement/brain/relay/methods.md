# How the pointer experiment works

[Results](README.md) · [Training](../../../analysis/relay_fit.py) · [Learning pointer fields](../../../analysis/relay.hh) · [gem5 launch path](../../../sim/np_ext/brain_path.hh) · [Returning packets](../../../sim/np_ext/np_m9.cc) · [Sweep and runs](../../../sim/relay_trials.py)

## The question

Can A help when Fast and B still leave dependent loads waiting? We kept the installed Fast and B policies, including B's gate, learned value transforms and two-consumer limit. As the comparison for A we used the [previous unweighted temporal model](../paths/README.md). Both versions use the L2 destination and the same issuer, placement, CPU and memory settings.

The [earlier ROB experiment](rob_previous.csv) changed Gate A and the neural hop scorer. The target was a reachable residual load. ROB weighting multiplied the loss for positives by 1 + log₂(1 + pending cycles under Fast). It also affected the recall objective used for calibration. The weighted version chose a larger gate and had a different handoff delay. Compared to the timing version it won nine, lost seventeen and tied twenty-four of fifty matched runs. Its only positive workload mean was on the cache-resident list. This is a comparison of two policies. The result does not isolate the gradient effect of the training weight. We dropped ROB weighting for this design. ROB counters remain evaluation outputs.

## Where does the address come from?

1. At retirement, group consecutive accesses to a 64-byte line into one visit. Keep the first three aligned eight-byte words. Record which word, if any, equals the first address of the next visit. This is an observed value match. It can include coincidences. A change of line with no match contributes a negative observation.
2. A 16-entry table uses the low 16 PC bits of the first load and its six-bit byte offset as its key. This lets a later load at a completely new node reuse knowledge of the layout. Each row remembers the last 16 outcomes. Up to eight updates wait for publication. Delay is three cycles and writes serialize at one per cycle. History never reads a future visit.
3. For the initial sweep, on a load miss in L1, offer up to two previously supported fields in decreasing frequency, with recency breaking ties. For each field an 8 → 2 → 1 MLP sees its count, strongest rival count, unmatched count, history length, occurrences in the last quarter of the history, age, last-visit agreement and total matched count. Values are capped at 15. PC, address, field index, actual pointer, future gap and ROB counters are absent from the neural inputs. Each accepted field is a word position in this line. This MLP controls the new field action independently of the existing temporal gate. A table miss in the older path can still produce an action here.
4. Keep up to eight watches keyed by the physical cache line. Coalesce matches. On the first qualifying complete line response at LLC or L2, read only the permitted field or fields. The watch ends at that response or after 1,024 cycles. This is the existing traversal lifetime. The field value comes from the actual packet. A valid value passes the address range and alignment tests and then uses the ordinary translation, duplication, queue and issue path. A response at LLC is an **observation point**. ML requests still go to L2.
5. On an ordinary miss, the selected setting follows one step. A hit in the original temporal memory can independently predict the second through fifth successor. Only an issued farthest decoded successor carries a continuation. A single approved field can then continue for up to 16 steps, one real returning line at a time. Two approved fields terminate after the fork. A dropped, redundant or unused prediction cannot create an unbounded traversal. A new demand can start a new watch.

The two kinds of evidence have different lifetimes. Node-specific history can predict several addresses before a pointer returns. Field history works across nodes but must wait for data. Neither mechanism determines the tree search's exact direction in advance.

## Opportunity analysis

[The diagnostic](../../../analysis/link_opportunity.py) uses retired loads from Fast. The residual set is the intersection of a NoPF demand miss, a late or missed Fast outcome and a load with no timely Fast+B outcome on training fit 811. [Counts](link_opportunity.csv) classify the source of each matched edge by whether its line had a prior visit in the measured window. A first source can have appeared during warm-up. [Field positions](link_fields.csv) are observations. No application identifier, PC or byte offset is wired into inference.

[Trigger timing](link_timing.csv) measures the future demand issue time minus the source event. The pointer response is the source word's recorded issue time plus its observed Fast service. The source-miss estimate assumes the target address was already known. Feasibility requires lead at least as long as observed destination service, before new hardware costs. [Replay at successive positions](link_paths.csv) compares the latest earlier linked traversal of the same source and tag against the actual future traversal. The previous prefix must have retired before the source miss. The comparison has unlimited storage and conditions on a linked prefix in the observed path. It is an address agreement diagnostic.

[Target-page reuse](pages.csv) asks whether a small table could translate an ideal field prediction. A query needs a linked source whose first load missed in L1 and a destination whose first load is residual. For each query, [replay](../../../analysis/relay_pages.py) looks up the **actual** next virtual page at the source miss, using only pages of loads retired strictly earlier. The table starts empty, is fully associative and uses LRU replacement. It checks that each observed virtual page maps to one physical page during this run. This estimates the availability of a mapping with perfect choice of the field. It cannot predict actual DTLB hits or IPC.

## Training and selection

* We fit on the 49,152-node list, 65,536-entry hash table and a separately generated 262,144-node tree. The [new captures](inputs.csv) include a different 524,288-node test tree and a 786,432-node first-pass list. These are held-out shapes of the same kernels. The original ten inputs informed the research question. The two new test shapes supply a check on transfer.
* The [probe](../../../analysis/relay_probe.cc) uses a visit only when its first load records an L1 miss and integrates only earlier commits. All training loads were aligned eight-byte reads. A positive field must match the next visit's actual address and lead to a residual load. The label represents a useful opportunity, including those where the prefetch might be late. The observed issue deadline and the hardware delay enter the runtime test. We use no ROB weights. The first three quarters of each load stream supply fitting rows and the last quarter supplies calibration. Drop training rows whose next visit crosses the split.
* Sample up to 4,096 training fields per input and seed and 8,192 common calibration fields per input. Weight programs equally. The [60 fits](field_sweep.csv) sweep two, four or eight hidden units, 48 or 128 Adam steps and learning rate 0.01 or 0.04 over five seeds. Each fit scans all attainable integer score cutoffs to maximize mean per-program F1. The [highest mean](field_selected.csv) was 0.750003. The [smallest model within one observed fit SD](field_compact.csv) scored 0.749961. The two widths cost 72 and 18 MACs per field. The [wide model](integer_field.csv) and the [compact model](integer_compact.csv) each passed 4,535,540 C++ versus Python score checks.
* The [81 early runs](screen.csv) use 100,000 warm-up and 500,000 measured instructions and fit 811. For each of three inputs we compare the old A with 13 hardware choices at both widths. The grid includes jump continuations, a one-step response path, combined depth limits and separate limits for the two triggers. The last pair and the compact model were follow-ups on the same early inputs. We ranked new designs by geometric mean IPC relative to the previous timing A. [Selection](selection.csv) chose the compact two-field policy with separate depth limits. We kept the same choices for all full-window tests. The selection uses only one fit for early IPC, and does not optimize bandwidth or energy.
* The field classifier admitted nearly every calibration candidate. The measured effect combines the additional field source, its timing, the gate and the bounded continuation. An improvement cannot by itself establish the benefit of the field MLP or a learned ability to choose a single correct branch.

### A second decision after the short sweep

The short-window choice hurt both test trees. We used that failure to formulate a separate admission experiment. A new [driver](../../../sim/relay_admission.py) tests the previous A and all four combinations of two switches, using **only the three training inputs** for selection. Each runs for the full 500,000 warm-up and 2,000,000 measured instructions with fit 811. The first switch can decline ambiguous histories before invoking the field network. The second can cancel a prediction from a demand response when its DTLB lookup misses. A cancelled proposal has already consumed computation and a launch opportunity. It cannot update the DTLB or send a packet. A request started earlier by temporal memory can still pay for a translation miss. The gate, field MLP, hop scorer, B, training data and all other parameters stay fixed.

[Training observations](admission_train.csv) and [selection](admission_selection.csv) use the same geometric mean IPC ratio and packet tie break as the first sweep, now including the previous A as a possible winner. The same twelve test inputs are used again. These are development results. The follow-up needs fresh programs to establish transfer. The changed warm-up and measurement lengths also alter cache contents and the region being measured. We cannot attribute the sign change to elapsed length alone.

## Runtime and accounting

Each full comparison starts from the same checkpoint and runs 500,000 warm-up and 2,000,000 measured instructions. [Validation](../../../analysis/relay_results.py) joins retired loads by ordinal, PC and byte address, checks instruction counts, timing and the ROB ledger, and checks the NoPF reference. For each original input the new simulator reruns both Fast+B and the previous A on fit 811. We require exact agreement with the preceding build in cycles, ordered outcomes and per-load pending cycles before reusing the other four archived fits. Both controls run on all five fits for the two new inputs. The 180 comparison rows therefore contain 60 executions of new A, 40 fresh controls and 80 matched prior controls. Training, captures and early screening are separate from this accounting.

For the second [paired comparison](admission_live.csv), we used a build with the new switches. With them disabled we reran the original field policy on all twelve inputs at fit 811. We require the same cycle count, load order, outcome and per-load pending counts as the first build. We then compare the sixty new executions to the same Fast+B and previous A runs. The control rows in the two comparisons overlap.

We generated a [third test tree](confirm_input.csv) only after fixing both the first policy and the second admission decision. It has 786,432 nodes and independent structure and query seeds. It uses the same search code. The [confirmation driver](../../../sim/relay_confirm.py) runs the Fast+B reference, the preceding A and the selected policy on all five fits. It uses the same pairing and validation and reports [all fifteen rows](confirm_live.csv) separately. This checks another tree shape, and does not establish generalization to arbitrary code.

The [effects table](effects.csv) averages paired IPC changes across five fixed training fits. SD describes variation across fits, including initialization and sampling of the training rows. Gains and losses count changes in timeliness on fixed NoPF misses against Fast+B. The columns starting with `old_` compare against the previous temporal A. Packet accuracy and timeliness pool Fast, A and B. The denominator for accuracy is issued packets and the denominator for timeliness is useful plus late first uses. Coverage counts timely loads among NoPF misses. An undefined DRAM percentage stays blank. The same line can affect multiple loads.

The residual service comparison requires valid issue, response and writeback in both executions. The strict remaining-gap group includes only late uses and misses on both sides. It excludes unmarked hits. Pending cycles count zero-retirement cycles while an issued ROB-head load is still waiting for data. Service intervals overlap. A change in cumulative service or pending cycles does not by itself measure elapsed cycles saved.

## Storage and latency

| Increment above the previous 7,842-byte A | Packed bytes |
|---|---:|
| 16 field histories with tag, count and 16 four-bit observations | 182 |
| Eight delayed history updates | 59 |
| Three recent words, positions and source context | 34 |
| Eight watches with line, sequence, timestamps, mask, depth and trigger | 184 |
| Conservative 13-bit continuation metadata for 96 jobs, eight decisions and eight outputs | 182 |
| Compact MLP, biases and threshold | 26 |
| Extraction port timing | 4 |
| **Subtotal** | **671** |

The first sweep uses 8,513 bytes for A. A translation check can add one bit per job in the 96-entry job array until DTLB lookup, or 12 bytes. With both options available this gives 8,525 bytes for A, or 41,525 bytes above Fast including the [previous 33,000-byte allocation](../producer/footprint_dual.csv). We use 42-bit line addresses, 32-bit time fields and a 64-bit sequence number in this packed estimate. Configuration bits, transient packet and arithmetic registers, routing, extra read ports and SRAM implementation are outside the estimate. Some continuation bits could share existing displacement storage.

The compact field scorer reserves the same 32 byte MAC lanes as A and B, with 18 MACs for one field or 36 for two. The modeled lookup and score delay is seven cycles for either case before contention. The simulation reserves a watch at lookup, then enforces score readiness and packet payload delay at launch. One word can enter extraction per cycle. Each submission waits two more cycles, then competes for translation, the four-cycle learned launch spacing, the existing queue and memory bandwidth. The simulator does not separately charge an LLC-to-core wire, return-path arbitration or energy. An implementation must demonstrate that it can deliver the field to the issuer at the modeled time. These are simulation and bit-count estimates.

## Reproducing the study

Start in the study root on the prepared host after the [previous path experiment](../paths/methods.md#reproduction-on-the-prepared-host) with the original traces and simulator images still available. Thread counts only affect host scheduling.

```bash
source sim/env.sh
export PYTHONPATH="$PWD/analysis:$PWD/sim"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NP_LOG_ROB=1 NP_LOG_OUTCOMES=1 MPLCONFIGDIR="$CACHE_ROOT/.runtime/mpl"
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/successor.opt"
mkdir -p raw/brain/relay
/usr/bin/gcc -DNP_TREE_SEED -O2 -march=x86-64 -mtune=generic -fno-tree-vectorize \
    -Wall -Wextra -o raw/workloads/micro/tree_shape workloads/micro/tree.c
python -B sim/relay_inputs.py
python -B analysis/link_opportunity.py
python -B analysis/relay_pages.py
g++ -std=c++17 -O3 -Wall analysis/relay_probe.cc -o raw/brain/relay/probe
g++ -std=c++17 -O2 -Wall analysis/test_relay.cc -o raw/brain/relay/unit
raw/brain/relay/unit
for n in walk_train bucket_train branch_train
do
    raw/brain/relay/probe raw/brain/temporal/$n/trace.bin raw/brain/relay/$n.bin
done
python -B analysis/relay_fit.py --jobs 5
python -B analysis/relay_checks.py
NP_HOLD_BUILD=1 bash sim/build_gem5.sh 12
cp "$GEM5_ROOT/build/X86/gem5.opt" "$CACHE_ROOT/.runtime/brain/relay.opt"
export GEM5_BIN="$CACHE_ROOT/.runtime/brain/relay.opt"
python -B sim/relay_trials.py screen --jobs 8
python -B sim/relay_trials.py controls --jobs 8
python -B sim/relay_trials.py live --jobs 8
python -B analysis/relay_results.py --jobs 4
python -B analysis/relay_plots.py
# A build from the final source supports both modes. On the original host
# use the separate admit.opt for the second batch if it is available.
if test -x "$CACHE_ROOT/.runtime/brain/admit.opt"; then
    export GEM5_BIN="$CACHE_ROOT/.runtime/brain/admit.opt"
fi
python -B sim/relay_admission.py train --jobs 8
python -B sim/relay_admission.py verify --jobs 8
python -B sim/relay_admission.py test --jobs 8
python -B analysis/relay_results.py --jobs 4 --follow
python -B analysis/relay_plots.py --follow
python -B sim/relay_confirm.py capture
python -B sim/relay_confirm.py run --jobs 8
```
