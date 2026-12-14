# How to reproduce the neural indicator experiment

[Results](README.md) · [Diagrams](Neural-Indicator.pdf) · [Search space](design.json) · [State](history.md) · [Issue rules](issuer.md) · [Storage and latency](stream_cost.md)

## What we carried forward

The [evidence ledger](../triggers/evidence.md) connects the original gem5 measurements to these choices. Early experiments established the need to preserve demand identity, distinguish helpful from late lines and account for all fragments of a load. The [bounded engine](../traversal/results/README.md) supplies a real address vocabulary and a shared issuer. [Early warning](../warnings/level3.md) motivates looking ahead even after a healthy access. The [three-trigger study](../triggers/README.md) found that the useful actions at a commit, a producer return and a typed fill differ. [Tree probes](../indicator/README.md) motivated joint Fast feedback, elapsed times, separate risk and utility targets, and a control with PC tags used only for lookup.

The 16 Fast executions cover early and later phases for BC and SSSP on kron20 and BFS, CC and PageRank on kron20 and urand20. The machine recorded 92,796,399 commits and 124,550,810 candidate events. The later windows have 7,036,964 late or uncovered Fast loads. A tree, MLP or TCN consumes the same [signals and labels](../indicator/methods.md). The Fast joint L1D Stride and L2 SPP path remains active.

## Train, select, freeze

1. Take the same 60,000 samples per early window and 120,000 per later window as the tree analysis. The samples are uniform over eligible events with a complete 1,024-cycle horizon. The trace is replayed in chronological order before any training batches are shuffled.
2. Within each early window use the tick of the 75% sample as the validation boundary. A fit example must finish its entire horizon strictly before that tick. Screening uses a deterministic 16,000-example subset per window. Final fits use all 359,989 qualifying earlier examples. The weights stay frozen for the early suffix and subsequent tests.
3. The [initial screen](search.csv) explored 1,750 combinations of settings, checkpoints and precisions on one seed. It includes single heads, joint targets, an MLP over flattened history, input groups, kernels, widths, rates and full-precision weight references. Here AP columns all evaluate the **first** head. [Screen leaders](selected.csv) describe that engineering screen only. The [on-demand cost](cost.md) is a comparison point for moving temporal work off the query path.
4. The [dual-head screen](stream_search.csv) compares 501 integer settings on [five seeds each](stream_search_seeds.csv). The study tests four, eight and sixteen steps, two and four channels, four to sixteen hidden units, three learning rates, three training lengths, four- and eight-bit weights, and tree depth. The temporal stack uses two taps with exponentially increasing dilation. A depth D stack uses D + 1 update cycles. The [update replay](update.csv) keeps the eight-entry FIFO fixed. The state publication rule requires the ready cycle to precede the trigger.
5. Rank by the mean of fixed and recorded action AP across early suffixes and seeds. Break ties by risk AP and then shorter query spacing. The main candidate set limits the spacing on a 32-lane query array to the measured 7.248 cycles per early eligible event. This is a throughput screen. Burst loss and a stricter total lane limit are tested separately. The numbers of lanes and pipeline stages are modelling assumptions. The search cannot establish an optimal physical implementation.
6. Match the MLP to the [chosen TCN](winners.json) in scalar inputs, scalar precision, hidden width, training length, learning rate and publication delay. This is the TCN removal test. The best feasible MLP also picked those settings. Match the tree's delay and select its depth on the same early objective. Retrain the TCN with complete valid steps permuted at each sample. The permutation uses the dense event index as a pseudorandom seed. That index never enters the model. [Longer refits](order.md) hold optimizer, hidden width and channels fixed. They are diagnostics, with no changes to the primary selection.
7. Each model and seed calibrates the two thresholds on every eligible early suffix event. The [issuer](issuer.md) freezes them before later phases. The main experiment includes strict AND, risk only, utility only, and three hardware schedules. The longer diagnostics refit and recalibrate all four models, then repeat the strict AND test at common timing. Each paired count compares exact demand identities and charges every reservation. Physical line choice after a reservation can only affect retrospective accounting.
8. The [later phase](later_windows.csv) measures phase changes on familiar graph and algorithm pairs. The [transfer](unseen_windows.csv) fits remove all early graphs of one algorithm and score its later phases. The selected architecture is common across folds, so this tests weight transfer. Architecture selection is not nested within each fold. These traces have also informed earlier studies. Fresh workloads remain necessary for an independent deployment test.

The [historical trees](reference.csv) use their original 28 inputs, 480,000 training examples, depth of six, one-cycle updates and original cutoffs. We refit both across five seeds. The reference seed must reproduce the serialized splits, leaf scores and per-window counters. Use the dual tree for the matched training and publication comparison.

## Inputs and targets

The [feature map](../../analysis/neural_data.py) uses three one-hot tap indicators and 18 scalar fields from the [dictionary](../indicator/inputs.csv). They cover width, line position, prior delta and run, history length, current commit gap, previous gap, recent and older gap counts, late count, timely Stride and SPP counts, age, mean interval and service, current event service, relation count and gap age. The current outcome is the combined Fast gap bit. Current consumer service cannot enter P or F before the consumer completes. Commit sees its own result through a bypass. P receives its own measured service. F has no future demand time. A full tag selects state. Raw PC identity and data summaries enter only the diagnostic ablations.

Each published temporal step contains validity, gap, late, timely Stride, timely SPP, log interval, log service and clipped line delta. No label enters the feedback path. The newest TCN vector is cached. The first stage looks up flag and timing partial sums and multiplies the signed line step. Deeper layers store the activations needed for dilation. Padding uses the correct per-layer bias response, including after tag replacement.

The two independent sigmoid heads use equally weighted binary cross-entropy, with a soft target for credit. The risk target is a strictly future gap at the linked consumer within the horizon. To form utility, give one unit per timely demand divided over its contributing anchors, sum at each trigger, average the fixed and recorded service screens and cap at one. A contributing relation can differ from the first relation used for the risk label. Utility is therefore neither conditional on the first risk event nor a calibrated chance of usefulness. We report AP against binary timely action and squared error against credit separately. Each service screen uses its own counterfactual assumption. Training labels use the earlier compact decision schedule. Hardware sweeps change the actual reservation deadlines without relabelling or retraining.

All final neural models use Adam, batch size 512, learning rate 0.006 and ten epochs. The hidden activation clips to [0, 4]. Power-of-two per-layer scales quantize weights to signed INT8 and use 32-bit biases and accumulators. Temporal inputs use signed codes scaled by 128. All neural scalar inputs use scale 32, matching the hidden vector. The tree branches on quantized scalar codes scaled by 128. Outputs are two bytes. AP groups equal byte scores. The [trained models](models/) are plain text. The C++ reader in [neural_infer.cc](../../analysis/neural_infer.cc) applies the same integer rounding and saturation.

Weights are trained offline on Sacramento CPUs. Online refers to updating bounded state and inferring scores on the recorded timeline. The labels need future events that the running predictor cannot see. No online gradient updates, GPU service or hosted notebook is involved.

## Commands

Use the saved [tree data](../indicator/methods.md) and [trigger data](../triggers/methods.md) on Sacramento. Generated event streams, compiled binaries and Python caches stay under the cache root. The workload captures are too large for Git. A fresh clone can read the results and rebuild the figures without those captures.

~~~sh
cd /home/qianruw/cache/gem5_neural_prefetch
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p raw/neural
for unit in history infer issuer
do
    c++ -std=c++17 -O3 -march=native -Wall -Wextra -Werror -I sim/np_ext "analysis/neural_$unit.cc" -o "raw/neural/$unit"
    c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=undefined -fsanitize-undefined-trap-on-error -D_GLIBCXX_ASSERTIONS -I sim/np_ext "analysis/test_neural_$unit.cc" -o "raw/neural/test_neural_$unit"
    "raw/neural/test_neural_$unit"
done
python analysis/neural_history.py --jobs 8
python analysis/neural_history.py --verify-dense --jobs 8
python analysis/neural_update.py --jobs 8
python analysis/neural_search.py --jobs 12
python analysis/neural_cost.py
python analysis/neural_select.py --jobs 12
python analysis/neural_train.py --jobs 12
python analysis/neural_stream_cost.py
python analysis/neural_dense.py --jobs 8
python analysis/neural_issuer.py --jobs 8
python analysis/neural_reference.py
python analysis/neural_ablate.py --jobs 10
python analysis/neural_ablate.py --phase transfer --jobs 10
python analysis/neural_order.py --jobs 6
python analysis/neural_long.py 8 --jobs 10
python analysis/neural_long.py 16 --jobs 10
python -m unittest discover -s analysis -p 'test_*.py'
python -m unittest discover -s sim/tests -p 'test_*.py'
python analysis/neural_report.py --write
~~~

Run these from the study directory on either machine to read existing measurements. The report uses the standard library. Figures use NumPy and Matplotlib.

~~~sh
python3 analysis/neural_report.py --no-pr
python3 analysis/neural_report.py --timing split
python3 analysis/neural_report.py --service 128
python3 analysis/neural_charts.py
~~~
