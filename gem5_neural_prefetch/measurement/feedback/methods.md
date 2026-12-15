# Replaying distance feedback

[Findings](README.md) · [Frozen gate](../neural/frozen/README.md) · [Original labels](../address/methods.md) · [Event definitions](../triggers/methods.md)

## What the model knows

1. Reuse all original scores, query times and accepted events. Keep the issuer at eight pending entries, four cycles between launches and two leftover tokens per 16 cycles before subtracting Fast use. C/P/F take 1/1/4 lines. Readiness starts at trigger +13/+14/+24 cycles before extra address work. The calendar is the same C++ implementation as the indicator study. Its FIFO books in trigger order. It may reject a launch under pressure. Compare every later load to the preset under its own original handoffs.
2. Index a 32-entry tagged table by hashed consumer PC. The PC itself is absent from the neural features. New anchors enter a circular buffer at each admitted C opportunity. Save the trigger, virtual line, eventual handoff and proposed delta. If nothing issues, keep a counterfactual ready time for distance evidence and no reward. A failed compute admission cannot earn a match. Report this as a reservation model. The recent-line filter operates in reservation order.
3. Publish each original gap only after commit and data return, plus three cycles. Require publication strictly before the next lookup. A gap can teach an anchor if the issue follows the trigger by at most 1,024 cycles and its observed service would fit after handoff. Increment every covering forward bin of the same load for each needed line. Saturate counters at 255 and halve before each decay-period update. Track the fraction of recent handed-off proposals that later matched a timely gap. This is a line-match proxy. Training labels additionally enforce intervening-use restrictions. Online evidence uses only the returned same-PC gap, age, distance and service test. [State code](../../analysis/distance_state.hh)
4. Normalize counts by the peak and encode the rate on 0–127. Byte delta is clipped to ±127. Service uses the existing log code. The model receives these signals before any future labels are consulted. At inference, update counters and the reward history only. An adapter hook treats a timely use of an A-prefetched line as evidence if the original gap disappears. It requires a verified issuing handoff and a use notification. The hook has a directed test. Only original Fast gaps are available in these traces.
5. The largest bin score must exceed or tie the no-send score plus the calibrated signed margin. A negative threshold is an intentional calibration of the abstention logit. Pick the first valid address in that bin outside the four latest accepted proposals. Do not fall through to another bin. The rule uses the same filter. It declines on an empty histogram or insufficient reward after its first proposal. [Integer decision](../../analysis/distance_policy.hh)

## Training and selection

Use the same eight early and eight later windows. Keep the 75% time boundary and leave the complete 1,024-cycle horizon inside each sampled split. Draw 8,192 opportunities per window per split, including negatives. Aggregate within-split shared timely credit from the prior fixed-slot labels by forward distance. Split credit equally among overlapping bins. A row without an eligible target receives unit weight on no-send. Training snapshots use the original seed-811 behavior. Dense evaluation regenerates inputs under each policy's own previous actions. No weight changes occur in replay.

- [Screen](banks.csv) 96 legal layouts, with 4/8/16 bins, width 2/4/8, full or half stride, depth 4/16/32 and halving every 4/16 gap updates. The largest covered distance is at most 64. Compare four hidden units at the middle learning rate and two checkpoints.
- [Refine](hidden.csv) ten representative banks with 4/8/16 hidden units, three rates, three checkpoints and five seeds. Rank by fraction of ideal single-bin validation credit retained minus the proposal fraction. Take winners across shape and storage slices, plus compact networks. Apply three cutoffs per fit to 14 finalists. The [dense validation](mlp_choice.csv) therefore compares 42 choices over 210 fitted settings including seeds. Maximize mean whole-load net subject to the scaled early proposal limit. Break ties by net stall ticks and then fewer proposals. The cap scales 1.5 million by the early suffix's share of early admitted C.
- The selected [policy](policy.json) uses learning rate 0.015 for six epochs, a clipped ReLU, INT8 weights, 32-bit biases and rounded rescaling. Use each fit's 75th-percentile margin from early development. The tree has 69 packed 32-bit nodes and a maximum depth of six. The [controls](controls_choice.csv) sweep the attained tree margins and nine rule thresholds. Tree leaves store one bin and a signed margin. The confidence tree in the earlier experiment answers a separate binary question.
- The [encoder comparison](matched.md) uses the common eight-bin reference and Q5 inputs. It independently screens widths, channels, rates and epochs. The original sampled credit objective was overly conservative in dense replay. Preserve that [first run](encoders_dense.csv) and repeat with matched early budgets. The later windows never set cutoffs. Models are re-evaluated under zero-cost inference as a diagnostic.
- Statistics pool windows within seed before computing the mean and sample SD. Report deterministic controls once. The original label graph uses measured demand service. In the fixed 128-cycle sensitivity only scoring deadlines change. Keep state inputs tied to actual past returns. Dense dev queue diagnostics include warm-up while its net and proposals count the scored suffix. [All totals](summary.csv)

## Timing and cost

The [scheduler](../../analysis/rebook.hh) shifts a delayed commit's ready time and recomputes every reservation. A fixed-deadline diagnostic instead checks max(original slot, new ready) and holds P/F unchanged. A second diagnostic shifts every C handoff by the full delay. Both omit actual contention. Speculative overlap is an optimistic bound on preaccepted commits. Serial removes overlap. Shared also gives every original indicator query four issue cycles of priority, with at most eight queued A jobs. Lane counts constrain A only. The indicator always keeps its original throughput. Slot withdrawal releases issuer capacity but does not refund neural work. Reopening previously rejected P/F requests uses the saved gate selection. Rejected C opportunities lack feature rows and stay closed.

Immediate withdrawal is optimistic because the no-send result may arrive after another request. The conservative variant inserts a FIFO bubble until the result is known without consuming an issue token. An implementation with a separate ready queue could lie between or outside these estimates. The frozen study cannot settle physical scheduling.

| Item | Logical cost |
|---|---:|
| Main record bank, 32 tags with 32 stamps each | 120,352 bits |
| Four recent 41-bit virtual lines and replacement pointer | 166 bits |
| Byte-step sidecar on 32 tags and eight writes | 240 bits |
| 192 INT8 weights, 21 biases and two scale fields | 2,240 bits |
| Total for A before work buffers | 122,998 bits, rounded up to 15,375 B |
| Same state with the 69-node tree | 122,966 bits |
| Compact count rule with 16 stamps, removing unused reward, delta and byte-step fields | 57,478 bits, rounded up to 7,185 B |

Each full stamp uses 41 line bits, two 32-bit cycle fields, an eight-bit distance and a reward bit. A rule with threshold zero can remove the latter two fields. These storage estimates precede synthesis. The gate, queue payloads, update ports, crossbars, registers, translation machinery and any outstanding-use tags are additional. A gap may compare 32 stamps and update overlapping bins in one publication. No limit on update bandwidth is modeled in this bank. Test 4 and 8 extra cycles to expose latency sensitivity. The main MLP uses eight issue cycles on 32 MAC lanes plus three stages for normalization, output and ranking. The reference encoders assume preformatted inputs. The 32-lane MLP averages 16.3 extra compute wait cycles per admitted C and drops 11,336 compute requests. These costs explain why a small weight file alone is insufficient.

## Reproduce on Sacramento

Start with the original raw traces and [address run](../address/methods.md). Run in the study directory. Generated traces and binaries stay under ignored raw directories. The frozen artifact is never overwritten.

~~~sh
cd /home/qianruw/cache/gem5_neural_prefetch
source sim/env.sh
export PYTHONPATH="$CACHE_ROOT/.runtime/m10/deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python analysis/frozen_indicator.py --check-streams
python analysis/booking_extract.py --jobs 6
python analysis/feedback_events.py --jobs 8
python analysis/offset_oracle.py --jobs 4
python analysis/third_output_extract.py --jobs 8
python analysis/third_output.py --jobs 8
python analysis/third_output_extract.py --verify-heads --jobs 8
python analysis/third_output_probe.py
python analysis/rebook.py --jobs 8
python analysis/graph_inputs.py --jobs 5
python analysis/distance_data.py reference
python analysis/distance_data.py grid
python analysis/distance_train.py --jobs 16
python analysis/distance_select.py
python analysis/distance_eval.py --jobs 8
python analysis/distance_verify.py
python analysis/distance_probe.py
python analysis/distance_capacity.py
python analysis/distance_encoders.py --jobs 10
python analysis/distance_encoders_export.py
python analysis/distance_encoders_probe.py --jobs 10
python analysis/distance_eval.py --encoders --jobs 8
python analysis/distance_match.py --jobs 8
python analysis/distance_match.py --ideal --jobs 8
python analysis/distance_report.py
python -m unittest discover -s analysis -p 'test_*.py'
~~~

Run `python analysis/distance_charts.py` with Matplotlib in the local study directory. The figures read only the checked-in CSVs.
