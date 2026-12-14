# Which past observations can the neural indicator read?

[Per-window counts](history.csv) · [State and FIFO](../../analysis/indicator_state.cc) · [Sequence extraction](../../analysis/neural_history.cc) · [Directed tests](../../analysis/test_neural_history.cc)

The training extractor records up to 16 **published commits** per consumer, ordered oldest to newest. The [incremental evaluator](../../analysis/neural_infer.cc) maintains a filtered vector at publication and reads it directly on a trigger. A shorter history takes a suffix. The same full PC tag and direct-mapped lookup serve the decision-tree inputs and the sequence. A commit sees its own completed outcome through the scalar bypass. The ordered history includes it only after publication. Producer returns and typed fills can query a consumer before its next commit.

The scalar state schedules at most one update per cycle. It drops an incoming write if the FIFO is full. A queued write changes both representations only when its ready cycle is strictly earlier than the query cycle. A conflicting PC replacement invalidates the old sequence. We replay all events, including unsampled observations and queries that never launch a request. Training labels play no role in this update path.

## How much of a 16-step window survives?

All four table sizes use a one-cycle publication delay and eight FIFO slots. Each row covers the same 1,440,000 sampled positions across 16 windows. Cold means no visible history for that tag. Full means all 16 positions have a published commit.

| Tags | Cold | Full | Mean usable steps | Tag replacements over all events |
|---:|---:|---:|---:|---:|
| 8 | 38.02% | 46.24% | 7.84 | 35,529,980 |
| 16 | 20.04% | 64.82% | 10.83 | 17,928,991 |
| 32 | 9.51% | 80.78% | 13.29 | 7,395,452 |
| 64 | 3.65% | 92.14% | 14.97 | 1,877,622 |

With 32 tags, PageRank has full histories at 359,989 of its 360,000 sampled events. In later BC, 29.67% of positions are cold and the average is 8.49 usable commits. In later CC on kron20, 21.2% are cold and the average is 10.04. A longer sequence model can therefore see very different amounts of evidence depending on the workload.

The reference FIFO drops 6,662,359 of 92,796,399 committed updates. Two slots drop 28,618,598. The latter has fewer cold queries because fewer writes also cause fewer replacements. A seemingly full history can have large holes in its sequence of observations. The eight-cycle delay control also increases FIFO capacity to 16 and drops 5,521,415 updates. Changing only the scalar smoothing shift leaves sequence membership intact.

## Representation and checks

Each step has five flags (valid, Fast gap, late merge, timely Stride, timely SPP), two time codes and a signed virtual line step. Interval uses the difference between the original commit cycles of consecutive published observations. Service uses the completed demand's elapsed cycles. Each time code is floor(log2(1 + min(cycles, 4095))). The line difference clips to ±127 and is stored with a bias of 128. At the first commit for a tag, interval and line step are zero. Left padding clears every field except the biased zero step.

A packed implementation can reuse the four outcome masks and derive validity from the existing sample count. Retaining both four-bit time codes and the eight-bit step adds 16 bits per position, or 1,024 bytes for 32 tags and 16 positions. Omitting the step halves this addition. These figures count only extra history storage. The replay file format uses whole bytes to simplify interchange.

The [driver](../../analysis/neural_history.py) looks up the [existing state profiles](../indicator/design.json) and checks scalar features against the saved samples for each profile. The complete replay checked 11,520,000 scalar vectors across eight profiles. A separate dense pass matched all 124,550,810 reference scalar vectors with 32 tags and all 1,440,000 sampled sequences after packing.

Run inside the study directory on Sacramento with the existing scalar capture and samples.

```sh
source sim/env.sh
mkdir -p raw/neural
c++ -std=c++17 -O3 -Wall -Wextra -Werror analysis/neural_history.cc -o raw/neural/history
c++ -std=c++17 -O2 -Wall -Wextra -Werror -D_GLIBCXX_ASSERTIONS analysis/test_neural_history.cc -o raw/neural/test_neural_history
raw/neural/test_neural_history
python analysis/neural_history.py --jobs 6
python analysis/neural_history.py --verify-dense --jobs 4
```

The sampled files in `raw/neural/<window>/seq<tag>.bin` have shape [sample, 16, 8] with unsigned byte fields in the order above. In streaming mode, `command(row, tag, "dense")` emits 16 four-byte records per event. Each record packs the flags into bits 0 through 4 followed by interval, service and biased delta. Mode `both` prepends the 32 little-endian unsigned 16-bit scalar inputs to each event. The verifier reads that stream in bounded chunks.
