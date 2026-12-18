# Temporal scoring in A

The [association table](../../../analysis/tline_memory.hh) retains four observed successor lines for a source. The network decides which of these lines to propose. A table entry can survive well beyond the neural history window. A missing or overwritten successor cannot be recovered by changing the scorer alone.

One event contains 16 source and timing features, four rows of eight candidate features and two backward links. Each link is the age in admitted events of the most recent matching source PC or of a prior row that listed the current line as a successor. Zero means no link. Features and candidate fields are four-bit numbers. The caller controls which events enter the stream.

## Shared readout

The [training model](../../../analysis/tline_net.py) maps each source to a width-`H` vector `v`. The four candidate rows share one projection `U` and one scalar readout. Candidate `j` receives

```
u[j]      = v + U c[j]
score[j]  = w · tanh(u[j] + context[j]) + b
```

Only the attention variants add a context vector. For the other variants, all temporal information from the encoder is already in `v`. Swapping the candidate rows swaps their scores. The caller applies issue thresholds and any availability mask.

## State updated on each admission

The [streaming engine](../../../analysis/tline_net.hh) updates one persistent state in chronological order. Training starts each sequence from zero. At inference, weights stay fixed and state persists until reset. For the following descriptions, `T` is measured in admitted events. The non-recurrent input projection is `a = tanh(W x + bias)`.

| Encoder | What it remembers and how it uses it |
| --- | --- |
| `mlp` | Sets `v = a`. No neural history. The source and candidate fields still include recorded history. |
| `self` | Sets `v = a`. Uses the current event as query and attends over the latest T events including itself. The projected context is shared by all four candidates. |
| `self2` | Splits the same total width into two independent attention heads. Concatenates their contexts before the output projection. |
| `cross` | Sets `v = a`. Uses `tanh(u[j])` as the query input for each candidate separately. Reads up to T earlier events before inserting this one. Empty history gives zero context. |
| `gru` | A single recurrent layer over x carries H hidden values. The reset gate multiplies the recurrent candidate projection, including its bias. |
| `lstm` | A single recurrent layer over x carries H hidden values and H cell values. Both recurrent models use their hidden state as v. Neither has a fixed T cutoff. |
| `tcn` | Stacks two-tap filters with delays 1, 2, 4, ... up to T/2. Each layer applies tanh after combining its current and delayed inputs. The filters see T events including the present one and store T−1 vectors in all. |
| `tgnn` | A temporal graph network reads up to two predecessor states at lags 1 through T. Each link adds a relation-specific linear message multiplied by a learned sigmoid weight for its relation and lag. Applying tanh to the sum of a and the messages gives v. A stored predecessor may itself summarize earlier events. |

The attention projections use `q = tanh(Wq query)`, `k = tanh(Wk v)` and the event vector `v` as value. Each head computes a softmax over valid events with score `2 (q · k) / sqrt(head width) + learned lag bias`. Only the keys and values of past events need storage. Self attention processes one query per event. Cross attention processes four.

## Estimated cost

This is one example at H = 4 and T = 8. It shows the cost assumptions independently of benchmark selection. The parameter count includes biases. Sizes use packed bytes for one deployed shape.

| Encoder | MACs per event | Cycles per event | Parameters | Model bytes | Persistent bytes | Scratch bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| self | 320 | 45 | 161 | 683 | 66 | 186 |
| self2 | 320 | 72 | 169 | 691 | 66 | 186 |
| cross | 608 | 137 | 161 | 683 | 66 | 186 |
| gru | 396 | 22 | 301 | 841 | 4 | 234 |
| lstm | 476 | 25 | 389 | 937 | 12 | 270 |
| tcn | 304 | 19 | 213 | 489 | 31 | 146 |
| tgnn | 248 | 18 | 153 | 417 | 34 | 174 |
| mlp | 208 | 13 | 105 | 369 | 0 | 142 |

* `cost()` and the simulator charge one full update and four scores, with a full history and both graph edges available. The model assumes 32 MAC lanes and eight nonlinear lanes. Stages round up separately. Attention serializes heads and queries, charges two T-cycle passes per head for reduction and exponential lookup and reserves eight cycles for normalization plus the vector output step. MACs count the dense, recurrent and attention dot products, gating products and message scaling. Scalar score rescaling is included in the reduction stage. These are scheduling estimates without synthesis or physical timing.
* The logical model image includes a three-byte configuration, signed eight-bit coefficients with six fractional bits, 16-bit biases with 12 fractional bits and a 256-byte tanh table. Recurrent models add a sigmoid table. Attention adds an exponential table, a two-byte scale and uses four fractional bits for learned relative biases. Input nibbles are converted to the nearest multiple of 1/64. Tanh and sigmoid lookups round their inputs to 1/16. The LSTM cell keeps eight fractional bits in a signed 16-bit word. The four outputs are signed 32-bit logits with 12 fractional bits.
* Persistent storage includes the scorer's history vectors, ring metadata or recurrent state. Scratch includes a packed input record, affine sums, output scores and temporary vectors. One attention row buffer is shared across heads and candidates. The association table, source-link lookup and pending requests belong to the surrounding prefetcher and are outside these numbers.

## Reproduce the numerical check

Run these commands from the study root with PyTorch and NumPy available.

```sh
mkdir -p raw/brain/timeline
g++ -std=c++17 -O3 -Wall -Wextra -Werror analysis/tline_check.cc -o raw/brain/timeline/check
python -B analysis/tline_net.py raw/brain/timeline/check
```

The [checker](../../../analysis/tline_check.cc) reads 50 bytes per event, with one byte per field, and writes four signed 32-bit scores on the little-endian simulation host. The test uses 257 synthetic events for every encoder, width 2/4/8 and history 4/8/16. It checks finite training gradients, prefix causality, candidate permutation equivariance of the integer scores and agreement between the Python and C++ latency and MAC ledgers. On Tacoma with PyTorch 2.7.1 CPU, the 74,016 logits had mean absolute error 0.011707 and maximum absolute error 0.094141 against floating point. This checks randomly initialized exports. Trained model quality must be evaluated with the integer scores.
