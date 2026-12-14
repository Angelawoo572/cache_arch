# Does the indicator need a distribution over time?

[Measured scores](bins.csv) · [Forecast code](../../analysis/indicator_bins.py) · [Tests](../../analysis/test_indicator_bins.py) · [M10 question](../warnings/level3.md) · [First-gap timing](timing.md) · [Action labels](labels.md)

**Two bins help separate early and late gaps in the pooled test. Their advantage disappears when we rank events within each window.** On 960,000 sampled events there were 302,410 first gaps, 101,919 with enough service time and 33,667 opportunities to contribute a timely address. A first-gap time forecast and a timely action score answer different questions.

| Leaf output | When Brier ↓ | Gap AP | Budget AP | Action AP | Mean window budget AP | Mean window action AP | Output + budget table bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gap only | 0.0742 | 0.931 | 0.237 | 0.095 | 0.264 | 0.224 | 52 + 3 |
| 2 bins | 0.0638 | 0.935 | 0.325 | 0.097 | 0.244 | 0.185 | 120 + 6 |
| 4 bins | 0.0615 | 0.937 | 0.322 | 0.082 | 0.246 | 0.177 | 256 + 12 |
| 8 bins | 0.0632 | 0.907 | 0.283 | 0.072 | 0.224 | 0.152 | 496 + 24 |
| Direct budget | — | 0.677 | 0.297 | 0.092 | 0.251 | 0.180 | 58 + 0 |
| Direct action | — | 0.670 | 0.234 | 0.106 | 0.197 | 0.199 | 51 + 0 |

The pooled scores rank all later events together. The mean window scores rank each window independently and average its AP equally. Two bins beat the gap-only budget AP in three of eight windows. In the pooled test, producer returns benefit from two bins when ranking actions (0.135 versus 0.100 for gap only), while typed fills lose ground (0.163 versus 0.354). A score can separate workloads with different gap rates without identifying better opportunities within a workload.

The training median split is **52 cycles**. Four bins use inclusive upper limits of 10, 52, 271 and 1,024 cycles. Eight use 3, 10, 22, 52, 136, 271, 468 and 1,024 cycles. These are empirical quantiles of positive training leads pooled across taps, with the horizon as the last bound. Four bins forecast intermediate times most accurately here. Extra resolution at eight bins costs more and gives worse timing error under the same tree depth.

The byte column counts fitted leaves times K bytes per leaf, plus three K-byte rows for decoding the service budget. Split nodes, state, ports and queues are excluded. Decoding an explicit distribution adds K weighted terms. If only one budget score is needed, the decoder could instead be folded into a lookup indexed by leaf and tap. This experiment gives no reason to carry a wide timing vector through the issuer solely to rank actions. The two-bin forecast remains a candidate for an auxiliary training target, particularly at producer return.

## What a bin predicts

For the consumer PC known at the event, label the first strictly future Fast gap issue within 1,024 cycles. A gap that has already issued cannot be helped by a new request at this event. It contributes no future issue to this label. We do not model a separate already-issued class. A complete horizon with no future gap has its own probability mass.

The [M12 state samples](../../analysis/indicator_state.py) give 60,000 training events and 120,000 test events per workload, sampled uniformly before labeling. Training uses the eight earlier windows. The eight later windows supply every test score below, including negative queries. Untyped fills and incomplete observation horizons are excluded. [Conditional timing errors](timing.md) use a different denominator and test sample.

Each model gets one depth-six regression tree with at least 128 training examples per leaf. All use the same 28 portable inputs, excluding explicit PC tags and the two value features. The cumulative distribution function (CDF) at a deadline gives the probability of a first gap by then. Each leaf stores K such probabilities as bytes, trained together by squared error. The last deadline is always 1,024. The residual probability gives the no-gap class. This shared tree keeps the probabilities ordered after rounding. A single deadline reduces to a binary gap predictor.

## How we score it

- **When** measures the mean Brier score at the same seven interior training deadlines for every K. If a deadline falls inside a coarse bin, use the training fraction through that deadline for the tap and bin. Smaller is better. This interpolation table is only needed to compare resolutions offline.
- **Gap** ranks the probability of a first gap anywhere within the horizon.
- **Budget** asks whether its lead covers observed service and 23, 24 or 34 cycles of other work at C, P or F. For each tap and bin, store the training fraction passing this screen as one byte. Multiply by the predicted bin mass, sum, and round to one byte. A direct binary tree instead learns the budget event from the same inputs.
- **Action** asks whether any [compact-path contribution](labels.md) is timely under observed service. This target can involve another consumer or another dynamic demand. We rank actions using each distribution's budget score and compare with a tree trained directly on action labels.

The three rankings use average precision (AP), with equal byte scores grouped together. Each scalar tree uses its own score to rank all three outcomes. Cross-target Brier columns in the CSV show the raw error from reusing that score without recalibration. The tables count event opportunities, with no deduplication across events, request queue or IPC credit.

Reproduce in the M12 environment after state sampling and label generation with `python analysis/indicator_bins.py`. Run `python analysis/test_indicator_bins.py` for boundary and integer decoding checks.
