# ATT&CK contamination probe and technique-mapping baselines

Analysis code for a project that set out to predict adversary behaviour from
MITRE ATT&CK and ended up testing whether a security language model had already
memorised the benchmark it gets scored on.

The scripts are numbered in the order they were written. Each prints its results
to stdout and writes the numbers it produces to `artifacts/`, so every figure
quoted below can be traced back to the run that produced it. There are no
notebooks and no hidden state.

## What came out of it

The original question was whether a model can learn which techniques a threat
group uses. It cannot, and the reason is in the data rather than the model. A
group's technique set in ATT&CK tracks how much has been published about that
group, not what the group does. Citations on a group's ATT&CK entry predict its
technique count at r = 0.724 (p = 3.3e-29), which is about half the variance,
while the age of the entry predicts nothing at all (r = -0.031, p = 0.69). A
baseline that ignores the group entirely and predicts the same 56 techniques
every time reaches macro F1 0.3693, and conditioning on the group's own
techniques does worse than that at every context size tested.

Reframing the task as technique mapping (given a procedure description, name the
technique) does work in domain, and the ladder from TF-IDF to frozen embeddings
plus pooled training data is worth +0.114 macro F1. That gain does not survive
leaving the domain, and the decomposition of why is more interesting than the
gain itself.

The result the project is actually built around is the contamination probe.
Foundation-Sec-8B finds ATT&CK text published before its training cutoff
measurably more familiar than text published after it, by 4.3 times the margin a
general-purpose model of the same size shows. The method used to establish that
does not depend on anything specific to ATT&CK and should work on any versioned
public taxonomy.

| result | evidence | status |
|---|---|---|
| ATT&CK prose is in the security pretraining corpus | Δ −0.5737, 95% CI [−0.652, −0.495] | holds |
| Group technique sets measure reporting volume, not behaviour | r = 0.724, r² = 0.524, n = 172 | holds |
| Representation gains do not transfer out of domain; data gains do | −0.085 vs +0.052 hF | holds |
| Selective classification is deployable | 0.890 accuracy at 46.8% coverage | holds |
| "Sibling exploitation" in hierarchical zero-shot evaluation | −0.026, CI [−0.167, +0.114] | **retracted** |

## Running things

Everything except `24_contamination_probe.py` runs on a laptop. Scripts resolve
the bundle path from their own location, so the working directory does not
matter.

```bash
python3 analysis/01_types.py          # start here
python3 analysis/split.py             # rebuild and verify the frozen split
python3 analysis/23_cv_winner.py      # the headline cross-validation
```

The contamination probe needs a GPU and refuses to start without an explicit
acknowledgement:

```bash
python3 analysis/24_contamination_probe.py --model Qwen/Qwen3-8B --i-am-on-a-gpu
python3 analysis/24_contamination_probe.py --model fdtn-ai/Foundation-Sec-8B --i-am-on-a-gpu
python3 analysis/31_compare_models.py
```

It also has a `--smoke` mode that exercises every code path on a 5 MB
random-weight model in a few seconds. That mode caught two bugs that would
otherwise have surfaced only after a two-hour model download, so it is worth
running after any change.

Dependencies: numpy, scipy, scikit-learn, and for the probe, torch, transformers
and accelerate. `transformers` is pinned to 4.56.1 because tokenisation affects
the loss values the probe compares.

## Frozen data partitions

Three artifacts are hashed and must not drift. Scripts that depend on them
verify the hash and fail rather than silently using a different split.

| artifact | sha256 (first 16) | what it fixes |
|---|---|---|
| `artifacts/split.json` | `1ce3883641906fa2` | group → train/val/test assignment |
| `artifacts/zeroshot_holdout.json` | `ecf98345c66346c8` | the 70 held-out zero-shot labels |
| pair fingerprint | `219fd4cdbe5074fe` | the 600 matched pairs both probe runs scored |

The split rule is stated in full in the docstring of `split.py` as nine numbered
constraints. The short version: groups are never divided, they are bucketed by
size so every split gets a mix of well-documented and barely-documented actors,
assignment inside a bucket is deterministic with no random seed, and the tiny
groups are kept rather than excluded because excluding them would bias the test
set toward heavily-reported actors.

Two constraints are worth calling out because they are easy to get wrong. Test
labels that have no training support are kept and scored as zeros rather than
dropped, since dropping them would inflate the number and make it incomparable.
And when extra training data is pooled in, a piece of malware may only be used
if none of the groups linked to it sit in val or test; shared tooling such as
Cobalt Strike and Mimikatz spans splits and is excluded entirely, which costs
59% of the tool examples.

## The dataset

4,628 examples, 498 labels, 172 groups. One example is one live
`intrusion-set --uses--> attack-pattern` relationship carrying a procedure
description.

ATT&CK stores exactly one relationship per (group, technique) pair, so the
number of examples a technique has and the number of groups it appears in are
the same number. That makes the label distribution unusually consequential:

| examples per technique | techniques | share of labels |
|---|---|---|
| 1 | 118 | 23.7% |
| 2 | 71 | 14.3% |
| 3–4 | 98 | 19.7% |
| 5–9 | 71 | 14.3% |
| 10–24 | 86 | 17.3% |
| 25+ | 54 | 10.8% |

Median 4 examples per label. The 118 singletons each come from a single group,
which means that under a group-disjoint split they land entirely on one side and
can be trained on or tested on but never both.

Three examples contained a link to their own label and 23 contained a bare
T-number. Both are redacted in `dataset.py`. The 947 examples that mention the
technique's name in plain prose are left alone, because that is the signal the
task is built on.

## Results

### In-domain, 5-fold group-disjoint cross-validation

|  | TF-IDF + group data | MiniLM + pooled data | delta |
|---|---|---|---|
| macro F1, sub-technique | 0.3610 ± 0.0256 | 0.4746 ± 0.0325 | +0.1136 ± 0.0227 |
| macro F1, parent | 0.4576 ± 0.0235 | 0.5543 ± 0.0216 | +0.0967 ± 0.0252 |
| micro F1 (accuracy) | 0.6009 ± 0.0330 | 0.6510 ± 0.0396 | +0.050 |
| hierarchical hF, macro | 0.4465 ± 0.0199 | 0.5483 ± 0.0219 | +0.102 |
| tactic Jaccard | 0.7601 ± 0.0257 | 0.7945 ± 0.0215 | +0.034 |

Positive in all five folds. Closure eligibility is recomputed per fold; reusing
the frozen split's eligibility inside cross-validation would pool each fold's
own test-group software straight into its training set.

The per-bin breakdown matters more than the headline. Labels with no training
examples score exactly zero and labels with one score 0.038, so more than half
the label space contributes almost nothing to the macro average. Restricted to
the 98 labels with at least ten training examples, which cover two thirds of the
test set, macro F1 is 0.589.

### Out of domain

Evaluated on 678 rows from Security-TTP-Mapping, with zero exact or near
duplicate overlap against the training data (verified in `16_ood_dataset.py`).

|  | in-domain hF | out-of-domain hF |
|---|---|---|
| TF-IDF + group data | 0.6291 | 0.3344 |
| TF-IDF + pooled data | 0.6781 | **0.4033** |
| MiniLM + group data | 0.6582 | 0.2661 |
| MiniLM + pooled data | **0.7033** | 0.3015 |

The two levers separate cleanly. Pooling more data gains 0.052 hF out of domain.
Switching to frozen embeddings loses 0.085. The configuration that wins in
domain is not the one that wins outside it, and the best out-of-domain cell is
TF-IDF on pooled data, which a two-model comparison would never have tested.

Out-of-domain text is 49 words at the median against 14 in domain, so length was
the obvious suspect. Splitting into sentences and predicting per sentence
recovers 2% of the gap, which rules that out.

### Calibration and selective classification

The classifier's confidence tracks how much training data a label had (Spearman
0.423), but it is overconfident by +0.38 on labels with a single example, which
is precisely where a fallback would need to fire. That is why the kNN fallback
failed: tuned on validation it selected a threshold of 0.00 in three of four
configurations, meaning it never fell back at all. No global confidence
threshold can separate "this label is rare" from "this example is genuinely
ambiguous".

Abstention works where the fallback did not. Thresholds are chosen on the
validation set and applied unchanged to test:

| target coverage | threshold | actual coverage | accuracy |
|---|---|---|---|
| 20% | 0.977 | 19.5% | 0.971 |
| 30% | 0.949 | 28.2% | 0.955 |
| 50% | 0.800 | 46.8% | 0.890 |
| 100% | — | 100% | 0.653 |

Mean accuracy differs from a test-derived curve by 0.003 and coverage lands
within 0.036 of target, so the thresholds transfer. ECE 0.068, MCE 0.175.

### Contamination probe

The probe compares each model's mean per-token loss on ATT&CK procedure text it
could have seen against text published after its cutoff, then compares those two
differences.

Exposure is established by diffing published releases rather than reading date
fields. A relationship's `modified` timestamp is bulk re-stamped on every
release, so all pre-2025 records in v19.2 carry a 2026 date and dates say
nothing about whether the text has changed. Foundation-Sec-8B's stated cutoff is
2025-04-10. Release v16.1 shipped 2024-11-12 and v17.0 shipped 2025-04-22,
twelve days after that cutoff, so v16.1 is the last release the model could have
crawled.

| cohort | definition | n |
|---|---|---|
| SEEN | present in v16.1, text unchanged in v19.2 | 13,569 |
| UNSEEN | absent from v16.1 | 3,336 |
| CHANGED | present but text differs; excluded as ambiguous | 231 |

Records are matched into pairs on the same technique and source type with length
within 30%, which removes technique difficulty as a confound because both
members of a pair describe the same behaviour. 2,374 such pairs exist across 305
techniques, with a residual length gap of 0.84 words.

| probe | unit | Foundation-Sec-8B | Qwen3-8B |
|---|---|---|---|
| P1 loss, all pairs | mean per-token loss | −0.7475 (p 3.1e-46) | −0.1737 (p 7.6e-04) |
| P4 loss, held-out labels | mean per-token loss | −0.8733 (p 4.4e-15) | −0.2546 (p 0.032) |
| P2 verbatim continuation | token overlap | +0.0266 (p 0.107) | +0.0265 (p 0.138) |
| P3 identifier recall | exact-ID accuracy | +0.0025 (p 0.896) | 0.0000 (p 1.000) |

```
D(Foundation-Sec-8B) − D(Qwen3-8B) = −0.5737
95% CI [−0.6519, −0.4949], 10,000 paired bootstrap draws over 600 pairs
```

Recency is the obvious confound, since UNSEEN text is newer by construction.
SEEN spans 2017 to 2024 at more than a thousand records a year and was fully
available to both models, so the trend across it measures drift directly: +0.008
loss per year, p = 0.789. Over the roughly two-year gap that predicts +0.015
against an observed −0.748, so recency accounts for about 2%. Stratifying the
paired difference by each pair's year gap gives −0.63, −0.84, −0.66 and −0.93,
which is flat rather than growing with the gap.

P2 and P3 are both null, and that shapes how the result should be read. The
model has not memorised a mapping from text to technique identifier and does not
reproduce ATT&CK prose verbatim. It finds the text distributionally
unsurprising. Its raw identifier recall is 2.7 times Qwen's and is equal on SEEN
and UNSEEN, so the security pretraining delivers real capability alongside the
contamination.

The general-purpose control shows a significant gap of its own, which is the
evidence that this is structural rather than a data-handling failure by anyone.
ATT&CK prose is quoted in vendor blogs, conference talks and training material,
so any large security corpus absorbs it. The contribution is the method, not an
accusation.

## A retracted result

An earlier version of this work reported that roughly a third of apparent
zero-shot performance came from "sibling exploitation", meaning the model
scoring well on a held-out technique because related techniques stayed in
training. Measured on hierarchical F that read 37%. On exact match it read 18%.

Both figures are artifacts of label granularity. The 18 labels that qualified as
fully isolated turned out to be 17 parent-level techniques and one
sub-technique. That is structural rather than coincidental: a sub-technique only
qualifies as isolated if its parent has no training support, and parents are
usually well supported, so the isolation filter was selecting for coarse-grained
labels.

Parent-level labels are genuinely harder to match by description, by +0.1478
with a confidence interval of [+0.033, +0.266]. Comparing parent labels against
parent labels, the isolation effect is −0.0264 with an interval of [−0.167,
+0.114], which does not exclude zero.

What survives is the confound itself, and it generalises: any zero-shot
evaluation that filters a taxonomy for "isolated" labels will silently select
for coarse ones, and the resulting drop will look like a finding.

## Known limits

The contamination differential is a single comparison between two models, one
from each architecture family. Replication across more security-pretrained
models is what would establish whether it is characteristic or specific to
Foundation-Sec-8B.

The tightest recency control did not run. Only nine matched pairs shared a
publication year, below the threshold of ten, so the same-year comparison was
skipped for both models and the gradient and gap-stratified controls carried the
argument instead.

Identifier recall was logged per technique so that individually contaminated
labels could be excluded from later evaluation. No label was flagged by both
models, so there is nothing to exclude.

The zero-shot description baseline shares an encoder with the supervised model
and does naive whole-description matching, which makes it a weak bar. Anything
that clears it has not necessarily cleared a strong one.

## Script index

| file | what it does |
|---|---|
| `attack.py` | shared loader: id maps, adjacency, deprecation filter |
| `dataset.py` | Task A extraction and the text-cleaning policy |
| `split.py` | the frozen split; rules R1–R9 in the docstring |
| `pooled.py` | pooled training sets A, B and C under group closure |
| `zeroshot.py` | zero-shot holdout rules H1–H5, enforced as assertions |
| `exposure.py` | SEEN/UNSEEN cohorts built by diffing ATT&CK releases |
| `metrics.py` | hierarchical partial-credit metrics |
| `minhash.py` | MinHash and LSH, no external dependency |
| `embed.py` | frozen-encoder embedding with an on-disk cache |
| `version_map.py` | v12 to v19.2 identifier mapping via stable STIX ids |
| `baselines.py` | scoring helpers for the predictability experiments |
| `01`–`05` | schema exploration: types, fields, edges, ids, counts |
| `06`–`10` | is group behaviour predictable? (it is not) |
| `11`–`12` | CALDERA profiles; Task A example count |
| `13`–`16` | label distribution, near duplicates, first baseline, OOD set |
| `17`–`19` | cross-validation, pooled sets, frozen embeddings |
| `20`–`23` | embeddings on pooled data, calibration, zero-shot setup, CV |
| `24`, `31` | contamination probe (GPU) and cross-model comparison |
| `25`–`30` | holdout revision, description baseline, provenance fixes, OOD |
| `32`–`34` | depth analysis, the OOD 2×2, artifact consolidation |
