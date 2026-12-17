# Decision agent: options, "I don't know" and the whole-video summary (design, 2026-12-16)

Status: draft for Amine's review. Fixed in Notion before any result is computed.

## Question

Framework tasks 6 and 7 (call with Matei, 2026-12-10). The last step of the framework does not give
one verdict. For each item it gives a **set of options** (the labels that remain plausible), each
with its evidence (the nearest labelled items behind it), or says **"I don't know"**; for a video it
also gives a **summary of the whole clip** (how much is violent, how strong, where the peaks are).
The human decides. This step adds no new model: it is computed from the scores already produced by
Video A (`framework_video_a`, M4 smoothed vote, 7 classes) and News (`framework_news`, N1 vote,
2 classes), so both domains go through the same procedure.

Both use cases showed that distance ranks items well but two fixed thresholds do not make usable
bands. The decision step therefore uses calibrated procedures with a stated target instead of
fixed cut-offs.

## Options: conformal prediction sets

- Split conformal prediction with the score 1 - (vote share of the true class); target coverage
  90% (alpha = 0.10). A label enters the set if its vote share is at least the calibrated cut-off.
- Set of one label: the system proposes that option. Set of two or more: it presents those options
  unranked with their evidence. Empty set or all labels: "I don't know".
- Calibration, never on the scored items:
  - Video A: for each held-out fold, the cut-off is set on the cross-fit scores of the other four
    folds (each of those was itself scored by a model that never saw it).
  - News: past-only, the cut-off at day t is set on the items of earlier days; the first 20% of the
    stream is the warm-up and is not scored.
- Two-label video segments count as covered if the set contains either label.

## Class-by-class sets (added 2026-12-17, before any result)

Marginal 90% coverage can hide rare classes. Class-conditional (Mondrian) sets: for each class c the
cut-off is the conformal quantile of 1 - P(c) over calibration items whose true labels include c;
c enters the set if 1 - P(c) is at most that cut-off. Same calibration splits. HD4: every class
reaches coverage of at least 0.88 in both domains; the cost is reported as set size and the share
of "I don't know" against the marginal sets.

## "I don't know" at a chosen coverage

- Selective prediction: the system answers on the share c of items it is surest about and abstains
  on the rest; c = 80%, the threshold on vote entropy set like the conformal cut-off (other folds,
  or earlier days).
- Reported against distance D as the alternative signal.

## Whole-video summary (Video A only)

Per clip, from the held-out segment scores: share of segments whose top label is violent; peak
intensity = highest 1 - P(normal) over the clip; peak time. Compared with the truth: annotated share
of violent time, and whether the peak segment lies inside an annotated interval.

## Evidence

Each option is shown with the three nearest reference items that carry that label (their captions
or headlines and, for news, their dates). This is part of the output, not a measured result.

## Measures

- Options: empirical coverage, mean set size, share of single-label sets, share of "I don't know",
  per domain; coverage per class (are rare classes covered?).
- Abstention: error on answered items at 80% target coverage vs error at full coverage; realised
  coverage; AURC for entropy and for D.
- Summary: Spearman correlation of predicted and true violent share over the 799 clips; share of
  violent clips whose peak lies inside an annotated interval; clip AUROC of peak intensity.
- Bootstrap: over clips (Video A, B = 2,000, seed 2026) and over components (News, B = 2,000,
  seed 17), as in the two use cases.

## Hypotheses (logged before results)

- HD1: the option sets are valid: empirical coverage within 2 points of 90% in both domains.
- HD2: abstaining helps: error on answered items at 80% coverage is below the full-coverage error
  (CI of the difference below 0) in both domains.
- HD3: the whole-video share tracks the truth: Spearman correlation CI above 0.5.
- Exploratory: coverage of rare classes (shooting, abuse), set sizes, peak localisation.

## Steps

`decision.py` reads `~/data/video_a/scores.npz`, the Video A segments and the news stream scores,
and writes `results/decision.json`. The news script also writes its per-item scores
(`~/data/news/items.csv`) so this step can read them; no other change to the use cases.
