# Video A: multi-class violence from caption neighbours (design, 2026-12-15)

Status: fixed 2026-12-15 and logged in Notion before any result was computed. Results (2026-12-16): `results/video_a.json`, summarised in the Notion change log.

## Question

Can a new 4-second segment be labelled normal or with its violence type only by where its
caption lands in a graph of labelled caption segments, with no video model trained? This is
Matei's use case A and the "Normality / Warning / Alert" bands for video.

## Data (already produced by C3, nothing new to run on video)

- Units: the 24,808 caption nodes (`kind = caption`, 4 s each, Qwen3-VL-8B caption-v2) of the
  799 XD-Violence test clips in `~/data/XD-Violence/graphs/video/`.
- Segment label: the clip's class from its file name if at least half of the segment lies inside
  an annotated interval of `annotations.txt` (24 fps), otherwise normal. Clips with two classes
  give a two-label segment. Counts with this rule: normal 19,292; B4 riot 2,810; B1 fighting
  1,160; B6 car accident 542; G explosion 403; B2 shooting 189; B5 abuse 31; two-label 381.
- 14 violent clips looked unannotated: their `annotations.txt` entries keep the ".mp4" extension.
  Checked before any run; names are normalised, so the clips keep their intervals and are scored
  (the same bug in C3 `evaluate.py` was fixed on 2026-12-15).
- `clips.csv` and labels stay on the Mac. Only caption text and node ids go to the cluster for
  embedding.

## Reference graph and splits

- Cross-fitting on the test set, 5 folds grouped by source film or video (447 groups, at most
  10 clips each), so no segment is ever labelled from a segment of the same film. Same idea as
  the C1 group cross-fit.
- Secondary, label-light: reference graph built only from the 152 dev (training) clips with
  their clip-level labels (segments of label_A clips normal, other segments take the clip class).
  This uses no test label at all and shows the cost of weak labels.

## Embedding

Qwen3-Embedding-8B, same settings as C2 `embed.py`, normalised; cosine similarity. One job on
the lab SLURM cluster, outputs back to the Mac.

## Methods (no video training)

| Id | Method |
|---|---|
| M1 | kNN vote: class scores from the k nearest labelled segments, weighted by similarity |
| M2 | Per-class graphs (Matei's "one graph per class"): score per class = similarity to the nearest node of that class |
| M3 | Label propagation / graph cut on the kNN graph with few seeds: 5 and 20 labelled segments per class from the training folds, everything else unlabelled |
| M4 | Temporal smoothing of M1 over neighbouring segments of the same clip (precedes edges) |
| Z0 | Zero-shot control, no labels: similarity of each caption to a one-line text description of each class |
| V0 | Same as M1 on CLIP image embeddings of the segment frames instead of captions (is the caption the useful part?) |

k, the M3 graph degree and the smoothing width are chosen by inner cross-validation inside the
training folds, never on the held-out fold.

## Distance, bands and uncertainty

- D = 1 − similarity to the nearest normal reference segment.
- T1 and T2 are the 90th and 99th percentiles of D for normal segments of the training folds
  (fixed rule, set per fold). D < T1 normal, T1 ≤ D < T2 warning, D ≥ T2 alert.
- Uncertainty per segment: distance to the nearest labelled node and disagreement among the k
  neighbours (entropy of the vote).

## Measures

- Binary: frame-level AP of 1 − P(normal), computed with `c3_agents/evaluate.py`'s frame_ap
  code so it is directly comparable to S1 to S4 (S1 0.523, S3 0.443, S4 0.538 in
  `frozen/eval_final.json`). Clip-level AUROC as a sanity check only (S1 to S4 are at 0.95 to
  0.997, near ceiling).
- Multi-class: per-class segment AP, their mean over the six violence classes, and 7-class macro
  F1; B5 (31 segments) reported but flagged. Also fine-grained mAP at IoU 0.1 to 0.5 and their
  average with the VadCLIP evaluation code, so the numbers sit next to the trained methods
  (VadCLIP 24.70, LEC-VAD 35.14 average). Those methods are trained and ours is cross-fit on test
  labels, so the comparison is context, stated as such.
- Literature frame AP for training-free methods (LAVAD 62.01, EventVAD 64.04, Flashback 75.1) is
  computed over all test frames; we report ours with that standard computation too, next to the
  C3 frame_ap, after checking how C3's frame_ap differs from it.
- Bands: share of violent segments in warning or alert, share of normal segments in normal.
- Uncertainty: AUROC of the uncertainty signal for predicting errors; risk-coverage curve.
- Confidence intervals: bootstrap over clips (B = 2000), as in C3.

## Hypotheses (logged before results)

- HA1: M1 frame-level AP is at least S3's (0.443).
- HA2: M3 with 20 seeds per class reaches at least 90% of M1's mAP.
- HA3: the uncertainty signal predicts M1 errors (AUROC CI above 0.5).
- HA4 (secondary): the dev-only reference graph loses less than 0.05 frame AP against cross-fit.

## Prior work to credit (graph-cut search, 2026-12-15)

Training-free caption methods with neighbour refinement (LAVAD, CVPR 2024) or a caption bank
(Flashback, arXiv 2505.15205) give binary scores only; graph label propagation over snippets is
Zhong et al. (CVPR 2019, trained, binary); training-free label propagation with VLMs exists for
images (ECALP, arXiv 2412.18303). Fine-grained XD-Violence results all come from trained models.
Safe claim: first label-light, no-video-training method that assigns fine-grained XD-Violence
classes to segments through a graph of caption embeddings. NOVA (arXiv 2609.06360) must be read
before the claim is written. Notes: research_notes/PhD decision support framework novelty/graph_cut_video.md.

The cross-fit main setting is transductive on test labels: seed and reference segments are
never scored, and the paper says so.

## Steps

1. Export caption nodes (id, text) to a JSONL without labels; embed on the cluster.
2. Build segment labels and folds on the Mac (`labels.py`), check the 14 missing clips.
3. `run.py`: M1 to M4, bands and uncertainty, per fold.
4. `analyze.py`: measures, bootstrap, tables into `results/`.

## Decisions (Amine, 2026-12-15)

- Headline: cross-fit on test labels (5 folds by source film). Dev-only reference graph is the
  secondary, label-light check.
- T1/T2 at the 90th and 99th percentiles of D for normal training-fold segments.
- A segment is violent when at least half of it lies inside an annotated interval.
