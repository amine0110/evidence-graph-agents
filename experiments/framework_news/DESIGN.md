# News: fake, new or normal against a past-only graph (design, 2026-12-16)

Status: fixed 2026-12-16 (Amine) and logged in Notion before any result; one amendment (thresholds), also logged before any result.

## Question

The news use case of the framework (call with Matei, 2026-12-10, task 5). Each arriving headline is
compared with the archive of earlier headlines whose labels are known. Close to known items, it
takes their label (likely fake or likely normal); far from everything, it is **new** and goes to the
human without a verdict. A close earlier item with a much older date marks a **recycled** story.
Near-duplicates arriving together are grouped into **trends**, so the reader sees each story once.

## Data (all from C2, nothing new to label)

- Stream: the 2,540 dated Eval nodes of the C2 graph (LLM context protocol v2.1 build), in date
  order, a day at a time; the archive at day t = Eval nodes of earlier days with their labels
  (`yi`, 1 = disinformation, 72%), as in C2. Dates run from 2023-05 to 2024-09, most in
  2024-05 to 2024-08.
- Dev: the 185 dated Dev nodes, graph-disjoint, own archive inside Dev; used only to choose k and
  the thresholds.
- Embeddings: the C2 Qwen3-Embedding-8B vectors (`~/data/c2/emb_qwen3.npz`, query prompt for the
  arriving item, no prompt for archive items), clean titles.
- Edges: the C2 C1-labelled edges (`~/data/c2/edges.csv`, cross-fitted DeBERTa, top-50 pools).
- Human relations: the DisStance pairs in the build (`edges.parquet`): 976 pairs judged related
  (supporting, undetermined or opposing); 503 of them link items more than 30 days apart.

## Methods

| Id | Output |
|---|---|
| N1 | P(fake) = similarity-weighted vote of the k nearest archive items (embeddings) |
| N2 | Same vote over archive items the C1 model calls related (supporting or undetermined), weighted by predicted similarity x stance probability; no related item gives no vote (falls back to the archive prior) |
| N0 | Archive prior (share of fakes in the archive so far), the no-information baseline |

k from {1, 5, 10, 20, 50} by AUROC on the Dev stream (ties to the smaller k).

Comparison with C2 (same 1,668 targets, same AUROC bootstrap): the five LLMs without context (R0)
and with the nearest earlier neighbour and its label shown (R2). C2 found that the neighbour helps
the LLM mainly through its label; N1 asks how much of that is the label alone, with no LLM.

## Distance, bands and decision

- D = 1 - cosine similarity to the nearest archive item.
- T1 and T2 = 90th and 99th percentiles of D over the items of earlier days in the stream (no
  labels used; Dev values until 100 items have been seen). Amended before any result: Dev has
  only 185 items, so its nearest-neighbour distances are larger than in Eval and Dev thresholds
  would put almost no Eval item in the new band.
- Band: D < T1 known (output the N1 label with its vote share), T1 <= D < T2 drifting (output the
  label, flagged), D >= T2 new (no label: "new, needs a human look").
- Uncertainty: D and the entropy of the N1 vote.
- Recycled: the nearest archive item has cosine >= S and is more than 30 days older, where S is
  the similarity that best separates human-related from unrelated pairs on Dev (Youden). Reported
  with the share of fakes among recycled items.
- Trends: items of the 6 days before (C1 edges exist only towards strictly earlier days, so same-day
  items are not linked) linked by C1 related edges with predicted
  similarity >= 0.5 form one story (connected components); the reader sees one item per story.

## Measures

- Fake vs not: AUROC and Brier of N1, N2, N0; AUROC difference with each LLM's R0 and R2.
- New: does D find items without a related precedent? Reference = human relations: an annotated
  item has a precedent if a human judged an earlier item related. AUROC of D on the annotated
  items that have at least one earlier annotated candidate.
- Decision with abstention: error of the N1 label per band; risk-coverage curve and AURC for D and
  vote entropy as abstention signals.
- Recycled: precision and recall against human-related pairs more than 30 days apart, on
  annotated items.
- Trends: share of items hidden as duplicates; pair precision of the stories against human
  relations; share of the minority class (not fake) among shown items vs all items (rare items kept).
- Bootstrap over items, B = 2,000, seed 17 (as C2).

## Hypotheses (logged before results)

- HN1: N1 AUROC is at least each LLM's R0 AUROC (CI of the difference not entirely below 0), for at
  least 4 of 5 models.
- HN2: D separates items without a human-related precedent (AUROC CI above 0.5).
- HN3: abstaining on the new band helps: the N1 error rate in the new band is above the known band
  (CI of the difference above 0).
- Exploratory, no threshold: N2 vs N1, recycled precision and recall, trend compression.

## Steps

1. `stream.py`: past-only neighbours, N0 to N2, D, bands, recycled flag, stories (Mac).
2. `analyze.py`: measures, LLM comparison from the C2 raw outputs, bootstrap, `results/news.json`.

No GPU needed: embeddings and C1 edges exist.
