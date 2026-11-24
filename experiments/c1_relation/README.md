# c1_relation

Relation model for the evidence graph (thesis contribution C1): one small language model with
LoRA adapters predicts, for a pair of news titles, a graded similarity (0 to 1) and a stance
(supporting, against, undetermined, not_related). Trained and evaluated on DisStance v2.1
(4,037 majority-labelled pairs) with five folds grouped by anchor title.

| File | Role |
| --- | --- |
| `folds.py` | builds `frozen/folds.csv` (anchor-grouped, stratified by source and stance) |
| `train.py` | trains one fold (joint, similarity-only or stance-only; LoRA decoder or the DeBERTa baseline) and predicts the held-out pairs |
| `tasks.py` | task lists for the job array; chooses the loss weight lambda on the inner folds |
| `evaluate.py` | pools the out-of-fold predictions, scores them against the zero-shot baselines, checks H1a to H1c |
| `slurm/train.sbatch` | SLURM job array, one training run per element |

The pairs file (`eval_pairs.csv`) is built from the Hugging Face dataset
AI4Debunk/DisStance-Similarity-Dataset (tag v2.1) by the evaluation kit of that dataset; it is
not stored here. `frozen/folds.csv` holds only pair keys and fold numbers
(SHA-256 41717c2b9ace19e208bd5d5f2faf1d228c432028aa75fb61e4035dd0a19bfea7).
