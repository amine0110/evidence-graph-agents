"""Task lists for the cluster job array, and the choice of lambda on the inner folds.

  python tasks.py inner  --backbone google/gemma-4-E4B --name gemma4e4b > tasks_inner.txt
  python tasks.py select --runs runs_inner --name gemma4e4b         # prints the chosen lambda
  python tasks.py final  --backbone google/gemma-4-E4B --name gemma4e4b --lam 1 > tasks_final.txt

Fixed before any run (2026-11-24): epochs 3, learning rate 2e-4, batch 16, LoRA r 16; only
lambda is tuned, over {0.5, 1, 2}, with seed 0 on the inner folds; the chosen lambda maximises
the mean over the five inner folds of (stance macro F1 + similarity Pearson) / 2. The final
runs use seeds 0, 1, 2 for the joint model and for the similarity-only (A1) and stance-only
(A2) models. B2 (DeBERTa-v3-large, full fine-tuning, learning rate 1e-5) uses the same folds.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import f1_score

LAMBDAS = (0.5, 1.0, 2.0)
LABELS = ["supporting", "against", "undetermined", "not_related"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("mode", choices=["inner", "select", "final", "deberta"])
    p.add_argument("--backbone")
    p.add_argument("--name", required=True)
    p.add_argument("--lam", type=float)
    p.add_argument("--runs")
    p.add_argument("--pairs")
    p.add_argument("--extra", default="", help="extra train.py arguments, e.g. --grad-ckpt")
    a = p.parse_args(argv)
    if a.mode == "inner":
        for lam in LAMBDAS:
            for k in range(5):
                print(f"runs_inner/{a.name}_lam{lam}/fold{k}_seed0 --backbone {a.backbone} --task joint --lam {lam} --fold {k} --seed 0 --inner {a.extra}".rstrip())
    elif a.mode == "final":
        for task in ("joint", "sim", "stance"):
            for s in range(3):
                for k in range(5):
                    print(f"runs/{a.name}_{task}/fold{k}_seed{s} --backbone {a.backbone} --task {task} --lam {a.lam} --fold {k} --seed {s} {a.extra}".rstrip())
    elif a.mode == "deberta":
        for s in range(3):
            for k in range(5):
                print(f"runs/{a.name}_joint/fold{k}_seed{s} --backbone microsoft/deberta-v3-large --encoder --lr 1e-5 --task joint --lam 1.0 --fold {k} --seed {s}")
    else:
        pairs = pd.read_csv(a.pairs).set_index("pair_key")
        score = {}
        for lam in LAMBDAS:
            vals = []
            for k in range(5):
                f = Path(a.runs) / f"{a.name}_lam{lam}" / f"fold{k}_seed0" / "preds.jsonl"
                d = pd.read_json(f, lines=True).set_index("pair_key")
                y = pairs.loc[d.index]
                mf1 = f1_score(y.majority_label, d.stance, labels=LABELS, average="macro", zero_division=0)
                vals.append((mf1 + pearsonr(y.mean_similarity, d.similarity)[0]) / 2)
            score[lam] = round(float(np.mean(vals)), 4)
        best = max(score, key=score.get)
        print(json.dumps({"scores": score, "chosen_lambda": best}))


if __name__ == "__main__":
    main()
