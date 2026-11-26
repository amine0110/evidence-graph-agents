"""Ablation A3: a cascade instead of one model.

Step 1, Qwen3-Embedding-8B cosine: below a threshold the pair is not_related. Step 2, the
stance-only model (A2) labels the remaining pairs. For each test fold the threshold maximises
the F1 of "related" (any label but not_related) on the other four folds, using the cosine and
the gold labels only. Reads runs/<stance config>/fold<k>_seed<s>/preds.jsonl and writes the
same layout to runs/<out>.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pairs", required=True)
    p.add_argument("--folds", required=True)
    p.add_argument("--cosine", required=True)
    p.add_argument("--stance-runs", required=True, help="e.g. runs/qwen3_4b_stance")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    pairs = pd.read_csv(a.pairs).merge(pd.read_csv(a.folds), on="pair_key").set_index("pair_key")
    cos = pd.read_csv(a.cosine).set_index("pair_key").score.loc[pairs.index]
    rel = pairs.majority_label != "not_related"
    grid = np.round(np.arange(0.20, 0.91, 0.01), 2)

    def f1(t, m):
        pr = cos[m] >= t
        tp = (pr & rel[m]).sum()
        return 2 * tp / (pr.sum() + rel[m].sum())
    for k in range(5):
        tr = pairs.fold != k
        t = float(max(grid, key=lambda t: f1(t, tr)))
        for src in sorted(Path(a.stance_runs).glob(f"fold{k}_seed*")):
            d = pd.read_json(src / "preds.jsonl", lines=True)
            d["stance"] = np.where(cos.loc[d.pair_key].values < t, "not_related", d.stance)
            out = Path(a.out) / src.name; out.mkdir(parents=True, exist_ok=True)
            d[["pair_key", "stance"]].to_json(out / "preds.jsonl", orient="records", lines=True)
            run = json.loads((src / "run.json").read_text())
            (out / "run.json").write_text(json.dumps({**run, "task": "stance", "cascade_threshold": t,
                                                      "cascade_train_f1_related": round(float(f1(t, tr)), 4),
                                                      "stance_source": str(src)}, indent=1) + "\n")
        print(f"fold {k}: threshold {t}")


if __name__ == "__main__":
    main()
