"""Leakage-safe folds for the C1 relation model (design note section 3).

Five folds grouped by anchor (no anchor title in two folds), stratified so that every fold
gets a share of each stance class in each source (VLDBench and the supplementary opposing
set). Each fold also names an inner validation fold, used only to choose the loss weight.

Input: the DisStance v2.1 evaluation pairs (4,037 majority-labelled pairs) as a CSV with
pair_key, set, main_unique_id, anchor_title, candidate_title, mean_similarity, majority_label.
Writes frozen/folds.csv (pair_key, fold) and prints its SHA-256.
"""

import argparse
import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
SEED = 2026
K = 5


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pairs", required=True, help="eval_pairs.csv of DisStance v2.1")
    p.add_argument("--out", default=str(HERE / "frozen/folds.csv"))
    a = p.parse_args(argv)
    d = pd.read_csv(a.pairs)
    assert len(d) == 4037 and d.pair_key.is_unique, "expected the 4,037 pairs of DisStance v2.1"
    strata = d["set"] + "/" + d["majority_label"]
    folds = pd.Series(-1, index=d.index)
    for k, (_, test) in enumerate(StratifiedGroupKFold(K, shuffle=True, random_state=SEED)
                                  .split(d, strata, groups=d.main_unique_id)):
        folds.iloc[test] = k
    out = pd.DataFrame({"pair_key": d.pair_key, "fold": folds}).sort_values("pair_key")
    assert (out.fold >= 0).all()
    assert d.assign(fold=folds).groupby("main_unique_id").fold.nunique().max() == 1
    out.to_csv(a.out, index=False)
    print(d.assign(fold=folds).groupby(["fold", "set", "majority_label"]).size().unstack([1, 2]).fillna(0).astype(int))
    print("sha256", hashlib.sha256(Path(a.out).read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
