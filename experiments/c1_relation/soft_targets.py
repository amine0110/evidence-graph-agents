"""Build the inputs of ablation A5 and the robustness check from DisStance v2.1 on Hugging Face.

frozen/soft_targets.csv  pair_key + the share of annotator votes for each stance label (A5).
                         Votes other than the four labels (e.g. dismissed) are dropped; a pair
                         with no remaining vote keeps a one-hot majority label.
frozen/unanimous.csv     pair_key of the released unanimous configs (robustness subset).
"""
import argparse
from pathlib import Path

import pandas as pd
from datasets import load_dataset

LABELS = ["supporting", "against", "undetermined", "not_related"]
REPO, REV = "AI4Debunk/DisStance-Similarity-Dataset", "v2.1"
HERE = Path(__file__).resolve().parent


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pairs", required=True)
    a = p.parse_args(argv)
    pairs = pd.read_csv(a.pairs)
    long = pd.concat([load_dataset(REPO, c, split="train", revision=REV).to_pandas()
                      for c in ("vldbench_annotations_long", "supplementary_opposing_annotations_long")])
    long["pair_key"] = long.main_unique_id.astype(str) + "_" + long.db_unique_id.astype(str)
    print("vote values:", long.related.value_counts().to_dict())
    votes = long[long.related.isin(LABELS)]
    soft = pd.crosstab(votes.pair_key, votes.related).reindex(columns=LABELS, fill_value=0)
    soft = soft.div(soft.sum(1), axis=0).reindex(pairs.pair_key)
    missing = soft.isna().any(axis=1)
    for k, lab in zip(pairs.pair_key[missing.values], pairs.majority_label[missing.values]):
        soft.loc[k] = [float(l == lab) for l in LABELS]
    soft.columns = [f"p_{c}" for c in LABELS]
    soft.round(5).reset_index().to_csv(HERE / "frozen/soft_targets.csv", index=False)
    agree = (soft.idxmax(axis=1).str[2:].values == pairs.majority_label.values).mean()
    print(f"soft targets: {len(soft)} pairs, {missing.sum()} one-hot fallbacks, argmax = majority on {agree:.3f}")

    keys = set()
    for c in ("vldbench_unanimous", "supplementary_opposing_unanimous"):
        u = load_dataset(REPO, c, split="train", revision=REV).to_pandas()
        keys |= set(u.main_unique_id.astype(str) + "_" + u.db_unique_id.astype(str))
    un = pairs[pairs.pair_key.isin(keys)][["pair_key"]]
    un.to_csv(HERE / "frozen/unanimous.csv", index=False)
    print(f"unanimous: {len(un)} of {len(pairs)} pairs")


if __name__ == "__main__":
    main()
