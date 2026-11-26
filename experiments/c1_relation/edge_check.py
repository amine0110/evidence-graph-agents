"""Score the cross-fitted edge models on the pairs they never saw.

Each cross-fit model k predicts the pairs touching title group k. A pair is scored twice: once
with the model of its anchor's group, once with the model of its candidate's group (equal when
both titles share a group). Prints macro F1, per-class F1 and Pearson for both, next to the
C1 B2 numbers in results/c1_full.json, so a drop from removing about 20% of training pairs
is visible. Not a C1 hypothesis test, only a check of the models used to build the C2 graph.

  python edge_check.py --pairs .../eval_pairs.csv --runs ~/data/c1_relation/edge/runs
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import f1_score

LABELS = ["supporting", "against", "undetermined", "not_related"]
HERE = Path(__file__).resolve().parent


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pairs", required=True)
    p.add_argument("--runs", required=True)
    p.add_argument("--out", default=str(HERE / "results/c1_edge_check.json"))
    a = p.parse_args(argv)
    pairs = pd.read_csv(a.pairs).set_index("pair_key")
    g = pd.read_csv(HERE / "frozen/crossfit_pairs.csv").set_index("pair_key")
    preds = {k: pd.read_json(Path(a.runs) / f"crossfit_g{k}" / "preds.jsonl", lines=True).set_index("pair_key")
             for k in range(10)}
    res = {}
    for side in ("g_anchor", "g_candidate"):
        d = pd.DataFrame([preds[int(g.loc[pk, side])].loc[pk] for pk in pairs.index], index=pairs.index)
        f1 = f1_score(pairs.majority_label, d.stance, labels=LABELS, average=None, zero_division=0)
        res[side] = {"macro_f1": round(float(f1.mean()), 4), **{f"f1_{l}": round(float(v), 4) for l, v in zip(LABELS, f1)},
                     "pearson": round(float(pearsonr(pairs.mean_similarity, d.similarity)[0]), 4)}
    full = json.loads((HERE / "results/c1_full.json").read_text())["systems"].get("deberta_v3_large_joint")
    res["c1_b2_reference"] = full
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "c1_b2_reference"}, indent=1))


if __name__ == "__main__":
    main()
