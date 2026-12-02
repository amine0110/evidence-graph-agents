"""Exploratory, added after the C2 runs: threshold-free paired AUROC contrasts.

Why: at the prior-matched threshold (set on R0) any context pushes P(DIS) up, so the models
label 90 to 100% of targets DIS and DIS F1 lands near the all-DIS value; at argmax they label
almost nothing DIS. AUROC of P(DIS) does not depend on a threshold, so it says whether a
condition ranks targets better. Same component bootstrap (B = 2,000, seed 17) as analyze.py.
Not part of the frozen decision rules; reported as exploratory.

  python auroc_contrasts.py --raw ~/data/c2/raw --pack ~/data/c2/packs/c2.jsonl --out results/c2_auroc.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))
from lcp_analyze import ClusterBoot, ci, load  # noqa: E402
from analyze import CONTRASTS  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raw", required=True)
    p.add_argument("--pack", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    _, df, _ = load(a.raw, [a.pack])
    rows = []
    for m in sorted(df.model.unique()):
        d = df[df.model == m]
        piv = {(f, k): g.set_index("target_node") for (f, k), g in d.groupby(["family", "k"])}
        for name, A, Bk in CONTRASTS:
            if A not in piv or Bk not in piv:
                continue
            idx = piv[A].index.intersection(piv[Bk].index)
            ga, gb = piv[A].loc[idx], piv[Bk].loc[idx]
            y, sa, sb = ga.yi.values, ga.prob.values, gb.prob.values
            full = roc_auc_score(y, sa) - roc_auc_score(y, sb)
            draws = []
            for w in ClusterBoot(ga.component.values).weights():
                keep = w > 0
                if len(set(y[keep])) < 2:
                    continue
                draws.append(roc_auc_score(y[keep], sa[keep], sample_weight=w[keep])
                             - roc_auc_score(y[keep], sb[keep], sample_weight=w[keep]))
            rows.append({"model": m, "contrast": name, "n": len(idx), "auroc_a": round(roc_auc_score(y, sa), 4),
                         "auroc_b": round(roc_auc_score(y, sb), 4), "diff": round(float(full), 4),
                         "ci": [round(x, 4) for x in ci(draws)]})
        print(m, flush=True)
    out = pd.DataFrame(rows)
    Path(a.out).write_text(json.dumps(out.to_dict("records"), indent=1) + "\n")
    out["ci_above_0"] = out.ci.str[0] > 0
    out["ci_below_0"] = out.ci.str[1] < 0
    print(out[out.contrast.isin(["H2a R3-R2", "H2a R3-R2 k3", "R3-R0", "R2-R0", "R5-R0", "H2d R4-R3",
                                 "R3-R3n (relation field)", "H2c L1_R3-R2", "L4-R0 (class prior)",
                                 "L5_R5-R5", "L3_other-R0"])]
          [["contrast", "model", "auroc_a", "auroc_b", "diff", "ci"]].to_string(index=False))


if __name__ == "__main__":
    main()
