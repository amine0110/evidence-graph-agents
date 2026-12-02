"""C2 results: metrics per model and condition, paired contrasts, and the H2a to H2d checks.

Uses the protocol's metric, component bootstrap (B = 2,000, seed 17), McNemar and loading code
(vendor/lcp_analyze.py). Two operating points, as in the protocol (PREREGISTRATION section 6):
argmax label, and the prior-matched threshold (per model, the (1 - pi) quantile of its R0
probabilities, pi = Dev label prior). Primary metric of the C2 design: DIS F1; macro F1 and
balanced accuracy are reported beside it.

Hypotheses (design note C2, frozen 2026-10-28), k = 1 confirmatory, k = 3 secondary:
  H2a  R3 - R2 on DIS F1, CI above 0 for at least 4 of 5 models
  H2b  gap closed = (R3 - R0) / (R5 - R0) >= 0.5, median over models; undefined for a model
       whose oracle gap R5 - R0 is not positive (reported, not imputed)
  H2c  L1_R3 (labels hidden) beats R0 and R2: both CIs above 0
  H2d  R4 - R3 reported (a finding, not a win condition)

  python analyze.py --raw ~/data/c2/raw --pack ~/data/c2/packs/c2.jsonl --lcp .../llm-context-protocol \
      --threshold prior --out results/c2_prior.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))
from lcp_analyze import ClusterBoot, ci, holm, load, mcnemar, metrics, weighted_metric  # noqa: E402

METRICS = ("f1_dis", "macro_f1", "bal_acc")
CONTRASTS = [  # (name, a, b): a - b, both (family, k)
    ("H2a R3-R2", ("R3", 1), ("R2", 1)), ("H2a R3-R2 k3", ("R3", 3), ("R2", 3)),
    ("R3-R0", ("R3", 1), ("R0", 0)), ("R5-R0", ("R5", 1), ("R0", 0)), ("R2-R0", ("R2", 1), ("R0", 0)),
    ("H2c L1_R3-R0", ("L1_R3", 1), ("R0", 0)), ("H2c L1_R3-R2", ("L1_R3", 1), ("R2", 1)),
    ("L1_R3-L1_R2", ("L1_R3", 1), ("L1_R2", 1)),
    ("H2d R4-R3", ("R4", 1), ("R3", 1)), ("H2d R4-R3 k3", ("R4", 3), ("R3", 3)),
    ("R1-R2 (future items)", ("R1", 1), ("R2", 1)),
    ("R3-R3n (relation field)", ("R3", 1), ("R3n", 1)), ("R3n-R2 (selection)", ("R3n", 1), ("R2", 1)),
    ("L2_R3-R3 (near-dups out)", ("L2_R3", 1), ("R3", 1)), ("L2_R2-R2", ("L2_R2", 1), ("R2", 1)),
    ("L2_R5-R5", ("L2_R5", 1), ("R5", 1)),
    ("L3_same-R0", ("L3_same", 1), ("R0", 0)), ("L3_other-R0", ("L3_other", 1), ("R0", 0)),
    ("L4-R0 (class prior)", ("L4", 0), ("R0", 0)),
    ("L5_R3-R3 (dates shuffled)", ("L5_R3", 1), ("R3", 1)), ("L5_R2-R2", ("L5_R2", 1), ("R2", 1)),
    ("L5_R5-R5", ("L5_R5", 1), ("R5", 1)),
]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raw", required=True)
    p.add_argument("--pack", required=True)
    p.add_argument("--lcp", required=True)
    p.add_argument("--threshold", choices=["argmax", "prior"], default="prior")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    items, df, _ = load(a.raw, [a.pack])
    models = sorted(df.model.unique())
    nodes = pd.read_parquet(Path(a.lcp) / "data/build/nodes.parquet")
    R = {"models": models, "threshold": a.threshold, "completeness": {}}
    for m in models:
        R["completeness"][m] = {"answered": int((df.model == m).sum()), "items": len(items)}
    if a.threshold == "prior":
        pi = float(nodes[nodes.split == "dev"].yi.mean())
        thr = {m: float(np.quantile(df[(df.model == m) & (df.family == "R0")].prob.dropna(), 1 - pi)) for m in models}
        df["yi_pred"] = (df.prob >= df.model.map(thr)).astype(int)
        R["prior_threshold"] = {"pi_dev": pi, "t_m": thr}

    # metrics per model, condition, k
    tab = []
    for (m, fam, k), g in df.groupby(["model", "family", "k"]):
        tab.append({"model": m, "family": fam, "k": k, "n": len(g), "n_no_context": int((g.n_context == 0).sum()),
                    **{x: v for x, v in metrics(g.yi.values, g.yi_pred.values, g.prob.values).items()
                       if x in ("acc", "macro_f1", "bal_acc", "f1_dis", "pred_dis_share", "auroc", "brier", "ece")}})
    tab = pd.DataFrame(tab)
    R["table"] = tab.to_dict("records")

    # paired contrasts on the same targets, component bootstrap
    con, pv = [], {}
    for m in models:
        d = df[df.model == m]
        piv = {(f, k): g.set_index("target_node") for (f, k), g in d.groupby(["family", "k"])}
        for name, A, Bk in CONTRASTS:
            if A not in piv or Bk not in piv:
                continue
            ga, gb = piv[A], piv[Bk]
            idx = ga.index.intersection(gb.index)
            ga, gb = ga.loc[idx], gb.loc[idx]
            y, comp = ga.yi.values, ga.component.values
            boot = ClusterBoot(comp)
            row = {"model": m, "contrast": name, "n": len(idx)}
            for met in METRICS:
                full = weighted_metric(met, y, ga.yi_pred.values, np.ones(len(y))) - weighted_metric(met, y, gb.yi_pred.values, np.ones(len(y)))
                draws = [weighted_metric(met, y, ga.yi_pred.values, w) - weighted_metric(met, y, gb.yi_pred.values, w)
                         for w in boot.weights()]
                row[met] = round(float(full), 4)
                row[f"{met}_ci"] = [round(x, 4) for x in ci(draws)]
            mc = mcnemar(ga.yi_pred.values == y, gb.yi_pred.values == y)
            row.update(mc)
            pv[(m, name)] = mc["p"]
            con.append(row)
    con = pd.DataFrame(con)
    R["contrasts"] = con.to_dict("records")

    # hypotheses
    H = {}
    c = con.set_index(["contrast", "model"])
    def above0(name, m):
        return (name, m) in c.index and c.loc[(name, m), "f1_dis_ci"][0] > 0
    H["H2a"] = {"models_with_ci_above_0": [m for m in models if above0("H2a R3-R2", m)],
                "pass": sum(above0("H2a R3-R2", m) for m in models) >= 4,
                "k3_models_with_ci_above_0": [m for m in models if above0("H2a R3-R2 k3", m)]}
    gaps = {}
    for m in models:
        o, r3 = c.loc[("R5-R0", m), "f1_dis"], c.loc[("R3-R0", m), "f1_dis"]
        gaps[m] = {"oracle_gap": o, "r3_gain": r3, "gap_closed": round(r3 / o, 3) if o > 0 else None}
    vals = [g["gap_closed"] for g in gaps.values() if g["gap_closed"] is not None]
    H["H2b"] = {"per_model": gaps, "median_over_defined": float(np.median(vals)) if vals else None,
                "n_defined": len(vals), "pass": bool(vals) and len(vals) == len(models) and float(np.median(vals)) >= 0.5}
    H["H2c"] = {m: {"vs_R0": above0("H2c L1_R3-R0", m), "vs_R2": above0("H2c L1_R3-R2", m)} for m in models}
    H["H2c"]["pass_models"] = [m for m in models if H["H2c"][m]["vs_R0"] and H["H2c"][m]["vs_R2"]]
    H["H2d"] = {m: {"f1_dis": c.loc[("H2d R4-R3", m), "f1_dis"], "ci": c.loc[("H2d R4-R3", m), "f1_dis_ci"]} for m in models}
    H["holm_h2a"] = holm({m: pv[(m, "H2a R3-R2")] for m in models})
    R["hypotheses"] = H

    # L6: how often graph selection picks the oracle's neighbour (descriptive)
    it = items.set_index("id")
    r3 = items[(items.family == "R3") & (items.k == 1)].set_index("target_node").ctx
    r5 = items[(items.family == "R5") & (items.k == 1)].set_index("target_node").ctx
    j = r3.index.intersection(r5.index)
    R["L6"] = {"targets": len(j), "r3_has_context": int(r3.loc[j].notna().sum()),
               "same_neighbour_as_oracle": int((r3.loc[j] == r5.loc[j]).sum())}

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(R, indent=1, default=float) + "\n")
    show = tab[tab.k.isin([0, 1])].pivot_table(index="family", columns="model", values="f1_dis").round(3)
    print(show.to_string())
    print(json.dumps(H, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
