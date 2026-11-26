"""Score the C1 relation models against the zero-shot baselines (design note sections 1 and 7).

Each configuration is a folder runs/<config>/ holding fold<k>_seed<s>/preds.jsonl for the five
test folds and three seeds. Predictions of the five folds are pooled, so every one of the
4,037 pairs is predicted by a model that never saw its anchor. Metrics are computed per seed
and reported as the mean over seeds with the range. 95% intervals bootstrap whole anchors
(2,000 resamples, seed 2026); a difference between two systems is the seed-averaged difference
recomputed on every resample.

Hypotheses (frozen 2026-10-28):
  H1a  stance: lower CI bound of (ours - Gemma 4 12B zero-shot) macro F1 > -0.02
  H1b  similarity: Pearson >= 0.91 (the best embedding, Qwen3-Embedding-8B, is the reference)
  H1c  joint vs stance-only: F1 gain with CI above 0 on against or undetermined, no loss on the other
       (read as: the other class's CI is not entirely below 0)
  H1d  throughput >= 5x Gemma 4 12B (measured separately)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import cohen_kappa_score, f1_score

LABELS = ["supporting", "against", "undetermined", "not_related"]
SEED, B = 2026, 2000


def stance(y, p):
    f = f1_score(y, p, labels=LABELS, average=None, zero_division=0)
    return {"accuracy": float(np.mean(y == p)), "macro_f1": float(f.mean()), "kappa": float(cohen_kappa_score(y, p)),
            **{f"f1_{c}": float(v) for c, v in zip(LABELS, f)}}


def sim(y, p):
    return {"pearson": float(pearsonr(y, p)[0]), "spearman": float(spearmanr(y, p)[0]), "mae": float(np.mean(np.abs(y - p)))}


def load_config(folder, keys):
    """{seed: DataFrame indexed by pair_key with similarity, stance} over the five folds."""
    seeds = {}
    for f in sorted(Path(folder).glob("fold*_seed*/preds.jsonl")):
        s = int(f.parent.name.split("seed")[1])
        seeds.setdefault(s, []).append(pd.read_json(f, lines=True))
    out = {}
    for s, parts in seeds.items():
        d = pd.concat(parts).set_index("pair_key")
        if len(d) != len(keys) or not d.index.is_unique:
            print(f"  {folder} seed {s}: {len(d)} of {len(keys)} pairs, skipped")
            continue
        out[s] = d.loc[keys]
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pairs", required=True)
    p.add_argument("--runs", required=True, help="folder with one subfolder per configuration")
    p.add_argument("--baselines", required=True, help="disstance_v2/preds of the zero-shot evaluation")
    p.add_argument("--out", required=True)
    p.add_argument("--subset", default=None, help="CSV with pair_key: score only these pairs (e.g. frozen/unanimous.csv)")
    a = p.parse_args(argv)
    pairs = pd.read_csv(a.pairs).set_index("pair_key")
    keys = pairs.index.tolist()
    ys, yc = pairs.mean_similarity.values, pairs.majority_label.values
    groups = pairs.main_unique_id.values

    systems = {}  # name -> list over seeds of (sim array or None, stance array or None)
    base = Path(a.baselines)
    g12 = pd.read_json(base / "llm_stance_gemma4-12b.jsonl", lines=True).set_index("pair_key").prediction
    systems["Gemma 4 12B zero-shot"] = [(None, g12.loc[keys].values)]
    e4b = pd.read_json(base / "llm_stance_gemma4-e4b.jsonl", lines=True).set_index("pair_key").prediction
    systems["Gemma 4 E4B zero-shot"] = [(None, e4b.loc[keys].values)]
    q8 = pd.read_csv(base / "sim_qwen3-emb.csv").set_index("pair_key").score
    systems["Qwen3-Embedding-8B cosine"] = [(q8.loc[keys].values, None)]
    for folder in sorted(Path(a.runs).iterdir()):
        if folder.is_dir():
            runs = load_config(folder, keys)
            if runs:
                cfg = json.loads(next(folder.glob("fold*/run.json")).read_text())
                systems[folder.name] = [(d.similarity.values if cfg["task"] != "stance" else None,
                                         d.stance.values if cfg["task"] != "sim" else None) for d in runs.values()]

    if a.subset:  # predictions are loaded for all pairs, then restricted
        keep = pairs.index.isin(set(pd.read_csv(a.subset).pair_key))
        ys, yc, groups = ys[keep], yc[keep], groups[keep]
        systems = {n: [(None if s is None else s[keep], None if c is None else c[keep]) for s, c in r]
                   for n, r in systems.items()}
    uniq = np.unique(groups)
    members = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(SEED)
    samples = [np.concatenate([members[g] for g in rng.choice(uniq, len(uniq))]) for _ in range(B)]

    def metrics(runs, idx=None):
        rows = []
        for s_pred, c_pred in runs:
            i = slice(None) if idx is None else idx
            r = {}
            if s_pred is not None:
                r.update(sim(ys[i], s_pred[i]))
            if c_pred is not None:
                r.update(stance(yc[i], c_pred[i]))
            rows.append(r)
        return pd.DataFrame(rows)

    table, boots = {}, {}
    for name, runs in systems.items():
        m = metrics(runs)
        table[name] = {"seeds": len(runs), **{k: round(v, 4) for k, v in m.mean().items()},
                       **{f"{k}_range": [round(m[k].min(), 4), round(m[k].max(), 4)] for k in m.columns if len(runs) > 1}}
        boots[name] = pd.DataFrame([metrics(runs, i).mean() for i in samples])
        for k in m.columns:
            table[name][f"{k}_ci"] = [round(boots[name][k].quantile(q), 4) for q in (0.025, 0.975)]

    def diff(x, y, k):
        d = boots[x][k] - boots[y][k]
        return {"diff": round(table[x][k] - table[y][k], 4), "ci": [round(d.quantile(0.025), 4), round(d.quantile(0.975), 4)]}

    tests = {}
    for name in systems:
        cfg_dir = Path(a.runs) / name
        if not cfg_dir.is_dir():
            continue
        t = {}
        if "macro_f1" in table[name]:
            t["H1a vs Gemma 12B macro F1"] = d = diff(name, "Gemma 4 12B zero-shot", "macro_f1")
            t["H1a pass"] = bool(d["ci"][0] > -0.02)
        if "pearson" in table[name]:
            t["H1b pearson"] = table[name]["pearson"]
            t["H1b pass"] = bool(table[name]["pearson"] >= 0.91)
            t["vs Qwen3-Embedding-8B pearson"] = diff(name, "Qwen3-Embedding-8B cosine", "pearson")
        tests[name] = t
    for joint in systems:
        if joint.endswith("_joint"):
            only = joint.replace("_joint", "_stance")
            if only in systems:
                ga, gu = diff(joint, only, "f1_against"), diff(joint, only, "f1_undetermined")
                tests[joint]["H1c against"], tests[joint]["H1c undetermined"] = ga, gu
                # gain: CI above 0 on one class; no loss: the other class's CI is not entirely below 0
                tests[joint]["H1c pass"] = bool((ga["ci"][0] > 0 and gu["ci"][1] >= 0) or (gu["ci"][0] > 0 and ga["ci"][1] >= 0))
    out = {"pairs": len(ys), "subset": a.subset, "bootstrap": {"seed": SEED, "resamples": B, "unit": "anchor"},
           "systems": table, "tests": tests}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(pd.DataFrame(table).T[[c for c in ["seeds", "pearson", "spearman", "mae", "accuracy", "macro_f1", "f1_against",
                                             "f1_undetermined"] if c in pd.DataFrame(table).T]].to_string())
    print(json.dumps(tests, indent=1))


if __name__ == "__main__":
    main()
