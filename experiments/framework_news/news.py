"""News use case: fake, new or normal against a past-only archive (design in DESIGN.md).

Replays the dated C2 Eval nodes in date order. Each item sees only items of earlier days (labels
known). Outputs per item: N0/N1/N2 fake scores, distance D, band, recycled flag, story id; then
the measures and hypotheses HN1 to HN3. Bootstrap = the C2 component bootstrap (B = 2,000, seed 17).

  uv run --no-project --with pandas --with pyarrow --with scikit-learn python news.py \
      --lcp ~/Documents/Claude/Projects/llm-context-protocol --c2 ~/data/c2 \
      --raw ~/data/c2/raw --pack ~/data/c2/packs/c2.jsonl --out results/news.json
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "c2_reasoning" / "vendor"))
from lcp_analyze import ClusterBoot, ci, load  # noqa: E402

K_GRID = [1, 5, 10, 20, 50]
T_PCT = (90, 99)
GAP_DAYS = 30
TREND_DAYS = 6
TREND_SIM = 0.5
RELATED = {"Supporting", "Undetermined", "Opposing"}


def stream(nodes, Q, Dm, kmax):
    """Past-only neighbours: for each node, the kmax most similar nodes of strictly earlier days."""
    order = nodes.sort_values(["d", "node"]).index.to_numpy()
    days = nodes.loc[order, "d"].to_numpy()
    nb_idx, nb_sim = {}, {}
    for i, n in enumerate(order):
        past = order[days < days[i]]
        if len(past) == 0:
            nb_idx[n], nb_sim[n] = np.array([], int), np.array([])
            continue
        s = Dm[past] @ Q[n]
        top = np.argsort(-s)[:kmax]
        nb_idx[n], nb_sim[n] = past[top], s[top]
    return nb_idx, nb_sim


def prior_before(nodes):
    """Share of fakes among nodes of strictly earlier days (archive prior)."""
    out = {}
    g = nodes.groupby("d")
    cum_pos, cum_n = 0, 0
    for d, grp in g:
        p = cum_pos / cum_n if cum_n else np.nan
        for n in grp.index:
            out[n] = p
        cum_pos += grp.yi.sum()
        cum_n += len(grp)
    first = nodes.yi.mean()
    return {n: (first if np.isnan(p) else p) for n, p in out.items()}


def vote(n, k, nb_idx, nb_sim, y, prior):
    idx, s = nb_idx[n][:k], np.clip(nb_sim[n][:k], 0, None)
    if len(idx) == 0 or s.sum() == 0:
        return prior[n], np.nan
    p = float((s * y[idx]).sum() / s.sum())
    ent = -sum(q * np.log(q) for q in (p, 1 - p) if q > 0)
    return p, ent


def boot_auc(y, s, comp):
    draws = []
    for w in ClusterBoot(comp).weights():
        keep = w > 0
        if len(set(y[keep])) == 2:
            draws.append(roc_auc_score(y[keep], s[keep], sample_weight=w[keep]))
    return [round(x, 4) for x in ci(draws)]


def boot_diff(y, a, b, comp):
    draws = []
    for w in ClusterBoot(comp).weights():
        keep = w > 0
        if len(set(y[keep])) == 2:
            draws.append(roc_auc_score(y[keep], a[keep], sample_weight=w[keep])
                         - roc_auc_score(y[keep], b[keep], sample_weight=w[keep]))
    return [round(x, 4) for x in ci(draws)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lcp", required=True)
    p.add_argument("--c2", required=True)
    p.add_argument("--raw", required=True)
    p.add_argument("--pack", required=True)
    p.add_argument("--out", default=str(HERE / "results/news.json"))
    a = p.parse_args()
    b = Path(a.lcp) / "data/build"
    nodes = pd.read_parquet(b / "nodes.parquet").set_index("node", drop=False).rename_axis(None)
    nodes["d"] = pd.to_datetime(nodes["day"], errors="coerce")
    human = pd.read_parquet(b / "edges.parquet")
    emb = np.load(Path(a.c2) / "emb_qwen3.npz")
    pos = {int(n): i for i, n in enumerate(emb["node"])}
    Q = np.zeros((nodes.node.max() + 1, emb["query"].shape[1]), np.float32)
    Dm = np.zeros_like(Q)
    for n in nodes.node:
        Q[n] = emb["query"][pos[n]]
        Dm[n] = emb["doc"][pos[n]]
    y_all = nodes.yi.reindex(range(nodes.node.max() + 1)).fillna(0).to_numpy()

    res = {"design": "DESIGN.md", "chosen": {}}
    out = {}
    for split in ["dev", "eval"]:
        S = nodes[(nodes.split == split) & nodes.d.notna()]
        nb_idx, nb_sim = stream(S, Q, Dm, max(K_GRID))
        prior = prior_before(S)
        out[split] = (S, nb_idx, nb_sim, prior)

    # Dev: k, T1/T2, recycled similarity S
    S, nb_idx, nb_sim, prior = out["dev"]
    has = [n for n in S.index if len(nb_idx[n])]
    aucs = {k: roc_auc_score(S.loc[has, "yi"], [vote(n, k, nb_idx, nb_sim, y_all, prior)[0] for n in has])
            for k in K_GRID}
    best = max(aucs.values())
    k = min(kk for kk, v in aucs.items() if v == best)
    Dd = np.array([1 - nb_sim[n][0] for n in has])
    t1, t2 = np.percentile(Dd, T_PCT)
    hd = human[(human.split == "dev")]
    pair_sim = np.array([float(Dm[v] @ Q[u]) for u, v in zip(hd.u, hd.v)])
    rel = hd.relation.isin(RELATED).to_numpy()
    fpr, tpr, thr = roc_curve(rel, pair_sim)
    s_rec = float(thr[np.argmax(tpr - fpr)])
    res["chosen"] = {"k": k, "dev_auroc_by_k": {str(kk): round(v, 4) for kk, v in aucs.items()},
                     "T1": round(float(t1), 4), "T2": round(float(t2), 4), "S_recycled": round(s_rec, 4),
                     "dev_items": len(has), "dev_human_pairs": int(len(hd)), "dev_related_pairs": int(rel.sum())}

    # Eval stream
    S, nb_idx, nb_sim, prior = out["eval"]
    ids = [n for n in S.index if len(nb_idx[n])]  # items with an archive
    c1 = pd.read_csv(Path(a.c2) / "edges.csv")
    c1 = c1[c1.stance.isin(["supporting", "undetermined"])]
    c1["w"] = c1.similarity * c1[["p_supporting", "p_undetermined"]].max(1)
    c1_by = {q: g for q, g in c1.groupby("query_node")}
    rows = []
    seen_D, pending, cur_day = [], [], None
    ids = sorted(ids, key=lambda n: (S.loc[n, "d"], n))
    for n in ids:
        p1, ent = vote(n, k, nb_idx, nb_sim, y_all, prior)
        g = c1_by.get(n)
        if g is not None:
            g = g[S.loc[g.cand_node, "d"].to_numpy() < S.loc[n, "d"]] if len(g) else g
        if g is not None and len(g) and g.w.sum() > 0:
            p2 = float((g.w.to_numpy() * y_all[g.cand_node.to_numpy()]).sum() / g.w.sum())
        else:
            p2 = prior[n]
        D = 1 - nb_sim[n][0]
        near = nb_idx[n][0]
        day = S.loc[n, "d"]
        if day != cur_day:  # thresholds from the D of items of earlier days (no labels), Dev values until 100
            cur_day = day
            seen_D.extend(pending)
            pending = []
            if len(seen_D) >= 100:
                t1, t2 = np.percentile(seen_D, T_PCT)
        pending.append(D)
        gap = (S.loc[n, "d"] - S.loc[near, "d"]).days
        rows.append({"node": n, "yi": int(S.loc[n, "yi"]), "component": int(S.loc[n, "component"]),
                     "N0": prior[n], "N1": p1, "N2": p2, "entropy": ent, "D": D,
                     "band": 0 if D < t1 else (1 if D < t2 else 2),
                     "recycled": bool(nb_sim[n][0] >= s_rec and gap > GAP_DAYS), "day": S.loc[n, "d"],
                     "T1": t1, "T2": t2})
    R = pd.DataFrame(rows).set_index("node")
    items_out = Path.home() / "data/news/items.csv"  # per-item scores for the decision step (labels: Mac only)
    items_out.parent.mkdir(parents=True, exist_ok=True)
    R.to_csv(items_out)
    res["chosen"]["T_eval_end"] = [round(float(R.T1.iloc[-1]), 4), round(float(R.T2.iloc[-1]), 4)]
    y, comp = R.yi.to_numpy(), R.component.to_numpy()

    # fake vs not
    res["fake"] = {}
    for m in ["N0", "N1", "N2"]:
        s = R[m].to_numpy()
        res["fake"][m] = {"auroc": round(roc_auc_score(y, s), 4), "ci": boot_auc(y, s, comp),
                          "brier": round(float(np.mean((s - y) ** 2)), 4)}
    res["fake"]["N2_minus_N1"] = {"diff": round(res["fake"]["N2"]["auroc"] - res["fake"]["N1"]["auroc"], 4),
                                  "ci": boot_diff(y, R.N2.to_numpy(), R.N1.to_numpy(), comp)}
    res["items"] = len(R)

    # LLM comparison on the C2 targets
    _, df, _ = load(a.raw, [a.pack])
    res["llm"] = {}
    hn1_pass = 0
    for model in sorted(df.model.unique()):
        d = df[df.model == model]
        piv = {(f, kk): g.set_index("target_node") for (f, kk), g in d.groupby(["family", "k"])}
        r0, r2 = piv[("R0", 0)], piv[("R2", 1)]
        idx = r0.index.intersection(r2.index).intersection(R.index)
        yy = R.loc[idx, "yi"].to_numpy()
        cc = R.loc[idx, "component"].to_numpy()
        n1 = R.loc[idx, "N1"].to_numpy()
        entry = {"n": len(idx), "N1": round(roc_auc_score(yy, n1), 4)}
        for name, g in [("R0", r0), ("R2", r2)]:
            s = g.loc[idx, "prob"].to_numpy()
            entry[name] = round(roc_auc_score(yy, s), 4)
            entry[f"N1_minus_{name}"] = {"diff": round(entry["N1"] - entry[name], 4), "ci": boot_diff(yy, n1, s, cc)}
        if entry["N1_minus_R0"]["diff"] >= 0 and entry["N1_minus_R0"]["ci"][1] >= 0:
            hn1_pass += 1
        res["llm"][model] = entry

    # new: does D find items without a human-related precedent?
    hp = human.copy()
    hp["du"] = nodes.loc[hp.u, "d"].to_numpy()
    hp["dv"] = nodes.loc[hp.v, "d"].to_numpy()
    prec = defaultdict(list)  # item -> list of (related?, gap days) over earlier annotated candidates
    for u, v, r, du, dv in zip(hp.u, hp.v, hp.relation, hp.du, hp.dv):
        if pd.isna(du) or pd.isna(dv):
            continue
        for x, z, dx, dz in ((u, v, du, dv), (v, u, dv, du)):
            if dz < dx:
                prec[x].append((r in RELATED, (dx - dz).days))
    ann = [n for n in R.index if n in prec]
    no_prec = np.array([not any(r for r, _ in prec[n]) for n in ann])
    Dn = R.loc[ann, "D"].to_numpy()
    cn = R.loc[ann, "component"].to_numpy()
    res["new"] = {"annotated_items": len(ann), "without_precedent": int(no_prec.sum()),
                  "auroc_D": round(roc_auc_score(no_prec, Dn), 4), "ci": boot_auc(no_prec.astype(int), Dn, cn),
                  "share_new_band_among_no_precedent": round(float(np.mean(R.loc[ann, "band"].to_numpy()[no_prec] == 2)), 4)}

    # decision with abstention: N1 error per band, risk-coverage
    pred = (R.N1 >= 0.5).astype(int).to_numpy()
    err = (pred != y).astype(float)
    band = R.band.to_numpy()
    res["bands"] = {str(bb): {"items": int((band == bb).sum()), "error": round(float(err[band == bb].mean()), 4)
                              if (band == bb).any() else None} for bb in range(3)}
    draws = []
    for w in ClusterBoot(comp).weights():
        a2, a0 = (band == 2) & (w > 0), (band == 0) & (w > 0)
        if w[a2].sum() > 0 and w[a0].sum() > 0:
            draws.append(np.average(err[a2], weights=w[a2]) - np.average(err[a0], weights=w[a0]))
    res["bands"]["new_minus_known_error"] = {
        "diff": round(float(err[band == 2].mean() - err[band == 0].mean()), 4) if (band == 2).any() else None,
        "ci": [round(x, 4) for x in ci(draws)] if draws else None}
    rc = {}
    for sig in ["D", "entropy"]:
        v = R[sig].fillna(R[sig].max()).to_numpy()
        o = np.argsort(v)
        risk = np.cumsum(err[o]) / np.arange(1, len(v) + 1)
        rc[sig] = {"aurc": round(float(risk.mean()), 4), "auroc_error": round(roc_auc_score(err, v), 4),
                   "error_at_80pct_coverage": round(float(risk[int(0.8 * len(v)) - 1]), 4)}
    rc["full_coverage_error"] = round(float(err.mean()), 4)
    res["risk_coverage"] = rc

    # recycled
    rec_true = np.array([any(r and g > GAP_DAYS for r, g in prec[n]) for n in ann])
    rec_pred = R.loc[ann, "recycled"].to_numpy()
    tp = int((rec_true & rec_pred).sum())
    res["recycled"] = {"flagged_all": int(R.recycled.sum()), "share_fake_flagged": round(float(R.yi[R.recycled].mean()), 4)
                       if R.recycled.any() else None, "share_fake_all": round(float(R.yi.mean()), 4),
                       "annotated": len(ann), "true": int(rec_true.sum()), "flagged_annotated": int(rec_pred.sum()),
                       "precision": round(tp / rec_pred.sum(), 4) if rec_pred.sum() else None,
                       "recall": round(tp / rec_true.sum(), 4) if rec_true.sum() else None}

    # trends: connected components of C1-related edges within TREND_DAYS, similarity >= TREND_SIM
    parent = {n: n for n in R.index}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    t = c1[(c1.similarity >= TREND_SIM) & c1.query_node.isin(R.index) & c1.cand_node.isin(R.index)]
    for q, c in zip(t.query_node, t.cand_node):
        gap = (R.loc[q, "day"] - R.loc[c, "day"]).days
        if 0 < gap <= TREND_DAYS or (gap == 0):
            parent[find(q)] = find(c)
    story = {n: find(n) for n in R.index}
    reps = {}
    for n in R.sort_values(["day"]).index:
        reps.setdefault(story[n], n)
    shown = list(reps.values())
    same = [(story.get(u) == story.get(v)) for u, v in zip(human.u, human.v) if u in story and v in story]
    relh = [r in RELATED for u, v, r in zip(human.u, human.v, human.relation) if u in story and v in story]
    same, relh = np.array(same), np.array(relh)
    res["trends"] = {"items": len(R), "stories": len(reps), "hidden_share": round(1 - len(reps) / len(R), 4),
                     "multi_item_stories": int(sum(1 for s in set(story.values()) if sum(1 for v in story.values() if v == s) > 1)),
                     "pair_precision": round(float(relh[same].mean()), 4) if same.any() else None,
                     "pair_recall": round(float(same[relh].mean()), 4) if relh.any() else None,
                     "not_fake_share_shown": round(float(1 - R.loc[shown, "yi"].mean()), 4),
                     "not_fake_share_all": round(float(1 - R.yi.mean()), 4)}

    res["hypotheses"] = {
        "HN1": {"models_passing": hn1_pass, "of": len(res["llm"]), "passes": hn1_pass >= 4},
        "HN2": {"auroc": res["new"]["auroc_D"], "ci": res["new"]["ci"], "passes": res["new"]["ci"][0] > 0.5},
        "HN3": {**res["bands"]["new_minus_known_error"],
                "passes": bool(res["bands"]["new_minus_known_error"]["ci"] and res["bands"]["new_minus_known_error"]["ci"][0] > 0)},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
