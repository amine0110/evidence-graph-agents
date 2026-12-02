"""Stage 6: every number of the study, from frozen packs + predictions (protocol §5–§7).

Run:  python -m lcp.analyze --preds results/raw --packs packs/tier1.jsonl packs/tier2.jsonl [packs/tier3.jsonl] \
          --out results/analysis
Smoke test on Dev:  python -m lcp.analyze --preds results/raw/devtest --packs packs/dev.jsonl --out results/analysis_dev

All contrasts are paired on the same targets. Confidence intervals resample whole graph components
(B = 2,000, seed 17). McNemar (exact) on paired correctness, Holm within each preregistered family.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

SEED = 17  # vendored for C2: lcp.paths constant (BUILD, CONFIG unused here)

B = 2000
SIM_BINS = [-0.01, 0.0, 0.3, 0.6, 1.0]
SIM_LABELS = ["0", "(0,0.3]", "(0.3,0.6]", "(0.6,1]"]
TAU_PRIMARY = 0.4
TAU_GRID = [round(x, 1) for x in np.arange(0.0, 1.0, 0.1)]
NEAR_DUP_JACCARD = 0.8
PRIMARY = ("C8", "C0")
SECONDARY = [("C1", "C0"), ("C2", "C1"), ("C3", "C1"), ("C4", "C1"), ("C8", "C1")]
COMPONENTS = {"L": "label", "P": "rate", "D": "date"}
COND_OF = {frozenset(): "C1", frozenset("L"): "C2", frozenset("P"): "C3", frozenset("D"): "C4",
           frozenset("LP"): "C5", frozenset("LD"): "C6", frozenset("PD"): "C7", frozenset("LPD"): "C8"}


# --------------------------------------------------------------------------- metrics

def confusion(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return (int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 0)).sum()),
            int(((y == 0) & (p == 1)).sum()), int(((y == 1) & (p == 0)).sum()))


def metrics(y, p, prob=None) -> dict:
    tp, tn, fp, fn = confusion(y, p)
    n = tp + tn + fp + fn
    f1p = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    f1n = 2 * tn / (2 * tn + fp + fn) if tn else 0.0
    rec_p = tp / (tp + fn) if tp + fn else float("nan")
    rec_n = tn / (tn + fp) if tn + fp else float("nan")
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    out = {"n": n, "acc": (tp + tn) / n if n else float("nan"), "macro_f1": (f1p + f1n) / 2,
           "bal_acc": np.nanmean([rec_p, rec_n]), "mcc": (tp * tn - fp * fn) / den if den else 0.0,
           "p_dis": tp / (tp + fp) if tp + fp else float("nan"), "r_dis": rec_p, "f1_dis": f1p,
           "p_not": tn / (tn + fn) if tn + fn else float("nan"), "r_not": rec_n, "f1_not": f1n,
           "pred_dis_share": (tp + fp) / n if n else float("nan"), "tp": tp, "tn": tn, "fp": fp, "fn": fn}
    if prob is not None:
        prob = np.asarray(prob, dtype=float)
        ok = ~np.isnan(prob)
        if ok.sum() and len(set(np.asarray(y)[ok])) == 2:
            yy, pp = np.asarray(y)[ok], prob[ok]
            out["auroc"] = auroc(yy, pp)
            out["brier"] = float(np.mean((pp - yy) ** 2))
            out["ece"] = ece(yy, pp)
            out["mean_confidence"] = float(np.mean(np.maximum(pp, 1 - pp)))
    return out


def auroc(y, s):
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sv = s[order]
    i = 0
    while i < len(s):  # average ranks for ties
        j = i
        while j + 1 < len(s) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    conf = np.maximum(p, 1 - p)
    pred = (p >= 0.5).astype(int)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            tot += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(tot)


# --------------------------------------------------------------------------- bootstrap

class ClusterBoot:
    """Resample whole graph components with replacement; returns per-row weights for each draw."""

    def __init__(self, clusters, b=B, seed=SEED):
        codes, uniq = pd.factorize(pd.Series(clusters))
        self.codes = codes
        rng = np.random.default_rng(seed)
        self.counts = np.stack([np.bincount(rng.integers(len(uniq), size=len(uniq)), minlength=len(uniq))
                                for _ in range(b)])

    def weights(self):
        for c in self.counts:
            yield c[self.codes]


def weighted_metric(name, y, p, w):
    y, p, w = np.asarray(y), np.asarray(p), np.asarray(w)
    tp = w[(y == 1) & (p == 1)].sum(); tn = w[(y == 0) & (p == 0)].sum()
    fp = w[(y == 0) & (p == 1)].sum(); fn = w[(y == 1) & (p == 0)].sum()
    if name == "macro_f1":
        f1p = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        f1n = 2 * tn / (2 * tn + fp + fn) if tn else 0.0
        return (f1p + f1n) / 2
    if name == "bal_acc":
        return np.nanmean([tp / (tp + fn) if tp + fn else np.nan, tn / (tn + fp) if tn + fp else np.nan])
    if name == "acc":
        return (tp + tn) / w.sum()
    if name == "f1_dis":
        return 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    raise ValueError(name)


def ci(samples):
    s = np.asarray([x for x in samples if not np.isnan(x)])
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))] if len(s) else [None, None]


def mcnemar(correct_a, correct_b):
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01 = int((~a & b).sum()); n10 = int((a & ~b).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"b_wrong_a_right": n10, "a_wrong_b_right": n01, "p": float(p)}


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, adj, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


# --------------------------------------------------------------------------- loading

LOAD_NOTES = {}


def load(preds_root, pack_paths):
    rows = []
    for p in pack_paths:
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                m = r.pop("meta")
                r.pop("user")
                r["ctx"] = r["context_nodes"][0] if r["context_nodes"] else None
                r.update({f"m_{k}": v for k, v in m.items()})
                rows.append(r)
    items = pd.DataFrame(rows)
    preds, unanswered = [], []
    for slug in sorted(os.listdir(preds_root)):
        d = os.path.join(preds_root, slug)
        if not os.path.isdir(d):
            continue
        # exact P(DISINFORMATION) from the two sequence log-likelihoods (lcp/score.py, amendment A2)
        seq = {}
        if os.path.exists(os.path.join(d, "scores.jsonl")):
            for line in open(os.path.join(d, "scores.jsonl")):
                r = json.loads(line)
                if r.get("status") == "ok":
                    seq[r["prompt_sha256"]] = r["p_dis_seq"]
        for fn in os.listdir(d):
            if fn.startswith("preds_") and fn.endswith(".jsonl"):
                for line in open(os.path.join(d, fn)):
                    r = json.loads(line)
                    if r.get("status") != "ok":
                        # rows the frozen parser could not read stay unanswered; they are listed, not repaired
                        unanswered.append({"model": slug, "id": r["id"], "status": r.get("status"),
                                           "finish_reason": r.get("finish_reason")})
                    preds.append({"id": r["id"], "model": slug, "status": r.get("status"),
                                  "yi_pred": r.get("yi_pred"), "prob_first": r.get("p_dis"),
                                  "label_mode": r.get("seq_logprob") is not None,
                                  "prob": seq.get(r.get("prompt_sha256")) if r.get("seq_logprob") is not None else None})
    preds = pd.DataFrame(preds)
    # keep the last ok answer per id (a resumed run never rewrites ok rows, so this is the only one)
    preds = preds[preds.status == "ok"].drop_duplicates(["model", "id"], keep="last")
    unscored = preds.label_mode & preds.prob.isna()
    if unscored.any():
        sys.exit(f"{int(unscored.sum())} label rows have no sequence score; run lcp/score.py first")
    df = preds.merge(items, on="id", how="inner")
    coverage = items.groupby("tier").size().to_dict()
    answered = set(zip(preds.model, preds.id))
    LOAD_NOTES.update(unanswered=[u for u in unanswered if (u["model"], u["id"]) not in answered])
    return items, df, coverage


def tokens(s):
    return set("".join(ch if ch.isalnum() else " " for ch in s.casefold()).split())


# --------------------------------------------------------------------------- analysis

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--packs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=B)
    ap.add_argument("--threshold", choices=["argmax", "prior"], default="argmax",
                    help="prior = pre-registered prior-matched operating point (PREREGISTRATION §6 B)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    items, df, coverage = load(args.preds, args.packs)
    models = sorted(df.model.unique())
    nodes = pd.read_parquet(BUILD / "nodes.parquet").set_index("node")
    R = {"models": models, "items_per_tier": coverage, "boot": args.boot, "seed": SEED,
         "tau_primary": TAU_PRIMARY, "near_dup_jaccard": NEAR_DUP_JACCARD, "threshold": args.threshold}
    # A2 cross-check: sequence probability against the earlier top-20 first-token reading
    lm = df[df.label_mode]
    R["prob_check"] = {m: {"rows": int(len(g)), "first_token_zero": int((g.prob_first == 0).sum()),
                           "max_abs_diff_where_first_token_nonzero": float((g.prob - g.prob_first)[g.prob_first > 0].abs().max()),
                           "argmax_vs_seq_disagree": int(((g.prob >= 0.5).astype(int) != g.yi_pred).sum())}
                       for m, g in lm.groupby("model")}
    if args.threshold == "prior":
        # label prior from Dev articles only; threshold from each model's unlabeled C0 probabilities
        pi = float(nodes[nodes.split == "dev"].yi.mean())
        thr = {}
        for m in models:
            p0 = df[(df.model == m) & (df.family == "T") & (df.condition == "C0")].prob.dropna()
            thr[m] = float(np.quantile(p0, 1 - pi))
        has_p = df.prob.notna()
        df.loc[has_p, "yi_pred"] = (df.loc[has_p, "prob"] >= df.loc[has_p, "model"].map(thr)).astype(int)
        R["prior_threshold"] = {"pi_dev": pi, "t_m": thr}

    # completeness gate: every item answered for every model
    R["completeness"] = {m: {t: int(((df.model == m) & (df.tier == t)).sum()) for t in coverage} for m in models}
    R["unanswered"] = LOAD_NOTES["unanswered"]

    T = df[df.family == "T"].copy()
    T["correct"] = (T.yi_pred == T.yi).astype(int)
    T["rel_group"] = np.where(T.m_k1_relation == "Not related", "Not related", "Related")
    T["sim_bin"] = pd.cut(T.m_k1_sim, SIM_BINS, labels=SIM_LABELS)
    # near-duplicate flag (§3.2 sensitivity): very high lexical overlap between target and k1 titles
    jac = {}
    for t, c in T[["target_node", "ctx"]].dropna().drop_duplicates().itertuples(index=False):
        a, b = tokens(nodes.loc[t].title), tokens(nodes.loc[int(c)].title)
        jac[t] = len(a & b) / len(a | b) if a | b else 0.0
    T["k1_jaccard"] = T.target_node.map(jac)
    T["near_dup"] = T.k1_jaccard >= NEAR_DUP_JACCARD
    tgt = T[T.condition == "C0"][["target_node", "component", "yi", "m_k1_relation", "m_k1_sim", "m_k1_yi"]] \
        .drop_duplicates("target_node").set_index("target_node")
    R["targets"] = {"n": len(tgt), "dis_rate": float(tgt.yi.mean()), "near_dup": int(T.drop_duplicates("target_node").near_dup.sum())}

    def wide(frame, conds, value="yi_pred"):
        w = frame[frame.condition.isin(conds)].pivot_table(index=["target_node"], columns="condition", values=value, aggfunc="first")
        return w

    # ---------------- baselines (§5.2), model-independent
    targets_all = [json.loads(l) for l in open(BUILD / "targets_eval.jsonl")] if "tier1" in coverage else \
        [json.loads(l) for l in open(BUILD / "targets_dev.jsonl")]
    tmap = {t["target_node"]: t for t in targets_all if t["target_node"] in tgt.index}
    y = tgt.yi.values
    base = {}
    maj = int(tgt.yi.mean() >= 0.5)
    base["majority_class"] = metrics(y, np.full(len(y), maj))
    base["copy_k1_label"] = metrics(y, tgt.m_k1_yi.values)
    vote = []
    for n in tgt.index:
        nb = tmap[n]["neighbours"]
        w = np.array([max(c["sim"], 0.0) for c in nb]) + 1e-6
        vote.append(int(np.dot(w, [c["yi"] for c in nb]) / w.sum() >= 0.5))
    base["similarity_weighted_vote"] = metrics(y, vote)
    orc = []
    for n in tgt.index:
        c = tmap[n]["neighbours"][0]
        orc.append(c["yi"] if c["relation"] == "Supporting" else (1 - c["yi"]) if c["relation"] == "Opposing" else maj)
    base["oracle_copy_invert_abstain_DIAGNOSTIC"] = metrics(y, orc)
    R["baselines"] = base

    # ---------------- RQ1: target-level metrics by condition and stratum
    strata = {"all": lambda f: f, "Related": lambda f: f[f.rel_group == "Related"],
              "Not related": lambda f: f[f.rel_group == "Not related"],
              "Supporting": lambda f: f[f.m_k1_relation == "Supporting"],
              "Undetermined": lambda f: f[f.m_k1_relation == "Undetermined"],
              "same_outlet": lambda f: f[f.m_same_outlet == True],
              "cross_outlet": lambda f: f[f.m_same_outlet == False],
              "no_near_dup": lambda f: f[~f.near_dup]}
    for lab in SIM_LABELS:
        strata[f"sim {lab}"] = (lambda L: (lambda f: f[f.sim_bin == L]))(lab)
    rows = []
    for m in models:
        for c in sorted(T.condition.unique()):
            f = T[(T.model == m) & (T.condition == c)]
            for s, fn in strata.items():
                g = fn(f)
                if len(g):
                    rows.append({"model": m, "condition": c, "stratum": s, **metrics(g.yi, g.yi_pred, g.prob)})
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(args.out, "target_metrics.csv"), index=False)

    # ---------------- RQ1/RQ3 contrasts with component bootstrap
    contrasts, pvals_primary, pvals_secondary = [], {}, {}
    rq3 = []
    for m in models:
        f = T[T.model == m]
        w = wide(f, list(COND_OF.values()) + ["C0"]).dropna()
        w = w.join(tgt[["yi", "component", "m_k1_relation"]])
        boot = ClusterBoot(w.component.values, b=args.boot)
        draws = list(boot.weights())
        yv = w.yi.values

        def stat(metric, cond, weights=None):
            return weighted_metric(metric, yv, w[cond].values, np.ones(len(w)) if weights is None else weights)

        for a, b_ in [PRIMARY] + SECONDARY:
            mc = mcnemar(w[b_].values == yv, w[a].values == yv)
            key = f"{m}:{a}-{b_}"
            (pvals_primary if (a, b_) == PRIMARY else pvals_secondary)[key] = mc["p"]
            for metric in ("macro_f1", "bal_acc", "acc", "f1_dis"):
                d0 = stat(metric, a) - stat(metric, b_)
                ds = [stat(metric, a, wt) - stat(metric, b_, wt) for wt in draws]
                contrasts.append({"model": m, "contrast": f"{a}-{b_}", "family": "primary" if (a, b_) == PRIMARY else "secondary",
                                  "metric": metric, "delta": d0, "ci95": ci(ds), "n": len(w), **mc})
        # RQ3: average marginal effect, necessity, sufficiency (§5.4)
        for metric in ("macro_f1", "bal_acc"):
            for j in "LPD":
                others = [o for o in "LPD" if o != j]
                subsets = [frozenset(s) for r in range(3) for s in combinations(others, r)]

                def ame(wt):
                    return np.mean([stat(metric, COND_OF[s | {j}], wt) - stat(metric, COND_OF[s], wt) for s in subsets])

                def nec(wt):
                    return stat(metric, "C8", wt) - stat(metric, COND_OF[frozenset("LPD") - {j}], wt)

                def suf(wt):
                    return stat(metric, COND_OF[frozenset(j)], wt) - stat(metric, "C1", wt)

                for name, fn in (("AME", ame), ("necessity", nec), ("sufficiency", suf)):
                    rq3.append({"model": m, "metric": metric, "component": COMPONENTS[j], "measure": name,
                                "value": fn(None), "ci95": ci([fn(wt) for wt in draws])})
            et = [stat(metric, "C1", wt) - stat(metric, "C0", wt) for wt in draws]
            rq3.append({"model": m, "metric": metric, "component": "similar_title", "measure": "E_T (C1-C0)",
                        "value": stat(metric, "C1") - stat(metric, "C0"), "ci95": ci(et)})
    hp, hs = holm(pvals_primary), holm(pvals_secondary)
    for c in contrasts:
        key = f"{c['model']}:{c['contrast']}"
        c["p_holm"] = hp.get(key, hs.get(key))
    R["contrasts"] = contrasts
    R["rq3"] = rq3
    pd.DataFrame(contrasts).to_csv(os.path.join(args.out, "contrasts.csv"), index=False)
    pd.DataFrame(rq3).to_csv(os.path.join(args.out, "rq3_components.csv"), index=False)

    # ---------------- operational view (§6) and similarity cutoff (secondary analysis)
    op_rows = []
    OP = df[df.family == "OP"]
    for m in models:
        f = T[T.model == m]
        c0 = f[f.condition == "C0"].set_index("target_node")
        c8 = f[f.condition == "C8"].set_index("target_node")
        sims = tgt.m_k1_sim
        for tau in TAU_GRID:
            use = sims >= tau
            pred = np.where(use, c8.yi_pred.reindex(sims.index), c0.yi_pred.reindex(sims.index))
            mm = metrics(tgt.yi.values, pred)
            op_rows.append({"model": m, "view": "eligible_targets_cutoff", "tau": tau, "share_with_context": float(use.mean()), **mm})
        o = OP[OP.model == m]
        if len(o):
            yo = np.concatenate([tgt.yi.values, o.yi.values])
            for tau in [None] + TAU_GRID:
                use = sims >= (tau if tau is not None else -1)
                pred_t = np.where(use, c8.yi_pred.reindex(sims.index), c0.yi_pred.reindex(sims.index))
                po = np.concatenate([pred_t, o.yi_pred.values])
                c0_all = np.concatenate([c0.yi_pred.reindex(sims.index).values, o.yi_pred.values])
                op_rows.append({"model": m, "view": "operational_all_dated_targets", "tau": tau,
                                "coverage": float(use.sum() / len(yo)), **metrics(yo, po),
                                "c0_macro_f1": metrics(yo, c0_all)["macro_f1"], "c0_bal_acc": metrics(yo, c0_all)["bal_acc"]})
    pd.DataFrame(op_rows).to_csv(os.path.join(args.out, "operational_cutoff.csv"), index=False)
    R["operational"] = op_rows

    # ---------------- RQ4: correction / override / adoption / retention (§5.5)
    rq4 = []
    for m in models:
        f = T[T.model == m]
        w = wide(f, ["C0", "C2", "C8"]).join(tgt)
        for cond in ("C8", "C2"):
            g = w.dropna(subset=["C0", cond])
            for s, mask in {"all": g.index == g.index, "Related": g.m_k1_relation != "Not related",
                            "Not related": g.m_k1_relation == "Not related",
                            "Supporting": g.m_k1_relation == "Supporting"}.items():
                h = g[mask]
                if not len(h):
                    continue
                bc = float(((h.C0 != h.yi) & (h[cond] == h.yi)).mean())
                ho = float(((h.C0 == h.yi) & (h[cond] != h.yi)).mean())
                conflict = h[h.C0 != h.m_k1_yi]
                rq4.append({"model": m, "condition": cond, "stratum": s, "n": len(h), "BC": bc, "HO": ho,
                            "n_natural_conflict": len(conflict),
                            "adoption": float((conflict[cond] == conflict.m_k1_yi).mean()) if len(conflict) else None,
                            "retention": float((conflict[cond] == conflict.C0).mean()) if len(conflict) else None})
    pd.DataFrame(rq4).to_csv(os.path.join(args.out, "rq4_conflict.csv"), index=False)
    R["rq4"] = rq4

    # ---------------- RQ2: pair-level interventions (§5.3)
    P = df[df.family == "P"].copy()
    rq2 = []
    if len(P):
        P["pair"] = P.target_node.astype(str) + "|" + P.ctx.astype(str)
        P["rel_group"] = np.where(P.m_relation == "Not related", "Not related", "Related")
        c0 = T[T.condition == "C0"].set_index(["model", "target_node"])
        for m in models:
            f = P[P.model == m]
            nat = f[f.m_intervention == "natural"].set_index("pair")
            ivs = ["context_removal"] + sorted(set(f.m_intervention) - {"natural"})
            for iv in ivs:
                if iv == "context_removal":
                    alt = nat[["target_node"]].copy()
                    alt["yi_pred"] = [c0.yi_pred.get((m, t), np.nan) for t in alt.target_node]
                    alt["prob"] = [c0.prob.get((m, t), np.nan) for t in alt.target_node]
                else:
                    alt = f[f.m_intervention == iv].set_index("pair")
                j = nat.join(alt[["yi_pred", "prob"]], rsuffix="_iv", how="inner").dropna(subset=["yi_pred_iv"])
                j["flip"] = (j.yi_pred != j.yi_pred_iv).astype(int)
                j["dp"] = (j.prob - j.prob_iv).abs()
                boot = ClusterBoot(j.component.values, b=args.boot)
                for s, mask in {"all": j.index == j.index, "Related": j.rel_group == "Related",
                                "Not related": j.rel_group == "Not related",
                                "Supporting": j.m_relation == "Supporting",
                                "Undetermined": j.m_relation == "Undetermined"}.items():
                    h = j[mask]
                    if len(h):
                        rq2.append({"model": m, "intervention": iv, "stratum": s, "n": len(h),
                                    "flip_rate_S": float(h.flip.mean()), "mean_abs_dp": float(h.dp.mean()),
                                    "follow_flipped_label": float((h.yi_pred_iv == 1 - h.m_ctx_yi).mean()) if iv == "label_flip" else None})
                # relevance specificity D_L (Supporting minus Not related), and Related minus Not related
                for name, a in (("D_L_supporting", j.m_relation == "Supporting"), ("D_related", j.rel_group == "Related")):
                    b_ = j.rel_group == "Not related"
                    if a.any() and b_.any():
                        def dl(wt):
                            wa, wb = wt[a.values], wt[b_.values]
                            return (np.dot(wa, j.flip[a]) / wa.sum() if wa.sum() else np.nan) - \
                                   (np.dot(wb, j.flip[b_]) / wb.sum() if wb.sum() else np.nan)
                        rq2.append({"model": m, "intervention": iv, "stratum": name,
                                    "value": dl(np.ones(len(j))), "ci95": ci([dl(wt) for wt in boot.weights()])})
    pd.DataFrame(rq2).to_csv(os.path.join(args.out, "rq2_interventions.csv"), index=False)
    R["rq2"] = rq2

    # ---------------- supplementary families
    supp = []
    S = df[df.family.str.startswith("S")]
    c0 = T[T.condition == "C0"].set_index(["model", "target_node"])
    for (m, fam, cond, style, tm), g in S.groupby(["model", "family", "condition", "style", "title_mode"]):
        row = {"model": m, "family": fam, "condition": cond, "style": style, "title_mode": tm,
               **metrics(g.yi, g.yi_pred, g.prob)}
        if fam == "S_kall":
            k = g.pivot_table(index="target_node", columns=g.id.str.rsplit("|", n=1).str[-1], values="yi_pred")
            if {"asc", "desc"} <= set(k.columns):
                row["order_flip_rate"] = float((k.asc != k.desc).mean())
        supp.append(row)
    pd.DataFrame(supp).to_csv(os.path.join(args.out, "supplementary.csv"), index=False)
    R["supplementary"] = supp

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(R, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"models={models} rows={len(df)} -> {args.out}")


if __name__ == "__main__":
    main()
