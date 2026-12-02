"""C2 belief revision (H2e): replay the archive in date order and revise beliefs when new evidence arrives.

Belief p = P(DISINFORMATION) of a node. Start: the LLM's own no-context (C0) probability for that
title, Platt-calibrated on the Dev stream (raw probabilities reported as a secondary run). Nodes
arrive day by day; a node arriving on day d has edges to the strictly earlier nodes of its past
pool (pools.py) that the C1 edge model labels supporting (+1) or against (-1), strength
s = predicted similarity x probability of the predicted stance. Each arrival revises the older
nodes it touches, using the arriving node's own belief p_new:

  V0  no revision
  V1  overwrite: p_old := p_new (supports) or 1 - p_new (contradicts); strongest edge of the day wins
  V2  invalidation: a contradicted node gets p_old := 0.5; supports change nothing
  V3  graded: logit(p_old) += eta * sum over the day's edges of sign * s * (2 p_new - 1)

eta in ETAS is chosen on the Dev stream by end-of-stream Brier; if Dev has fewer than MIN_DEV_EDGES
supporting or against edges, eta = 1 and the Eval sweep is reported as sensitivity only.
Evaluation against the archive labels at four checkpoints (25, 50, 75, 100% of nodes arrived),
over the nodes arrived so far: Brier, ECE (protocol's 10 bins), DIS F1 at 0.5, flips. H2e: V3 has
lower Brier and lower ECE than V1 and V2 at the end, component bootstrap CI excluding 0.

  python revision.py --raw ~/data/c2/raw_c0all --c2 ~/data/c2 --lcp .../llm-context-protocol --out results/c2_revision.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))
from lcp_analyze import ClusterBoot, ci, ece, load  # noqa: E402

ETAS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
MIN_DEV_EDGES = 20
VARIANTS = ("V0", "V1", "V2", "V3")
SIGN = {"supporting": 1, "against": -1}
EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sig(x):
    return 1 / (1 + np.exp(-x))


def stream(order, days, edges, p0, variant, eta=1.0):
    """order: node ids in arrival order; days: node -> day; edges: query -> list of (old, sign, s).
    Returns {checkpoint: beliefs dict snapshot} and flip counts."""
    p = {}
    flips = {}
    snaps = {}
    n = len(order)
    cps = {int(np.ceil(n * f)): f for f in (0.25, 0.5, 0.75, 1.0)}
    seen = 0
    for day, group in pd.Series(order).groupby(pd.Series(order).map(days), sort=True):
        new = list(group)
        for q in new:
            p[q] = p0[q]
        if variant != "V0":
            upd = {}
            for q in new:
                for old, sg, s in edges.get(q, ()):
                    if old in p and days[old] < day:
                        upd.setdefault(old, []).append((sg, s, p[q]))
            for old, es in upd.items():
                before = p[old] >= 0.5
                if variant == "V1":
                    sg, s, pn = max(es, key=lambda e: e[1])
                    p[old] = pn if sg > 0 else 1 - pn
                elif variant == "V2":
                    if any(sg < 0 for sg, _, _ in es):
                        p[old] = 0.5
                elif variant == "V3":
                    p[old] = float(sig(logit(p[old]) + eta * sum(sg * s * (2 * pn - 1) for sg, s, pn in es)))
                flips[old] = flips.get(old, 0) + ((p[old] >= 0.5) != before)
        prev, seen = seen, seen + len(new)
        for c, f in cps.items():
            if prev < c <= seen:
                snaps[f] = dict(p)
    return snaps, flips


def scores(y, p, w=None):
    w = np.ones(len(y)) if w is None else w
    pred = (p >= 0.5).astype(int)
    tp = w[(y == 1) & (pred == 1)].sum(); fp = w[(y == 0) & (pred == 1)].sum(); fn = w[(y == 1) & (pred == 0)].sum()
    out = {"brier": float(np.sum(w * (p - y) ** 2) / w.sum()), "f1_dis": float(2 * tp / (2 * tp + fp + fn)) if tp else 0.0}
    out["ece"] = float(ece(np.repeat(y, w.astype(int)), np.repeat(p, w.astype(int)))) if w is not None else float(ece(y, p))
    return out


def load_edges(c2, prefix):
    pools = pd.read_csv(c2 / f"{prefix}pools.csv")
    e = pd.read_csv(c2 / f"{prefix}edges.csv")
    e = pools[pools.pool == "past"][["query_node", "cand_node"]].merge(e, on=["query_node", "cand_node"])
    e = e[e.stance.isin(SIGN)].copy()
    e["s"] = e.similarity.clip(0, 1) * e.apply(lambda r: r[f"p_{r.stance}"], axis=1)
    out = {}
    for r in e.itertuples():
        out.setdefault(int(r.query_node), []).append((int(r.cand_node), SIGN[r.stance], float(r.s)))
    return out, e.stance.value_counts().to_dict()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--c2", required=True)
    ap.add_argument("--lcp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    c2 = Path(a.c2)
    nodes = pd.read_parquet(Path(a.lcp) / "data/build/nodes.parquet").set_index("node")
    nodes["day_"] = pd.to_datetime(nodes.day, errors="coerce")
    _, df, _ = load(a.raw, [str(c2 / "packs/c0all.jsonl")])
    E = {"eval": load_edges(c2, ""), "dev": load_edges(c2, "dev_")}
    R = {"edges": {k: v[1] for k, v in E.items()}, "models": {}}
    for m in sorted(df.model.unique()):
        d = df[df.model == m].set_index("target_node")
        res = {}
        for split in ("dev", "eval"):
            nn = nodes[(nodes.split == split) & nodes.day_.notna()]
            assert nn.index.isin(d.index).all(), (m, split)
        dev = nodes[(nodes.split == "dev") & nodes.day_.notna()]
        lr = LogisticRegression(C=1e6).fit(logit(d.loc[dev.index, "prob"].values)[:, None], dev.yi.values)
        res["platt"] = {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}
        for start in ("platt", "raw"):
            def p0_of(idx):
                raw = d.loc[idx, "prob"].values
                p = lr.predict_proba(logit(raw)[:, None])[:, 1] if start == "platt" else raw
                return dict(zip(idx, np.clip(p, EPS, 1 - EPS)))
            # eta on Dev
            dv = dev.sort_values(["day_"], kind="stable")
            dd = dv.day_.to_dict()
            p0d = p0_of(dv.index)
            ndev = sum(len(v) for v in E["dev"][0].values())
            dev_brier = {}
            for eta in ETAS:
                sn, _ = stream(list(dv.index), dd, E["dev"][0], p0d, "V3", eta)
                fin = sn[1.0]
                dev_brier[eta] = float(np.mean([(fin[n] - dv.yi[n]) ** 2 for n in dv.index]))
            eta = min(dev_brier, key=dev_brier.get) if ndev >= MIN_DEV_EDGES else 1.0
            # Eval stream
            ev = nodes[(nodes.split == "eval") & nodes.day_.notna()].sort_values("day_", kind="stable")
            ed = ev.day_.to_dict()
            p0 = p0_of(ev.index)
            arrived = {}
            run = {}
            for v in VARIANTS:
                sn, fl = stream(list(ev.index), ed, E["eval"][0], p0, v, eta)
                run[v] = (sn, fl)
            touched = sorted({o for es in E["eval"][0].values() for o, _, _ in es})
            out = {"eta": eta, "dev_edges": ndev, "dev_brier_by_eta": dev_brier, "checkpoints": {}, "flips": {},
                   "eta_sweep_eval_end": {}}
            for f in (0.25, 0.5, 0.75, 1.0):
                nodes_f = [n for n in ev.index if n in run["V0"][0][f]]
                y = ev.yi.loc[nodes_f].values
                out["checkpoints"][f] = {v: {**scores(y, np.array([run[v][0][f][n] for n in nodes_f])), "n": len(nodes_f)}
                                         for v in VARIANTS}
            for v in VARIANTS:
                fl = run[v][1]
                out["flips"][v] = {"nodes_flipped": int(sum(1 for x in fl.values() if x)), "total_flips": int(sum(fl.values()))}
            # end of stream: all nodes and touched nodes, paired component bootstrap
            for name, sub in (("all", list(ev.index)), ("touched", touched)):
                y = ev.yi.loc[sub].values
                P = {v: np.array([run[v][0][1.0][n] for n in sub]) for v in VARIANTS}
                boot = ClusterBoot(ev.component.loc[sub].values)
                W = list(boot.weights())
                block = {"n": len(sub), "metrics": {v: scores(y, P[v]) for v in VARIANTS}, "contrasts": {}}
                for b in ("V0", "V1", "V2"):
                    row = {}
                    for met in ("brier", "ece"):
                        full = scores(y, P["V3"])[met] - scores(y, P[b])[met]
                        draws = [scores(y, P["V3"], w)[met] - scores(y, P[b], w)[met] for w in W]
                        row[met] = round(full, 5)
                        row[f"{met}_ci"] = [round(x, 5) for x in ci(draws)]
                    block["contrasts"][f"V3-{b}"] = row
                out[name] = block
            for e2 in ETAS:
                sn, _ = stream(list(ev.index), ed, E["eval"][0], p0, "V3", e2)
                out["eta_sweep_eval_end"][e2] = scores(ev.yi.values, np.array([sn[1.0][n] for n in ev.index]))
            c = out["all"]["contrasts"]
            out["H2e_pass"] = all(c[f"V3-{b}"][f"{met}_ci"][1] < 0 for b in ("V1", "V2") for met in ("brier", "ece"))
            res[start] = out
            print(m, start, "eta", eta, "dev_edges", ndev, {k: v for k, v in out["all"]["contrasts"].items()},
                  "H2e", out["H2e_pass"], flush=True)
        R["models"][m] = res
    R["H2e_models_pass_platt"] = [m for m in R["models"] if R["models"][m]["platt"]["H2e_pass"]]
    Path(a.out).write_text(json.dumps(R, indent=1, default=float) + "\n")
    print(json.dumps(R["edges"]), R["H2e_models_pass_platt"])


if __name__ == "__main__":
    main()
