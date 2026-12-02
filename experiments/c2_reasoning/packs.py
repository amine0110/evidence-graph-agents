"""Render the C2 prompt pack (no inference): retrieval conditions R0 to R5 and controls L1 to L5.

Targets = the 1,668 Eval targets of the LLM context protocol (dated, with at least one eligible
earlier annotated neighbour), so R0 and R5 are the protocol's C0 and C8 and every condition is
paired on the same targets. Prompts use the protocol's neutral system prompt and renderer
(vendor/prompts.py); context fields in the fixed order title; verification label; source
disinformation rate; publication date; and, for graph conditions, relation to the target.

Conditions (k = number of context records, 1 and 3):
  R0  no context (= protocol C0)
  R1  flat: top-k by cosine over all dated Eval nodes, any date (future items allowed)
  R2  flat: top-k by cosine among strictly earlier nodes                      (main baseline)
  R3  graph: among the 50 earliest-eligible cosine candidates, the C1 edge model's labels;
      best supporting and best against neighbour first, then other related ones, ranked by
      predicted similarity x probability of the predicted stance; neighbours predicted
      not_related are never shown; no related neighbour -> no context record   (ours)
  R3n R3's selection without the relation field (k = 1): separates selection from the label
  R4  R3 on the any-date pool (no time rule)
  R5  human oracle: the protocol's ranked eligible neighbours (k = 1 is protocol C8)
Controls, k = 1:
  L1  label and rate hidden (title, date, and relation for R3) on R2, R3, R5
  L2  near-duplicates removed (token Jaccard >= 0.8 with the target, or similarity >= 0.95:
      C1 predicted similarity for R2/R3, human similarity for R5), then the next pick
  L3  one random earlier Eval node of the target's class / of the other class
  L4  class prior only: "Archive prior: 70.0% ..." line, no context record
  L5  context date replaced by a random earlier date of a same-label Eval node (protocol's
      matched date shuffle) on R2, R3, R5

  python packs.py --lcp .../llm-context-protocol --c2 ~/data/c2 [--check-lcp]
writes ~/data/c2/packs/c2.jsonl, config/PACKS_MANIFEST.json and config/SYSTEMS.json.
"""

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))
from prompts import FIELDS, NEUTRAL, SYSTEMS, sha256, user_message  # noqa: E402

SEED = 17
POOL = 50
RELATION = {"supporting": "Supporting", "against": "Opposing", "undetermined": "Undetermined"}
FIELDS = {**FIELDS, "C8R": ("title", "label", "rate", "date", "relation"),
          "C4R": ("title", "date", "relation")}  # C4 = title + date (label and rate hidden)


def item_rng(item_id):
    h = int(hashlib.sha256(f"{SEED}|{item_id}".encode()).hexdigest()[:16], 16)
    return np.random.default_rng(h)


def tokens(t):
    return set(re.findall(r"\w+", t.casefold()))


def jaccard(a, b):
    a, b = tokens(a), tokens(b)
    return len(a & b) / max(1, len(a | b))


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Pack:
    def __init__(self):
        self.rows, self.ids = [], set()

    def add(self, family, k, fields_key, target, contexts, meta=None, prior=None):
        fields = FIELDS[fields_key]
        user = user_message(target["title"], contexts if fields else [], fields, "neutral")
        if prior is not None:  # L4: one line before the context block
            head, rest = user.split("\n", 1)
            user = f"{head}\nArchive prior: {100 * prior:.1f}% of earlier archive items are labelled DISINFORMATION.\n{rest}"
        ctx_nodes = [c["context_node"] for c in contexts] if fields else []
        iid = f"{family}|k{k}|{target['target_node']}|{','.join(map(str, ctx_nodes)) or '-'}"
        assert iid not in self.ids, iid
        self.ids.add(iid)
        self.rows.append({"id": iid, "tier": "c2", "family": family, "k": k, "condition": fields_key,
                          "style": "neutral", "title_mode": "clean", "mode": "label",
                          "target_node": target["target_node"], "target_id": target["target_id"],
                          "yi": target["yi"], "component": target["component"], "context_nodes": ctx_nodes,
                          "n_context": len(ctx_nodes), "system_sha256": sha256(NEUTRAL), "user": user,
                          "prompt_sha256": sha256(f"label\n{NEUTRAL}\n---\n{user}"), "meta": meta or {}})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lcp", required=True)
    p.add_argument("--c2", required=True, help="folder with pools.csv and edges.csv")
    p.add_argument("--check-lcp", action="store_true")
    a = p.parse_args(argv)
    lcp, c2 = Path(a.lcp), Path(a.c2)
    nodes = pd.read_parquet(lcp / "data/build/nodes.parquet").set_index("node")
    nodes["day_"] = pd.to_datetime(nodes.day, errors="coerce")
    art = pd.read_parquet(lcp / "data/build/articles.parquet")
    art["day_"] = pd.to_datetime(art.day, errors="coerce")
    targets = [json.loads(l) for l in open(lcp / "data/build/targets_eval.jsonl")]
    pools = pd.read_csv(c2 / "pools.csv")
    edges = pd.read_csv(c2 / "edges.csv").set_index(["query_node", "cand_node"])
    prior = float(nodes[nodes.split == "dev"].yi.mean())

    # provenance rate r_s(d_q), exactly as the protocol's build_data.rate (Eval archive, strictly earlier,
    # target's duplicate group excluded)
    ok = art[~art.conflict & art.day_.notna()].copy()
    ok["split"] = ok.group.map(nodes.split)
    hist = {o: d.sort_values("day_")[["day_", "yi", "group"]].to_numpy()
            for o, d in ok[ok.split == "eval"].groupby("outlet")}

    def rate(outlet, tday, tnode):
        h = hist.get(outlet)
        if h is None:
            return None, 0
        m = (h[:, 0] < tday) & (h[:, 2] != tnode)
        ns = int(m.sum())
        return (int(h[m, 1].sum()) / ns if ns else None), ns

    def ctx(cn, t, extra=None):
        c = nodes.loc[cn]
        rs, ns = rate(c.outlet, pd.Timestamp(t["date"]), t["target_node"])
        return {"context_node": int(cn), "title": c.title, "title_raw": c.title_raw, "yi": int(c.yi),
                "rs": rs, "ns": ns, "date": str(c.day_.date()), **(extra or {})}

    # check: rates reproduce the protocol's neighbour records
    for t in targets[:300]:
        n0 = t["neighbours"][0]
        c = ctx(n0["context_node"], t)
        assert c["ns"] == n0["ns"] and (c["rs"] == n0["rs"] or abs(c["rs"] - n0["rs"]) < 1e-12), (t["target_node"], c, n0)

    eval_days = nodes[(nodes.split == "eval") & nodes.day_.notna()][["yi", "day_"]]
    by_q = {q: d.sort_values("rank") for q, d in pools.groupby(["query_node", "pool"])}

    def flat(t, pool, k, drop=None):
        d = by_q.get((t["target_node"], pool))
        out = []
        for r in ([] if d is None else d.itertuples()):
            if drop and drop(r.cand_node):
                continue
            out.append(ctx(r.cand_node, t, {"cos": round(r.cos, 4)}))
            if len(out) == k:
                break
        return out

    def graph(t, pool, k, drop=None):
        d = by_q.get((t["target_node"], pool))
        cands = []
        for r in ([] if d is None else d.itertuples()):
            e = edges.loc[(t["target_node"], r.cand_node)]
            if e.stance == "not_related" or (drop and drop(r.cand_node)):
                continue
            score = e.similarity * e[f"p_{e.stance}"]
            cands.append((score, r.rank, r.cand_node, e.stance, e.similarity))
        cands.sort(key=lambda x: (-x[0], x[1]))
        pick = []
        for want in ("supporting", "against"):  # best supporting and best contradicting first
            best = next((c for c in cands if c[3] == want), None)
            if best is not None:
                pick.append(best)
        pick.sort(key=lambda x: (-x[0], x[1]))
        pick += [c for c in cands if c not in pick]
        return [ctx(c[2], t, {"relation": RELATION[c[3]], "pred_sim": round(c[4], 4), "score": round(c[0], 4)})
                for c in pick[:k]]

    def near_dup(t, sim_of):
        return lambda cn: jaccard(t["title"], nodes.loc[cn].title) >= 0.8 or sim_of(cn) >= 0.95

    pk = Pack()
    stats = defaultdict(int)
    for t in targets:
        tn = t["target_node"]
        tday = pd.Timestamp(t["date"])
        oracle = [ctx(n["context_node"], t, {"sim": n["sim"], "relation_h": n["relation"]}) for n in t["neighbours"]]
        pk.add("R0", 0, "C0", t, [])
        pk.add("L4", 0, "C0", t, [], prior=prior)
        for k in (1, 3):
            pk.add("R1", k, "C8", t, flat(t, "any", k))
            pk.add("R2", k, "C8", t, flat(t, "past", k))
            g3 = graph(t, "past", k)
            pk.add("R3", k, "C8R" if g3 else "C0", t, g3, meta={"relations": [c["relation"] for c in g3]})
            stats[f"R3_k{k}_empty"] += not g3
            g4 = graph(t, "any", k)
            pk.add("R4", k, "C8R" if g4 else "C0", t, g4, meta={"relations": [c["relation"] for c in g4]})
            pk.add("R5", k, "C8", t, oracle[:k])
        r2, r3, r5 = flat(t, "past", 1), graph(t, "past", 1), oracle[:1]
        pk.add("R3n", 1, "C8" if r3 else "C0", t, r3)
        # L1: label and rate hidden
        pk.add("L1_R2", 1, "C4", t, r2)
        pk.add("L1_R3", 1, "C4R" if r3 else "C0", t, r3)
        pk.add("L1_R5", 1, "C4", t, r5)
        # L2: near-duplicates removed
        esim = lambda cn: edges.loc[(tn, cn)].similarity if (tn, cn) in edges.index else 0.0
        hsim = {n["context_node"]: n["sim"] for n in t["neighbours"]}
        pk.add("L2_R2", 1, "C8", t, flat(t, "past", 1, near_dup(t, esim)))
        l2r3 = graph(t, "past", 1, near_dup(t, esim))
        pk.add("L2_R3", 1, "C8R" if l2r3 else "C0", t, l2r3)
        l2r5 = [o for o in oracle if not near_dup(t, lambda cn: hsim[cn])(o["context_node"])][:1]
        pk.add("L2_R5", 1, "C8" if l2r5 else "C0", t, l2r5)
        stats["L2_R5_empty"] += not l2r5
        # L3: random earlier Eval node of the same / the other class
        for tag, same in (("same", True), ("other", False)):
            pool = eval_days[(eval_days.day_ < tday) & ((eval_days.yi == t["yi"]) == same)]
            pool = pool.drop(index=[tn], errors="ignore")
            if len(pool):
                cn = sorted(pool.index)[item_rng(f"{tn}|L3|{tag}").integers(len(pool))]
                pk.add(f"L3_{tag}", 1, "C8", t, [ctx(cn, t)])
        # L5: matched date shuffle
        for fam, cs, key in (("L5_R2", r2, "C8"), ("L5_R3", r3, "C8R"), ("L5_R5", r5, "C8")):
            if not cs:
                continue
            c = cs[0]
            cand = eval_days[(eval_days.yi == c["yi"]) & (eval_days.day_ < tday) & (eval_days.day_ != pd.Timestamp(c["date"]))]
            if len(cand):
                d = cand.day_.iloc[item_rng(f"{tn}|{c['context_node']}|{fam}").integers(len(cand))]
                pk.add(fam, 1, key, t, [{**c, "date": str(d.date())}])

    out = c2 / "packs"; out.mkdir(parents=True, exist_ok=True)
    with open(out / "c2.jsonl", "w") as f:
        for r in pk.rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    fam = defaultdict(int)
    for r in pk.rows:
        fam[f"{r['family']}:k{r['k']}"] += 1
    manifest = {"packs": {"c2": {"rows": len(pk.rows), "unique_prompts": len({r["prompt_sha256"] for r in pk.rows}),
                                 "sha256": sha256_file(out / "c2.jsonl"), "by_family": dict(sorted(fam.items()))}},
                "systems_sha256": {"neutral": sha256(NEUTRAL)}, "dev_prior": prior,
                "inputs": {f: sha256_file(c2 / f) for f in ("pools.csv", "edges.csv")}}
    (HERE / "config").mkdir(exist_ok=True)
    (HERE / "config/SYSTEMS.json").write_text(json.dumps(SYSTEMS, indent=1, ensure_ascii=False) + "\n")
    (HERE / "config/PACKS_MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({**manifest["packs"]["c2"], "stats": stats, "dev_prior": round(prior, 4)}, indent=1))

    if a.check_lcp:  # R0 and R5 k=1 must be byte-identical to the protocol's C0 and C8
        lp = {}
        for l in open(lcp / "packs/tier1.jsonl"):
            r = json.loads(l)
            if r["family"] == "T" and r["condition"] in ("C0", "C8"):
                lp[(r["condition"], r["target_node"])] = r["prompt_sha256"]
        same = {"R0": 0, "R5": 0}
        for r in pk.rows:
            if r["family"] == "R0":
                same["R0"] += lp[("C0", r["target_node"])] == r["prompt_sha256"]
            if r["family"] == "R5" and r["k"] == 1:
                same["R5"] += lp[("C8", r["target_node"])] == r["prompt_sha256"]
        print("identical to protocol prompts:", same, "of", len(targets))


if __name__ == "__main__":
    main()
