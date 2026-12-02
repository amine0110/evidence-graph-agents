"""Candidate pools for C2 retrieval and the query-to-archive pairs the C1 edge model must label.

Archive = dated Eval-partition nodes of the LLM context protocol build (one node per duplicate
title group; Dev nodes are never context, as in the protocol). For every dated Eval node q:

  past  = the 50 nodes dated strictly before q with the highest cosine (Qwen3-Embedding-8B,
          q encoded as query, archive as documents)        -> R2, R3 (past-only conditions)
  any   = the 50 nodes with the highest cosine at any date, q itself excluded -> R1, R4

Each pair (q, c) of either pool is written once with the cross-fitting group of q's title
(C1 frozen/crossfit_titles.csv), so the C1 edge model that labels it never saw q in training.
The edge model reads the original titles with the outlet suffix, as in its training data.

  python pools.py --lcp .../llm-context-protocol --emb ~/data/c2/emb_qwen3.npz --out ~/data/c2
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

POOL = 50
HERE = Path(__file__).resolve().parent
CROSSFIT = HERE.parent / "c1_relation" / "frozen" / "crossfit_titles.csv"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lcp", required=True, help="llm-context-protocol repo (data/build)")
    p.add_argument("--emb", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    nodes = pd.read_parquet(Path(a.lcp) / "data/build/nodes.parquet").set_index("node")
    nodes["day_"] = pd.to_datetime(nodes.day, errors="coerce")
    e = np.load(a.emb)
    assert (e["node"] == nodes.index.values).all()
    q, d = e["query"].astype(np.float32), e["doc"].astype(np.float32)
    arch = nodes[(nodes.split == "eval") & nodes.day_.notna()]
    idx = nodes.index.get_indexer(arch.index)
    cos = q[idx] @ d[idx].T  # query x archive, both restricted to the dated Eval nodes
    days = arch.day_.values
    group = pd.read_csv(CROSSFIT, dtype={"id": str}).set_index("id").group
    rows = []
    for i, qn in enumerate(arch.index):
        s = cos[i].copy()
        s[i] = -np.inf
        for pool, mask in (("past", days < days[i]), ("any", np.ones(len(s), bool))):
            m = np.where(mask, s, -np.inf)
            top = np.argsort(-m, kind="stable")[:POOL]
            top = top[np.isfinite(m[top])]
            for r, j in enumerate(top, 1):
                rows.append((qn, int(arch.index[j]), pool, r, float(s[j])))
    pools = pd.DataFrame(rows, columns=["query_node", "cand_node", "pool", "rank", "cos"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pools.to_csv(out / "pools.csv", index=False)
    pairs = pools.drop_duplicates(["query_node", "cand_node"])[["query_node", "cand_node"]].copy()
    pairs["group"] = nodes.loc[pairs.query_node, "id"].map(group).values
    assert pairs.group.notna().all()
    pairs["anchor_title"] = nodes.loc[pairs.query_node, "title_raw"].values
    pairs["candidate_title"] = nodes.loc[pairs.cand_node, "title_raw"].values
    pairs["pair_key"] = pairs.query_node.astype(str) + "_" + pairs.cand_node.astype(str)
    pairs.to_csv(out / "edge_input.csv", index=False)
    print({"queries": len(arch), "pool_rows": len(pools), "edge_pairs": len(pairs),
           "past_pool_sizes": pools[pools.pool == "past"].groupby("query_node").size().describe().round(1).to_dict()})


if __name__ == "__main__":
    main()
