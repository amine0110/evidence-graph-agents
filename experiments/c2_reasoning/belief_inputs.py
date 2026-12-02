"""Inputs for the C2 belief-revision stream (H2e), no inference.

1. packs/c0all.jsonl: the no-context prompt (protocol C0, same renderer as R0) for every dated
   node of the Eval and Dev partitions, so every node in the stream starts from the LLM's own
   C0 probability. For the 1,668 Eval targets the prompt is byte-identical to R0 (checked).
2. dev_pools.csv + dev_edge_input.csv: the Dev stream's query-to-archive pairs, built like
   pools.py but inside the Dev partition (the protocol keeps Dev and Eval graph-disjoint):
   for every dated Dev node, the 50 strictly earlier Dev nodes with the highest cosine.
   Labelled on the cluster by edges.py with the cross-fitted model of the query's group.

  python belief_inputs.py --lcp .../llm-context-protocol --emb ~/data/c2/emb_qwen3.npz --c2 ~/data/c2
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))
from packs import Pack, sha256_file  # noqa: E402

POOL = 50
CROSSFIT = HERE.parent / "c1_relation" / "frozen" / "crossfit_titles.csv"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lcp", required=True)
    p.add_argument("--emb", required=True)
    p.add_argument("--c2", required=True)
    a = p.parse_args(argv)
    c2 = Path(a.c2)
    nodes = pd.read_parquet(Path(a.lcp) / "data/build/nodes.parquet").set_index("node")
    nodes["day_"] = pd.to_datetime(nodes.day, errors="coerce")
    dated = nodes[nodes.day_.notna()]

    # 1. C0 prompts for every dated node
    pk = Pack()
    for nd, r in dated.iterrows():
        t = {"title": r.title, "target_node": int(nd), "target_id": r.id, "yi": int(r.yi),
             "component": r.component, "date": str(r.day_.date())}
        pk.add("B0", 0, "C0", t, [], meta={"split": r.split})
    out = c2 / "packs"
    with open(out / "c0all.jsonl", "w") as f:
        for r in pk.rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    r0 = {}
    for l in open(out / "c2.jsonl"):
        r = json.loads(l)
        if r["family"] == "R0":
            r0[r["target_node"]] = r["prompt_sha256"]
    same = sum(r0.get(r["target_node"]) == r["prompt_sha256"] for r in pk.rows)
    print({"c0all_rows": len(pk.rows), "by_split": dated.split.value_counts().to_dict(),
           "identical_to_R0": f"{same}/{len(r0)}", "sha256": sha256_file(out / "c0all.jsonl")})

    # 2. Dev pools and pairs
    e = np.load(a.emb)
    assert (e["node"] == nodes.index.values).all()
    q, d = e["query"].astype(np.float32), e["doc"].astype(np.float32)
    dev = dated[dated.split == "dev"]
    idx = nodes.index.get_indexer(dev.index)
    cos = q[idx] @ d[idx].T
    days = dev.day_.values
    rows = []
    for i, qn in enumerate(dev.index):
        m = np.where(days < days[i], cos[i], -np.inf)
        top = np.argsort(-m, kind="stable")[:POOL]
        top = top[np.isfinite(m[top])]
        rows += [(qn, int(dev.index[j]), "past", r, float(cos[i, j])) for r, j in enumerate(top, 1)]
    pools = pd.DataFrame(rows, columns=["query_node", "cand_node", "pool", "rank", "cos"])
    pools.to_csv(c2 / "dev_pools.csv", index=False)
    group = pd.read_csv(CROSSFIT, dtype={"id": str}).set_index("id").group
    pairs = pools[["query_node", "cand_node"]].copy()
    pairs["group"] = nodes.loc[pairs.query_node, "id"].map(group).values
    assert pairs.group.notna().all()
    pairs["anchor_title"] = nodes.loc[pairs.query_node, "title_raw"].values
    pairs["candidate_title"] = nodes.loc[pairs.cand_node, "title_raw"].values
    pairs["pair_key"] = pairs.query_node.astype(str) + "_" + pairs.cand_node.astype(str)
    pairs.to_csv(c2 / "dev_edge_input.csv", index=False)
    print({"dev_nodes": len(dev), "dev_pairs": len(pairs)})


if __name__ == "__main__":
    main()
