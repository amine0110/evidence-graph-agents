"""Label every query-to-archive pair of pools.py with the C1 edge model of the query's group.

Model crossfit_g{k} (DeBERTa-v3-large, trained without any pair touching a group-k title)
labels the pairs whose query title is in group k. Output: edges.csv with pair_key, query_node,
cand_node, group, similarity, stance, p_supporting, p_against, p_undetermined, p_not_related.

  python edges.py --pairs edge_input.csv --models ~/c1/edge/models --out edges.csv   (GPU)
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "c1_relation"))
from edge_model import EdgeModel  # noqa: E402
from train import LABELS  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pairs", required=True)
    p.add_argument("--models", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    pairs = pd.read_csv(a.pairs)
    parts = []
    for k in sorted(pairs.group.unique()):
        sub = pairs[pairs.group == k]
        t0 = time.time()
        m = EdgeModel(Path(a.models) / f"crossfit_g{int(k)}")
        pr = pd.DataFrame(m.predict(list(zip(sub.anchor_title, sub.candidate_title)), bs=128), index=sub.index)
        probs = pd.DataFrame(pr.stance_probs.tolist(), index=sub.index, columns=[f"p_{l}" for l in LABELS])
        parts.append(pd.concat([sub[["pair_key", "query_node", "cand_node", "group"]], pr[["similarity", "stance"]], probs], axis=1))
        print(f"group {k}: {len(sub)} pairs, {time.time() - t0:.0f} s", flush=True)
        del m
    out = pd.concat(parts).sort_values(["query_node", "cand_node"])
    out.to_csv(a.out, index=False)
    print(out.stance.value_counts().to_dict())


if __name__ == "__main__":
    main()
