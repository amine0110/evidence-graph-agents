"""Cross-fitting groups for the final C1 edge models that build the C2 graph.

C2 (graph-grounded reasoning) uses the same VLDBench articles as DisStance: 3,826 of the 4,037
DisStance pairs touch a C2 Eval title, so a single edge model trained on all pairs would have
seen the human labels of the very relations C2 evaluates. Design note C1 section 3 requires
that C2's evaluation titles never appear in the training pairs of the model that builds C2's
edges. Since excluding every pair touching an Eval title would leave 211 pairs, we cross-fit:

  - every title gets one of K = 10 groups (seed 2026); titles that are the same headline after
    normalisation (NFKC, casefold, outlet suffix and surrounding punctuation removed, so that
    the C2 duplicate groups stay together) share a group;
  - edge model k trains on every pair whose two titles are both outside group k;
  - an edge whose query (target) title is in group k is predicted by model k, so the model never
    saw that title, nor the pair itself, in training.

A model trained on all pairs is also kept for uses outside C2.

Writes frozen/crossfit_titles.csv (id, title_key, group) for every article id in the pairs and
in the C2 node table, and frozen/crossfit_pairs.csv (pair_key, g_anchor, g_candidate).

  python crossfit_groups.py --pairs .../eval_pairs.csv --c2-nodes .../data/build/nodes.parquet
"""

import argparse
import hashlib
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

K = 10
SEED = 2026
HERE = Path(__file__).resolve().parent


def key(title):
    t = unicodedata.normalize("NFKC", str(title)).casefold()
    t = re.sub(r"[‘’“”]", "'", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r" - [^-]{1,60}$", "", t)  # outlet suffix ("... - Newsweek")
    return t.strip(" \"'.,:;!?-")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pairs", required=True)
    p.add_argument("--c2-nodes", required=True)
    p.add_argument("--out", default=str(HERE / "frozen"))
    a = p.parse_args(argv)
    pairs = pd.read_csv(a.pairs, dtype={"main_unique_id": str, "db_unique_id": str})
    nodes = pd.read_parquet(a.c2_nodes)
    titles = pd.concat([
        pairs[["main_unique_id", "anchor_title"]].set_axis(["id", "title"], axis=1),
        pairs[["db_unique_id", "candidate_title"]].set_axis(["id", "title"], axis=1),
        nodes[["id", "title_raw"]].set_axis(["id", "title"], axis=1),
    ]).drop_duplicates("id")
    titles["title_key"] = titles.title.map(key)
    keys = np.array(sorted(titles.title_key.unique()))
    rng = np.random.default_rng(SEED)
    group = dict(zip(keys, rng.permutation(np.arange(len(keys)) % K)))
    titles["group"] = titles.title_key.map(group)
    out = Path(a.out)
    titles[["id", "title_key", "group"]].sort_values("id").to_csv(out / "crossfit_titles.csv", index=False)
    g = titles.set_index("id").group
    pg = pd.DataFrame({"pair_key": pairs.pair_key, "g_anchor": pairs.main_unique_id.map(g),
                       "g_candidate": pairs.db_unique_id.map(g)})
    pg.to_csv(out / "crossfit_pairs.csv", index=False)
    kept = [int(((pg.g_anchor != k) & (pg.g_candidate != k)).sum()) for k in range(K)]
    print("titles", len(titles), "keys", len(keys), "training pairs per model", kept)
    for f in ("crossfit_titles.csv", "crossfit_pairs.csv"):
        print(f, hashlib.sha256((out / f).read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
