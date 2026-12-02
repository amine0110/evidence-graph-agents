"""Qwen3-Embedding-8B vectors for every node of the C2 graph (flat retrieval, conditions R1 and R2).

Same encoder settings as the DisStance v2 similarity baseline (disstance_v2/embed_sim.py):
sentence-transformers, float16, normalised vectors; a title used as a query is encoded with
prompt_name="query", a title used as an archive item without a prompt. Titles are the clean
C2 titles (outlet name removed), the text the LLM sees, so that flat retrieval cannot match on
the outlet.

  python embed.py --nodes .../llm-context-protocol/data/build/nodes.parquet --out ~/data/c2/emb_qwen3.npz
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--nodes", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=16)
    a = p.parse_args(argv)
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    kw = {"model_kwargs": {"torch_dtype": torch.float16}} if device != "cpu" else {}
    model = SentenceTransformer("Qwen/Qwen3-Embedding-8B", device=device, **kw)
    nodes = pd.read_parquet(a.nodes).sort_values("node")
    titles = nodes.title.tolist()
    q = model.encode(titles, batch_size=a.batch, normalize_embeddings=True, show_progress_bar=True, prompt_name="query")
    d = model.encode(titles, batch_size=a.batch, normalize_embeddings=True, show_progress_bar=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, node=nodes.node.values, query=q.astype(np.float16), doc=d.astype(np.float16))
    print("saved", a.out, q.shape)


if __name__ == "__main__":
    main()
