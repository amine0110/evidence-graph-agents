"""Qwen3-Embedding-8B vectors for every Video A caption (test and dev).

Same encoder settings as C2 embed.py: sentence-transformers, float16, normalised. Each caption is
encoded twice, with prompt_name="query" (when it is the segment being labelled) and without a
prompt (when it is a reference), as C2 does for targets and archive items.

  uv run --with sentence-transformers --with torch python embed.py \
      --captions ~/data/video_a/captions.jsonl --out ~/data/video_a/emb_qwen3.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--captions", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--limit", type=int, default=0, help="first N captions only (speed test)")
    a = p.parse_args(argv)
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    kw = {"model_kwargs": {"torch_dtype": torch.float16}} if device != "cpu" else {}
    model = SentenceTransformer("Qwen/Qwen3-Embedding-8B", device=device, **kw)
    rows = [json.loads(l) for l in open(a.captions)]
    if a.limit:
        rows = rows[:a.limit]
    texts = [r["text"] for r in rows]
    q = model.encode(texts, batch_size=a.batch, normalize_embeddings=True, show_progress_bar=True, prompt_name="query")
    d = model.encode(texts, batch_size=a.batch, normalize_embeddings=True, show_progress_bar=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, id=np.array([r["id"] for r in rows]), query=q.astype(np.float16), doc=d.astype(np.float16))
    print("saved", a.out, q.shape, device)


if __name__ == "__main__":
    main()
