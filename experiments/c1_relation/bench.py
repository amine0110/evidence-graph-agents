"""H1d: inference throughput and peak memory of the trained-model architectures on one GPU.

Times the prediction pass of train.py (batch 64, bf16 for decoders, fp32 for DeBERTa) on the
first --n pairs of eval_pairs.csv, after one warm-up batch. The adapters and heads are freshly
initialised: inference cost does not depend on the weight values, so no trained checkpoint is
needed. Gemma 4 12B is timed separately with llama.cpp (h1d_llm.py) on the same GPU and pairs.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import RelationModel, batches  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pairs", required=True)
    p.add_argument("--backbone", required=True)
    p.add_argument("--encoder", action="store_true")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    from transformers import AutoTokenizer
    df = pd.read_csv(a.pairs).head(a.n)
    tok = AutoTokenizer.from_pretrained(a.backbone)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = RelationModel(a.backbone, 16, "joint", torch.bfloat16, a.encoder).cuda().eval()
    rng = None
    with torch.no_grad():
        for _, ids, mask, _, _ in batches(df.head(a.bs), tok, a.bs, False, rng, "cuda"):
            model(ids, mask)  # warm-up
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        for _, ids, mask, _, _ in batches(df, tok, a.bs, False, rng, "cuda"):
            sp, logits = model(ids, mask)
            sp.cpu(); logits.argmax(-1).cpu()
        torch.cuda.synchronize()
        secs = time.time() - t0
    r = {"system": a.backbone, "n": len(df), "seconds": round(secs, 2), "pairs_per_second": round(len(df) / secs, 1),
         "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "batch": a.bs,
         "gpu": torch.cuda.get_device_name(0), "note": "includes tokenisation; untrained adapters"}
    Path(a.out).write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r))


if __name__ == "__main__":
    main()
