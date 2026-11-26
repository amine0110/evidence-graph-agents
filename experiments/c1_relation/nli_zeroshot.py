"""Baseline B3: zero-shot NLI with DeBERTa-v3-large trained on MNLI (and FEVER, ANLI, LingNLI, WANLI).

Premise = anchor title, hypothesis = candidate title. entailment -> supporting,
contradiction -> against, neutral -> undetermined if the Qwen3-Embedding-8B cosine is at least
a threshold, else not_related. For each test fold the threshold is chosen on the other four
folds (the grid value that maximises macro F1 there), so no test label is used.
Writes <out>/fold<k>_seed0/preds.jsonl and run.json, read by evaluate.py like a trained model.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

LABELS = ["supporting", "against", "undetermined", "not_related"]


def macro_f1(y, p):
    f = []
    for c in LABELS:
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pairs", required=True)
    p.add_argument("--folds", required=True)
    p.add_argument("--cosine", required=True, help="sim_qwen3-emb.csv (pair_key, score)")
    p.add_argument("--model", default="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    pairs = pd.read_csv(a.pairs).merge(pd.read_csv(a.folds), on="pair_key", validate="one_to_one")
    pairs["cos"] = pd.read_csv(a.cosine).set_index("pair_key").score.loc[pairs.pair_key].values
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, dtype=torch.float32).cuda().eval()
    id2 = {i: l.lower() for i, l in model.config.id2label.items()}
    t0 = time.time(); probs = []
    with torch.no_grad():
        for i in range(0, len(pairs), 64):
            sub = pairs.iloc[i:i + 64]
            enc = tok(list(sub.anchor_title), list(sub.candidate_title), padding=True, truncation=True,
                      max_length=128, return_tensors="pt").to("cuda")
            probs.append(model(**enc).logits.softmax(-1).cpu().numpy())
    secs = time.time() - t0
    probs = np.concatenate(probs)
    nli = np.array([id2[i] for i in probs.argmax(1)])
    base = np.where(nli == "entailment", "supporting", np.where(nli == "contradiction", "against", "neutral"))
    grid = np.round(np.arange(0.20, 0.91, 0.01), 2)
    y = pairs.majority_label.values
    for k in range(5):
        tr, te = pairs.fold.values != k, pairs.fold.values == k

        def split(t, m):
            return np.where(base[m] == "neutral", np.where(pairs.cos.values[m] >= t, "undetermined", "not_related"), base[m])
        t = max(grid, key=lambda t: macro_f1(y[tr], split(t, tr)))
        out = Path(a.out) / f"fold{k}_seed0"; out.mkdir(parents=True, exist_ok=True)
        pred = split(t, te)
        with open(out / "preds.jsonl", "w") as f:
            for key, s, pr in zip(pairs.pair_key[te], pred, probs[te]):
                f.write(json.dumps({"pair_key": key, "similarity": None, "stance": str(s),
                                    "nli_probs": {id2[j]: round(float(x), 5) for j, x in enumerate(pr)}}) + "\n")
        (out / "run.json").write_text(json.dumps({
            "task": "stance", "model": a.model, "fold": k, "threshold": float(t),
            "train_macro_f1": round(macro_f1(y[tr], split(t, tr)), 4),
            "folds_sha256": hashlib.sha256(Path(a.folds).read_bytes()).hexdigest(),
            "pairs_per_second": round(len(pairs) / secs, 1), "gpu": torch.cuda.get_device_name(0)}, indent=1) + "\n")
        print(f"fold {k}: threshold {t}")


if __name__ == "__main__":
    main()
