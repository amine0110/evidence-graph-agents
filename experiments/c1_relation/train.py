"""Train the C1 relation model on one fold and predict the held-out pairs.

A decoder language model with LoRA adapters reads "Anchor: {title} [SEP] Candidate: {title}";
the hidden state of the last token feeds two heads: a regression head for graded similarity
(sigmoid, 0 to 1) and a four-way stance head (supporting, against, undetermined, not_related).
Loss = MSE(similarity) + lambda * class-weighted cross-entropy(stance), with class weights
max_count / count capped at 20, computed on the training pairs (design note section 4).

--task joint uses both heads; --task sim and --task stance train one head only (ablations
A1 and A2). With --inner, training uses the three training folds other than the inner
validation fold and predicts that fold (for choosing lambda); without it, training uses all
four training folds and predicts the test fold.

Ablation A4: --train-set vldbench drops the supplementary pairs from training (all pairs are
still predicted). Ablation A5: --soft frozen/soft_targets.csv replaces the one-hot stance
target by the share of annotator votes per label. Baseline B4: --train-csv trains on an
external file (FNC-1 mapped to the four labels) and, with --fold -1, predicts all pairs.

Final edge models (added 2026-11-26): --fold -1 without --train-csv trains on all pairs;
with --crossfit frozen/crossfit_pairs.csv --exclude-group k it trains on the pairs whose two
titles are outside cross-fitting group k and predicts the pairs touching group k (see
crossfit_groups.py). --save DIR stores the backbone, tokenizer and heads.

Writes <out>/preds.jsonl (one line per predicted pair) and <out>/run.json (settings, code
commit, folds hash, training and inference time, peak GPU memory).
"""

import argparse
import hashlib
import json
import math
import random
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

LABELS = ["supporting", "against", "undetermined", "not_related"]
HERE = Path(__file__).resolve().parent


def commit():
    try:
        return subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def text(a, b):
    return f"Anchor: {a} [SEP] Candidate: {b}"


class RelationModel(nn.Module):
    def __init__(self, backbone, r, task, dtype, encoder=False, ckpt=False):
        super().__init__()
        self.encoder = encoder
        if encoder:
            # Baseline B2: a cross-encoder (DeBERTa-v3-large) fully fine-tuned, first-token pooling.
            from transformers import AutoModel
            # float32: the checkpoint is stored in float16, and full fine-tuning in float16 diverges
            try:
                self.lm = AutoModel.from_pretrained(backbone, dtype=torch.float32)
            except TypeError:  # older transformers
                self.lm = AutoModel.from_pretrained(backbone, torch_dtype=torch.float32)
            if ckpt:  # memory only (B4 trains on 256-token article bodies)
                self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            hidden = self.lm.config.hidden_size
            self.task = task
            self.sim = nn.Linear(hidden, 1)
            self.stance = nn.Linear(hidden, len(LABELS))
            return
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM
        try:
            lm = AutoModelForCausalLM.from_pretrained(backbone, dtype=dtype)
        except TypeError:  # older transformers
            lm = AutoModelForCausalLM.from_pretrained(backbone, torch_dtype=dtype)
        if ckpt:  # recompute activations in the backward pass (same results, less memory)
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            lm.enable_input_require_grads()
        names = [n for n, _ in lm.named_modules()]
        # LoRA on the attention and MLP projections of the language model only (Gemma 4 E4B
        # also has vision and audio towers, which text input never reaches).
        pattern = r"^(?!.*(vision|audio)).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
        assert any(re.match(pattern, n) for n in names), "no projection modules found"
        self.lm = get_peft_model(lm, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05,
                                                target_modules=pattern, bias="none"))
        hidden = lm.config.get_text_config().hidden_size
        self.task = task
        self.sim = nn.Linear(hidden, 1)
        self.stance = nn.Linear(hidden, len(LABELS))

    def forward(self, ids, mask):
        if self.encoder:
            pooled = self.lm(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0].float()
            return torch.sigmoid(self.sim(pooled)).squeeze(-1), self.stance(pooled)
        # logits_to_keep=1: the language-model head runs on one position only (the heads read
        # the hidden states; a 262k-word vocabulary on every token does not fit a 24 GB GPU).
        try:
            out = self.lm(input_ids=ids, attention_mask=mask, output_hidden_states=True, logits_to_keep=1)
        except TypeError:  # older transformers
            out = self.lm(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        h = out.hidden_states[-1]
        last = mask.sum(1) - 1  # right padding: index of the last real token
        pooled = h[torch.arange(h.size(0), device=h.device), last].float()
        return torch.sigmoid(self.sim(pooled)).squeeze(-1), self.stance(pooled)


def batches(df, tok, bs, shuffle, rng, device, max_len=128, soft=None):
    idx = list(range(len(df)))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        sub = df.iloc[idx[i:i + bs]]
        enc = tok([text(a, b) for a, b in zip(sub.anchor_title, sub.candidate_title)], padding=True,
                  truncation=True, max_length=max_len, return_tensors="pt")
        yield (sub, enc["input_ids"].to(device), enc["attention_mask"].to(device),
               torch.tensor(sub.mean_similarity.values, dtype=torch.float32, device=device),
               torch.tensor(soft.loc[sub.pair_key].values, dtype=torch.float32, device=device) if soft is not None
               else torch.tensor([LABELS.index(x) for x in sub.majority_label], device=device))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pairs", required=True)
    p.add_argument("--folds", default=str(HERE / "frozen/folds.csv"))
    p.add_argument("--fold", type=int, required=True, help="test fold 0-4; -1 with --train-csv predicts all pairs")
    p.add_argument("--inner", action="store_true", help="validate on the inner fold (fold + 1) % 5")
    p.add_argument("--backbone", default="google/gemma-4-E4B")
    p.add_argument("--task", choices=["joint", "sim", "stance"], default="joint")
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (memory only)")
    p.add_argument("--encoder", action="store_true", help="baseline B2: full fine-tuning of an encoder")
    p.add_argument("--max-train", type=int, default=0, help="smoke test: use only this many training pairs")
    p.add_argument("--train-set", choices=["all", "vldbench"], default="all", help="A4: vldbench drops supplementary pairs")
    p.add_argument("--soft", default=None, help="A5: CSV of pair_key + p_<label> annotator vote shares")
    p.add_argument("--train-csv", default=None, help="B4: external training pairs (anchor_title, candidate_title, majority_label)")
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--crossfit", default=None, help="final edge models: CSV of pair_key, g_anchor, g_candidate")
    p.add_argument("--exclude-group", type=int, default=None, help="with --crossfit: hold out this title group")
    p.add_argument("--save", default=None, help="save the trained model to this folder")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    pairs = pd.read_csv(a.pairs).merge(pd.read_csv(a.folds), on="pair_key", validate="one_to_one")
    held = (a.fold + 1) % 5 if a.inner else a.fold
    train = pairs[(pairs.fold != a.fold) & (pairs.fold != held)] if a.inner else pairs[pairs.fold != a.fold]
    test = pairs[pairs.fold == held]
    if a.train_set == "vldbench":
        train = train[train.set == "vldbench"]
    if a.train_csv:
        assert a.task == "stance" and not a.inner and a.soft is None
        train = pd.read_csv(a.train_csv)
        train["mean_similarity"] = 0.0
        train["pair_key"] = [f"ext{i}" for i in range(len(train))]
        test = pairs if a.fold == -1 else pairs[pairs.fold == a.fold]
    elif a.fold == -1:  # final edge model: all pairs, or all pairs outside one cross-fitting group
        assert not a.inner and a.soft is None and a.train_set == "all"
        train, test = pairs, pairs.iloc[:0]
        if a.crossfit:
            g = pd.read_csv(a.crossfit).set_index("pair_key")
            out_k = (pairs.pair_key.map(g.g_anchor) == a.exclude_group) | (pairs.pair_key.map(g.g_candidate) == a.exclude_group)
            train, test = pairs[~out_k], pairs[out_k]
    soft = None
    if a.soft:
        soft = pd.read_csv(a.soft).set_index("pair_key")[[f"p_{c}" for c in LABELS]]
    if a.max_train:
        train, test = train.sample(a.max_train, random_state=a.seed), test.head(max(8, a.max_train // 4))

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.backbone)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = RelationModel(a.backbone, a.r, a.task, dtype, a.encoder, a.grad_ckpt).to(device)
    counts = train.majority_label.value_counts().reindex(LABELS).fillna(0).values
    weights = torch.tensor(np.minimum(20.0, counts.max() / np.maximum(counts, 1)), dtype=torch.float32, device=device)
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = a.epochs * math.ceil(len(train) / a.bs)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / max(1, steps - warm)))
    rng = random.Random(a.seed)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model.train()
    for ep in range(a.epochs):
        tot = n = 0
        for _, ids, mask, ys, yc in batches(train, tok, a.bs, True, rng, device, a.max_len, soft):
            sp, logits = model(ids, mask)
            loss = 0
            if a.task in ("joint", "sim"):
                loss = loss + F.mse_loss(sp, ys)
            if a.task in ("joint", "stance"):
                if soft is None:
                    ce = F.cross_entropy(logits, yc, weight=weights)
                else:  # soft targets: class-weighted cross-entropy against the vote shares
                    w = yc * weights
                    ce = -(w * logits.log_softmax(-1)).sum(-1).sum() / w.sum()
                loss = loss + (a.lam if a.task == "joint" else 1.0) * ce
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
            tot += loss.item() * len(ys); n += len(ys)
        print(f"epoch {ep + 1}: loss {tot / n:.4f}", flush=True)
    t_train = time.time() - t0

    model.eval()
    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    t1 = time.time()
    with torch.no_grad(), open(out_dir / "preds.jsonl", "w") as f:
        for sub, ids, mask, _, _ in batches(test, tok, 64, False, rng, device, a.max_len):
            sp, logits = model(ids, mask)
            probs = logits.softmax(-1).cpu().numpy()
            for k, s, pr in zip(sub.pair_key, sp.cpu().numpy(), probs):
                f.write(json.dumps({"pair_key": k, "similarity": round(float(s), 5),
                                    "stance": LABELS[int(pr.argmax())],
                                    "stance_probs": [round(float(x), 5) for x in pr]}) + "\n")
    t_pred = time.time() - t1
    if a.save:
        d = Path(a.save); d.mkdir(parents=True, exist_ok=True)
        model.lm.save_pretrained(d / "backbone"); tok.save_pretrained(d / "backbone")
        torch.save({"sim": model.sim.state_dict(), "stance": model.stance.state_dict(), "labels": LABELS,
                    "encoder": a.encoder, "task": a.task, "max_len": a.max_len,
                    "input": "Anchor: {anchor} [SEP] Candidate: {candidate}"}, d / "heads.pt")
    run = {**vars(a), "held_fold": held, "n_train": len(train), "n_pred": len(test), "device": device,
           "dtype": str(dtype), "class_weights": dict(zip(LABELS, weights.tolist())),
           "code_commit": commit(), "folds_sha256": hashlib.sha256(Path(a.folds).read_bytes()).hexdigest(),
           "train_seconds": round(t_train, 1), "predict_seconds": round(t_pred, 2),
           "pairs_per_second": round(len(test) / t_pred, 1) if len(test) else None,
           "crossfit_sha256": hashlib.sha256(Path(a.crossfit).read_bytes()).hexdigest() if a.crossfit else None,
           "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None,
           "trainable_params": sum(q.numel() for q in params),
           "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None}
    (out_dir / "run.json").write_text(json.dumps(run, indent=1) + "\n")
    print(json.dumps({k: run[k] for k in ("n_train", "n_pred", "train_seconds", "pairs_per_second", "peak_gpu_gb")}))


if __name__ == "__main__":
    main()
