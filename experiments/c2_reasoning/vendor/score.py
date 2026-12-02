"""Exact label probabilities (amendment A2). Standard library only, like run.py.

run.py records, for every label-mode prompt, the generated label and its sequence log-probability
under the raw distribution. Its P(DISINFORMATION) reads only the top 20 first-position tokens, so a
label whose first token falls outside them gets probability 0. This pass scores the other label of
every answered label-mode prompt: the same prompt and prefill, with a grammar that allows only that
label, so the server reports the raw log-probability of each of its tokens. Then

    P(DISINFORMATION) = exp(ll_DIS) / (exp(ll_DIS) + exp(ll_NOT))

from the two sequence log-likelihoods, with no truncation. A seeded sample of prompts is also
re-scored on the generated label, which must reproduce run.py's seq_logprob.

Usage (server already running, as in run.py):
  python3 lcp/score.py --url http://127.0.0.1:8090 --model SLUG --packs packs/tier1.jsonl ... \
      --out results/raw/SLUG [--check 200]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import LABELS, PREFILL, SEED, get, load_systems, post, sha256_file  # noqa: E402


def score_label(base, system, user, chat_kwargs, label):
    """Raw log-probability of one label string, forced by a grammar after the prefill."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    tpl = post(f"{base}/apply-template", {"messages": msgs, "chat_template_kwargs": chat_kwargs})
    r = post(f"{base}/completion", {
        "prompt": tpl["prompt"] + PREFILL, "n_predict": 16, "temperature": 0.0, "top_k": 0, "top_p": 1.0,
        "min_p": 0.0, "repeat_penalty": 1.0, "seed": SEED, "grammar": f'root ::= "{label}" "\\"}}"',
        "n_probs": 1, "post_sampling_probs": False, "cache_prompt": False})
    steps = r.get("completion_probabilities") or []
    ll, toks = 0.0, []
    # same rule as run.py: label tokens are those before the token that starts the closing quote
    for s in steps:
        if s.get("token", "").startswith('"'):
            break
        ll += s.get("logprob", 0.0)
        toks.append(s.get("token", ""))
    if "".join(toks) != label:
        return {"status": "token_mismatch", "label": label, "tokens": toks, "raw": r.get("content")}
    return {"status": "ok", "label": label, "ll": ll, "tokens": toks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--packs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--systems", default="config/SYSTEMS.json")
    ap.add_argument("--manifest", default="config/PACKS_MANIFEST.json")
    ap.add_argument("--check", type=int, default=200, help="re-score the generated label on N prompts")
    ap.add_argument("--chat-kwargs", default='{"enable_thinking": false}')
    args = ap.parse_args()
    base = args.url.rstrip("/")
    chat_kwargs = json.loads(args.chat_kwargs)
    systems = load_systems(args.systems)

    manifest = json.load(open(args.manifest))
    for p in args.packs:
        tier = os.path.basename(p).replace(".jsonl", "")
        got = sha256_file(p)
        if got != manifest["packs"][tier]["sha256"]:
            sys.exit(f"GATE FAIL: {p} sha256 {got} != manifest")

    # label-mode prompts of these packs, one per prompt hash
    prompts = {}
    for p in args.packs:
        for line in open(p):
            r = json.loads(line)
            if r["mode"] != "label":
                continue
            prompts.setdefault(r["prompt_sha256"], r)

    # generated label and its log-probability, from run.py
    gen = {}
    for fn in sorted(os.listdir(args.out)):
        if fn.startswith("preds_") and fn.endswith(".jsonl"):
            for line in open(os.path.join(args.out, fn)):
                r = json.loads(line)
                if r.get("status") == "ok" and r.get("seq_logprob") is not None and r["prompt_sha256"] in prompts:
                    gen.setdefault(r["prompt_sha256"], r)
    missing = [h for h in prompts if h not in gen]

    out_path = os.path.join(args.out, "scores.jsonl")
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            r = json.loads(line)
            if r.get("status") == "ok":
                done.add(r["prompt_sha256"])
    todo = [h for h in gen if h not in done]
    meta = {"model": args.model, "build_info": get(f"{base}/props").get("build_info"), "packs": args.packs,
            "prompts": len(prompts), "answered": len(gen), "missing_answer": len(missing), "todo": len(todo),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": os.uname().nodename}
    print(f"[{args.model}] score: {meta}", flush=True)

    stats = {"ok": 0, "token_mismatch": 0, "error": 0}
    t0 = time.time()
    with open(out_path, "a") as fout:
        for i, h in enumerate(todo, 1):
            row, g = prompts[h], gen[h]
            other = LABELS[1] if g["label"] == LABELS[0] else LABELS[0]
            res, err = None, None
            for attempt in range(4):
                try:
                    res = score_label(base, systems[row["system_sha256"]], row["user"], chat_kwargs, other)
                    break
                except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
                    err = repr(e)
                    time.sleep(2 ** attempt)
            if res is None:
                res = {"status": "error", "error": err}
            rec = {"prompt_sha256": h, "model": args.model, "generated": g["label"], "ll_generated": g["seq_logprob"],
                   "scored": other, "ll_scored": res.get("ll"), "tokens_scored": res.get("tokens"),
                   "status": res["status"]}
            if res["status"] == "ok":
                ll = {g["label"]: g["seq_logprob"], other: res["ll"]}
                d = ll[LABELS[0]] - ll[LABELS[1]]
                rec["p_dis_seq"] = 1.0 / (1.0 + math.exp(-d)) if d > -700 else 0.0
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats[res["status"] if res["status"] in stats else "error"] += 1
            if i % 500 == 0:
                fout.flush()
                print(f"[{args.model}] score {i}/{len(todo)} {i / (time.time() - t0):.2f}/s", flush=True)
    stats["seconds"] = round(time.time() - t0, 1)

    # check: forcing the generated label must reproduce run.py's log-probability
    check = {"n": 0, "max_abs_ll_diff": None}
    if args.check and gen:
        sample = random.Random(SEED).sample(sorted(gen), min(args.check, len(gen)))
        diffs = []
        for h in sample:
            g = gen[h]
            res = score_label(base, systems[prompts[h]["system_sha256"]], prompts[h]["user"], chat_kwargs, g["label"])
            if res["status"] == "ok":
                diffs.append(abs(res["ll"] - g["seq_logprob"]))
        check = {"n": len(diffs), "max_abs_ll_diff": max(diffs) if diffs else None}
    summary = {"meta": meta, "score": stats, "check": check}
    print(f"[{args.model}] score done: {summary['score']} check: {check}", flush=True)
    with open(os.path.join(args.out, f"score_summary_{int(time.time())}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    bad = stats["token_mismatch"] + stats["error"] + len(missing)
    sys.exit(3 if bad else 0)


if __name__ == "__main__":
    main()
