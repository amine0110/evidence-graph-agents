"""Inference runner. Standard library only, so it runs unchanged on the Mac and on the cluster.

Label mode (neutral, paraphrase, conflict-aware prompts): the chat template is applied by the server,
the answer is prefilled with '{"label": "' and constrained by a grammar to the two label strings.
The two labels differ at their first character, so the model's raw (pre-grammar) probability of each
label is read from the first generated position; the rest of the string is checked to be near certain.

M4c mode: free JSON generation as in the earlier run, parsed for "verdict" (no probabilities).

Usage:
  python3 lcp/run.py --url http://127.0.0.1:8090 --model SLUG --packs packs/tier1.jsonl packs/tier2.jsonl \
      --out results/raw/SLUG --parallel 8 [--manifest config/PACKS_MANIFEST.json] [--determinism 200]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request

PREFILL = '{"label": "'
LABELS = ("DISINFORMATION", "NOT_DISINFORMATION")
GRAMMAR = 'root ::= ("DISINFORMATION" | "NOT_DISINFORMATION") "\\"}"'
SEED = 17
N_PROBS = 20


def post(url, body, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def get(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def branch_probs(top):
    """Sum raw probabilities of first-position tokens that start each label."""
    p = {LABELS[0]: 0.0, LABELS[1]: 0.0}
    for t in top:
        tok = t.get("token", "")
        if not tok:
            continue
        lp = t.get("logprob")
        pr = math.exp(lp) if lp is not None else t.get("prob", 0.0)
        # the two labels differ at their first character, so a token can start at most one of them
        for lab in LABELS:
            if lab.startswith(tok):
                p[lab] += pr
    return p


def classify_label(base, system, user, chat_kwargs):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    tpl = post(f"{base}/apply-template", {"messages": msgs, "chat_template_kwargs": chat_kwargs})
    prompt = tpl["prompt"] + PREFILL
    r = post(f"{base}/completion", {
        "prompt": prompt, "n_predict": 16, "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0,
        "repeat_penalty": 1.0, "seed": SEED, "grammar": GRAMMAR, "n_probs": N_PROBS,
        "post_sampling_probs": False, "cache_prompt": False})
    content = r.get("content", "")
    label = content.split('"')[0]
    if label not in LABELS:
        return {"status": "parse_fail", "raw": content}
    steps = r.get("completion_probabilities") or []
    if not steps:
        return {"status": "no_probs", "raw": content, "label": label}
    first = branch_probs(steps[0].get("top_logprobs") or [])
    mass = first[LABELS[0]] + first[LABELS[1]]
    # log-probability of the chosen label string under the raw distribution (all tokens up to the closing quote)
    seq_lp, n_tok = 0.0, 0
    for s in steps:
        if s.get("token", "").startswith('"'):
            break
        seq_lp += s.get("logprob", 0.0)
        n_tok += 1
    return {"status": "ok", "raw": content, "label": label, "yi_pred": int(label == LABELS[0]),
            "p_dis": (first[LABELS[0]] / mass) if mass > 0 else None, "p_first_mass": mass,
            "p_first": first, "seq_logprob": seq_lp, "seq_tokens": n_tok,
            "first_token": steps[0].get("token"), "prompt_tokens": r.get("tokens_evaluated")}


_JSON_RE = re.compile(r"\{[\s\S]*\}")
_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.I)


def parse_m4c(text):
    t = _THINK_RE.sub("", text or "").strip()
    t = re.sub(r"^```(?:json)?|```$", "", t.strip(), flags=re.M).strip()
    cands = [t] + _JSON_RE.findall(t)
    for c in cands:
        try:
            o = json.loads(c)
        except Exception:
            continue
        if isinstance(o, dict):
            v = o.get("verdict", o.get("label"))
            if isinstance(v, str) and v.strip().upper().replace(" ", "_") in LABELS:
                return v.strip().upper().replace(" ", "_")
    m = re.fullmatch(r"\W*(DISINFORMATION|NOT_DISINFORMATION)\W*", t, re.I)
    return m.group(1).upper() if m else None


def classify_m4c(base, system, user, chat_kwargs):
    r = post(f"{base}/v1/chat/completions", {
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0.0, "top_k": 0, "top_p": 1.0, "seed": SEED, "max_tokens": 512,
        "cache_prompt": False, "chat_template_kwargs": chat_kwargs})
    msg = r["choices"][0]["message"]
    content = msg.get("content") or ""
    label = parse_m4c(content)
    out = {"raw": content, "finish_reason": r["choices"][0].get("finish_reason"),
           "completion_tokens": r.get("usage", {}).get("completion_tokens")}
    if msg.get("reasoning_content"):
        out["reasoning_present"] = True
    if label is None:
        return {**out, "status": "parse_fail"}
    return {**out, "status": "ok", "label": label, "yi_pred": int(label == LABELS[0])}


def load_systems(path):
    with open(path) as f:
        systems = json.load(f)
    return {hashlib.sha256(v.encode()).hexdigest(): v for v in systems.values()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--packs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--systems", default="config/SYSTEMS.json")
    ap.add_argument("--manifest", default="config/PACKS_MANIFEST.json")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="first N rows per pack (smoke tests only)")
    ap.add_argument("--determinism", type=int, default=0, help="re-run N tier rows and compare")
    ap.add_argument("--chat-kwargs", default='{"enable_thinking": false}')
    args = ap.parse_args()
    base = args.url.rstrip("/")
    chat_kwargs = json.loads(args.chat_kwargs)
    os.makedirs(args.out, exist_ok=True)
    systems = load_systems(args.systems)

    # ---- gate: packs must be exactly the frozen ones
    manifest = json.load(open(args.manifest))
    for p in args.packs:
        tier = os.path.basename(p).replace(".jsonl", "")
        want = manifest["packs"][tier]["sha256"]
        got = sha256_file(p)
        if got != want:
            sys.exit(f"GATE FAIL: {p} sha256 {got} != manifest {want}")

    props = get(f"{base}/props")
    meta = {"model": args.model, "build_info": props.get("build_info"), "model_path": props.get("model_path"),
            "n_ctx": props.get("default_generation_settings", {}).get("n_ctx"), "total_slots": props.get("total_slots"),
            "chat_template_sha256": hashlib.sha256((props.get("chat_template") or "").encode()).hexdigest(),
            "chat_kwargs": chat_kwargs, "parallel": args.parallel, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "host": os.uname().nodename, "packs": {p: sha256_file(p) for p in args.packs}}
    # template check: the generation prompt must not open a thinking block
    probe = post(f"{base}/apply-template", {"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": chat_kwargs})
    meta["generation_prompt_tail"] = probe["prompt"][-80:]
    tail = probe["prompt"].rstrip()
    if tail.endswith("<think>") or tail.endswith("<|channel>thought") or tail.endswith("<|think|>"):
        sys.exit(f"GATE FAIL: chat template opens a thinking block: {tail[-60:]!r}")
    with open(os.path.join(args.out, f"run_meta_{int(time.time())}.json"), "w") as f:
        json.dump(meta, f, indent=1)

    # ---- resume + prompt cache across packs of this model
    done, cache = set(), {}
    for fn in os.listdir(args.out):
        if fn.startswith("preds_") and fn.endswith(".jsonl"):
            for line in open(os.path.join(args.out, fn)):
                r = json.loads(line)
                if r.get("status") == "ok":
                    done.add(r["id"])
                    cache.setdefault(r["prompt_sha256"], r)

    lock = threading.Lock()
    summary = {}
    for p in args.packs:
        tier = os.path.basename(p).replace(".jsonl", "")
        rows = [json.loads(l) for l in open(p)]
        if args.limit:
            rows = rows[: args.limit]
        todo = [r for r in rows if r["id"] not in done]
        out_path = os.path.join(args.out, f"preds_{tier}.jsonl")
        fout = open(out_path, "a")
        stats = {"rows": len(rows), "todo": len(todo), "ok": 0, "cached": 0, "parse_fail": 0, "error": 0}
        t0 = time.time()

        def work(row):
            hit = cache.get(row["prompt_sha256"])
            if hit is not None:
                res = {k: v for k, v in hit.items() if k not in ("id", "latency_s", "ts", "dedup_from")}
                res["dedup_from"] = hit["id"]
                return row, res, 0.0
            system = systems[row["system_sha256"]]
            fn = classify_m4c if row["mode"] == "m4c" else classify_label
            for attempt in range(4):
                try:
                    s = time.time()
                    res = fn(base, system, row["user"], chat_kwargs)
                    return row, res, time.time() - s
                except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
                    err = repr(e)
                    time.sleep(2 ** attempt)
            return row, {"status": "error", "error": err}, 0.0

        with cf.ThreadPoolExecutor(args.parallel) as ex:
            for i, (row, res, dt) in enumerate(ex.map(work, todo), 1):
                rec = {"id": row["id"], "prompt_sha256": row["prompt_sha256"], "model": args.model,
                       "latency_s": round(dt, 3), "ts": time.time(), **res}
                with lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if i % 200 == 0:
                        fout.flush()
                        rate = i / (time.time() - t0)
                        print(f"[{args.model}] {tier} {i}/{len(todo)} {rate:.2f}/s", flush=True)
                    if res["status"] == "ok":
                        stats["ok"] += 1
                        stats["cached"] += "dedup_from" in res
                        cache.setdefault(row["prompt_sha256"], rec)
                    else:
                        stats[res["status"] if res["status"] in stats else "error"] += 1
        fout.close()
        stats["seconds"] = round(time.time() - t0, 1)
        summary[tier] = stats
        print(f"[{args.model}] {tier} done: {stats}", flush=True)

    # ---- determinism check: re-query a seeded sample of already-answered label-mode rows (no cache)
    if args.determinism:
        rows = [json.loads(l) for l in open(args.packs[0])]
        rows = [r for r in rows if r["mode"] == "label"]
        sample = random.Random(SEED).sample(rows, min(args.determinism, len(rows)))
        first = {}
        for fn in os.listdir(args.out):
            if fn.startswith("preds_"):
                for line in open(os.path.join(args.out, fn)):
                    r = json.loads(line)
                    if r.get("status") == "ok":
                        first.setdefault(r["prompt_sha256"], r)
        diffs, dp = 0, []
        with cf.ThreadPoolExecutor(args.parallel) as ex:
            res = list(ex.map(lambda r: (r, classify_label(base, systems[r["system_sha256"]], r["user"], chat_kwargs)), sample))
        for r, again in res:
            a = first.get(r["prompt_sha256"])
            if a is None or again.get("status") != "ok":
                continue
            diffs += a["label"] != again["label"]
            if a.get("p_dis") is not None and again.get("p_dis") is not None:
                dp.append(abs(a["p_dis"] - again["p_dis"]))
        det = {"n": len(res), "label_disagreements": diffs, "max_abs_p_dis_diff": max(dp) if dp else None,
               "mean_abs_p_dis_diff": (sum(dp) / len(dp)) if dp else None}
        summary["determinism"] = det
        print(f"[{args.model}] determinism: {det}", flush=True)

    with open(os.path.join(args.out, f"run_summary_{int(time.time())}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    bad = sum(v.get("parse_fail", 0) + v.get("error", 0) for k, v in summary.items() if k != "determinism")
    sys.exit(3 if bad else 0)


if __name__ == "__main__":
    main()
