"""Decision step: conformal option sets, abstention at 80% coverage, whole-video summary.

Reads the held-out scores of Video A (~/data/video_a/scores.npz, segments.csv) and News
(~/data/news/items.csv); no model is trained or called. Design: DESIGN.md.

  python decision.py --out results/decision.json
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
CLASSES = ["normal", "B1", "B2", "B4", "B5", "B6", "G"]
ALPHA = 0.10
COVER = 0.80
WARMUP = 0.20
FPS = 24


def qhat(nonconf):
    n = len(nonconf)
    level = min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n)
    return float(np.quantile(nonconf, level, method="higher"))


def entropy(P):
    P = np.clip(P, 1e-12, 1)
    P = P / P.sum(1, keepdims=True)
    return -(P * np.log(P)).sum(1)


def ci(v):
    v = np.asarray(v)
    v = v[~np.isnan(v)]
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def set_stats(sets, covered, Y=None):
    size = sets.sum(1)
    k = sets.shape[1]
    out = {"items": int(len(size)), "coverage": round(float(covered.mean()), 4),
           "mean_set_size": round(float(size.mean()), 4),
           "single": round(float(np.mean(size == 1)), 4),
           "several": round(float(np.mean((size > 1) & (size < k))), 4),
           "dont_know": round(float(np.mean((size == 0) | (size == k))), 4)}
    if Y is not None:
        out["coverage_by_class"] = {CLASSES[c]: round(float(covered[Y[:, c] > 0].mean()), 4)
                                    for c in range(Y.shape[1]) if (Y[:, c] > 0).any()}
    return out


def video(d, data, rng_seed=2026, B=2000):
    seg = {r["id"]: r for r in csv.DictReader(open(d / "segments.csv"))}
    sc = np.load(d / "scores.npz")
    ids = sc["ids"]
    rows = [seg[i] for i in ids]
    fold = np.array([int(r["fold"]) for r in rows])
    clip = np.array([r["clip"] for r in rows])
    t0 = np.array([float(r["t0"]) for r in rows])
    t1 = np.array([float(r["t1"]) for r in rows])
    Y = np.zeros((len(rows), len(CLASSES)), int)
    for n, r in enumerate(rows):
        for c in r["labels"].split("|"):
            Y[n, CLASSES.index(c)] = 1
    P = sc["M4"] / np.maximum(sc["M4"].sum(1, keepdims=True), 1e-9)
    true_share = np.where(Y > 0, P, -1).max(1)  # best share among the true labels
    nonconf = 1 - true_share
    ent = entropy(P)
    sets = np.zeros_like(Y, bool)
    answer = np.zeros(len(rows), bool)
    cut = {}
    for f in range(5):
        h, o = fold == f, fold != f
        q = qhat(nonconf[o])
        sets[h] = (1 - P[h]) <= q
        thr = np.quantile(ent[o], COVER)
        answer[h] = ent[h] <= thr
        cut[f] = {"qhat": round(q, 4), "entropy_threshold": round(float(thr), 4)}
    covered = (sets & (Y > 0)).any(1)
    pred = P.argmax(1)
    err = (Y[np.arange(len(Y)), pred] == 0).astype(float)
    res = {"cutoffs": cut, "options": set_stats(sets, covered, Y)}
    msets = np.zeros_like(sets)  # class-conditional (Mondrian) sets
    for f in range(5):
        h, o = fold == f, fold != f
        for c in range(len(CLASSES)):
            cal = o & (Y[:, c] > 0)
            msets[h, c] = (1 - P[h, c]) <= qhat(1 - P[cal, c])
    mcov = (msets & (Y > 0)).any(1)
    res["options_by_class"] = set_stats(msets, mcov, Y)

    # abstention, bootstrap over clips
    by = defaultdict(list)
    for n, c in enumerate(clip):
        by[c].append(n)
    keys = list(by)
    rng = np.random.default_rng(rng_seed)
    diffs, covs, mcovs = [], [], []
    for _ in range(B):
        pick = np.concatenate([by[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        a = answer[pick]
        diffs.append(err[pick][a].mean() - err[pick].mean())
        covs.append(covered[pick].mean())
        mcovs.append(mcov[pick].mean())
    res["options"]["coverage_ci"] = ci(covs)
    res["options_by_class"]["coverage_ci"] = ci(mcovs)
    rc = {}
    for name, v in (("entropy", ent), ("D", sc["D"])):
        o = np.argsort(v)
        risk = np.cumsum(err[o]) / np.arange(1, len(v) + 1)
        rc[name] = round(float(risk.mean()), 4)
    res["abstain"] = {"realised_coverage": round(float(answer.mean()), 4),
                      "error_full": round(float(err.mean()), 4),
                      "error_answered": round(float(err[answer].mean()), 4),
                      "diff": round(float(err[answer].mean() - err.mean()), 4), "ci": ci(diffs),
                      "aurc": rc}

    # whole-video summary
    clips = {r["clip_id"]: r["file"] for r in csv.DictReader(open(data / "graphs/clips.csv"))}
    frames = json.loads((data / "test_frames.json").read_text())
    ann = {}
    for line in open(data / "annotations.txt"):
        p = line.split()
        if p:
            name = p[0][:-4] if p[0].endswith(".mp4") else p[0]
            nums = list(map(int, p[1:]))
            ann[name] = [(a / FPS, b / FPS) for a, b in zip(nums[::2], nums[1::2])]
    viol = 1 - P[:, 0]
    cl, pred_share, true_share_c, peak, violent, inside = [], [], [], [], [], []
    for c, idx in by.items():
        idx = np.array(idx)
        f = clips[c]
        dur = frames[f]["frames"] / frames[f]["fps"]
        iv = ann.get(f[:-4], [])
        cl.append(c)
        pred_share.append(float(np.mean(pred[idx] != 0)))
        true_share_c.append(min(1.0, sum(b - a for a, b in iv) / dur) if dur else 0.0)
        j = idx[np.argmax(viol[idx])]
        peak.append(float(viol[j]))
        violent.append("label_A" not in f)
        inside.append(any(min(t1[j], b) > max(t0[j], a) for a, b in iv))
    pred_share, true_share_c, peak = map(np.array, (pred_share, true_share_c, peak))
    violent, inside = np.array(violent), np.array(inside)
    rng = np.random.default_rng(rng_seed)
    rhos = []
    for _ in range(B):
        i = rng.integers(0, len(cl), len(cl))
        rhos.append(spearmanr(pred_share[i], true_share_c[i]).statistic)
    res["summary"] = {"clips": len(cl),
                      "spearman_share": round(float(spearmanr(pred_share, true_share_c).statistic), 4),
                      "ci": ci(rhos),
                      "peak_inside_annotated_share": round(float(inside[violent].mean()), 4),
                      "violent_clips": int(violent.sum()),
                      "clip_auroc_peak": round(float(roc_auc_score(violent, peak)), 4),
                      "clip_auroc_share": round(float(roc_auc_score(violent, pred_share)), 4)}
    return res


def news(items, B=2000):
    sys.path.insert(0, str(HERE.parent / "c2_reasoning" / "vendor"))
    from lcp_analyze import ClusterBoot  # noqa: E402
    rows = list(csv.DictReader(open(items)))
    rows.sort(key=lambda r: (r["day"], int(r["node"])))
    y = np.array([int(r["yi"]) for r in rows])
    p1 = np.array([float(r["N1"]) for r in rows])
    P = np.stack([1 - p1, p1], 1)  # classes: not fake, fake
    ent = np.array([float(r["entropy"]) if r["entropy"] not in ("", "nan") else np.log(2) for r in rows])
    D = np.array([float(r["D"]) for r in rows])
    comp = np.array([int(r["component"]) for r in rows])
    days = np.array([r["day"] for r in rows])
    nonconf = 1 - P[np.arange(len(y)), y]
    n_warm = int(WARMUP * len(rows))
    start_day = days[n_warm]
    scored = days >= start_day
    sets = np.zeros((len(rows), 2), bool)
    msets = np.zeros((len(rows), 2), bool)
    answer = np.zeros(len(rows), bool)
    for d in sorted(set(days[scored])):
        h = days == d
        past = days < d
        q = qhat(nonconf[past])
        sets[h] = (1 - P[h]) <= q
        for c in (0, 1):
            cal = past & (y == c)
            msets[h, c] = (1 - P[h, c]) <= qhat(1 - P[cal, c])
        answer[h] = ent[h] <= np.quantile(ent[past], COVER)
    s = scored
    Y = np.stack([1 - y, y], 1)
    covered = sets[np.arange(len(y)), y]
    pred = P.argmax(1)
    err = (pred != y).astype(float)
    res = {"scored_items": int(s.sum()), "warmup_items": int((~s).sum()),
           "options": set_stats(sets[s], covered[s])}
    res["options"]["coverage_by_class"] = {"not_fake": round(float(covered[s & (y == 0)].mean()), 4),
                                           "fake": round(float(covered[s & (y == 1)].mean()), 4)}
    mcov = msets[np.arange(len(y)), y]
    res["options_by_class"] = set_stats(msets[s], mcov[s])
    res["options_by_class"]["coverage_by_class"] = {"not_fake": round(float(mcov[s & (y == 0)].mean()), 4),
                                                    "fake": round(float(mcov[s & (y == 1)].mean()), 4)}
    diffs, covs, mcovs = [], [], []
    for w in ClusterBoot(comp[s]).weights():
        a = answer[s]
        e = err[s]
        covs.append(np.average(covered[s], weights=w))
        mcovs.append(np.average(mcov[s], weights=w))
        if w[a].sum() > 0:
            diffs.append(np.average(e[a], weights=w[a]) - np.average(e, weights=w))
    res["options"]["coverage_ci"] = ci(covs)
    res["options_by_class"]["coverage_ci"] = ci(mcovs)
    rc = {}
    for name, v in (("entropy", ent[s]), ("D", D[s])):
        o = np.argsort(v)
        risk = np.cumsum(err[s][o]) / np.arange(1, s.sum() + 1)
        rc[name] = round(float(risk.mean()), 4)
    res["abstain"] = {"realised_coverage": round(float(answer[s].mean()), 4),
                      "error_full": round(float(err[s].mean()), 4),
                      "error_answered": round(float(err[s][answer[s]].mean()), 4),
                      "diff": round(float(err[s][answer[s]].mean() - err[s].mean()), 4), "ci": ci(diffs),
                      "aurc": rc}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=str(Path.home() / "data/video_a"))
    ap.add_argument("--data", default=str(Path.home() / "data/XD-Violence"))
    ap.add_argument("--news", default=str(Path.home() / "data/news/items.csv"))
    ap.add_argument("--out", default=str(HERE / "results/decision.json"))
    a = ap.parse_args()
    res = {"alpha": ALPHA, "target_coverage_abstain": COVER,
           "video": video(Path(a.video), Path(a.data)), "news": news(a.news)}
    v, n = res["video"], res["news"]
    res["hypotheses"] = {
        "HD1": {"video": v["options"]["coverage"], "news": n["options"]["coverage"],
                "passes": all(abs(x - (1 - ALPHA)) <= 0.02 for x in (v["options"]["coverage"], n["options"]["coverage"]))},
        "HD2": {"video": [v["abstain"]["diff"], v["abstain"]["ci"]], "news": [n["abstain"]["diff"], n["abstain"]["ci"]],
                "passes": v["abstain"]["ci"][1] < 0 and n["abstain"]["ci"][1] < 0},
        "HD4": {"video_min_class": min(v["options_by_class"]["coverage_by_class"].values()),
                "news_min_class": min(n["options_by_class"]["coverage_by_class"].values()),
                "passes": min(list(v["options_by_class"]["coverage_by_class"].values())
                              + list(n["options_by_class"]["coverage_by_class"].values())) >= 0.88},
        "HD3": {"spearman": v["summary"]["spearman_share"], "ci": v["summary"]["ci"],
                "passes": v["summary"]["ci"][0] > 0.5},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
