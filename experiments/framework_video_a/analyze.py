"""Video A measures and hypotheses HA1 to HA4 from scores.npz (run.py).

Frame-level AP is the standard XD-Violence one (every frame of every test clip, 24 fps), with each
frame taking the score of its 4-second caption segment. Ground truth: annotations.txt with names
normalised (14 entries end in ".mp4"; C3 evaluate.py reads them the same way since its fix).
S1 to S4 are recomputed the same way from their C3 run files, so the comparison is paired.

  python analyze.py --c3-runs ~/data/XD-Violence/runs --out results/video_a.json
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "c3_agents"))
import evaluate as c3  # noqa: E402

CLASSES = ["normal", "B1", "B2", "B4", "B5", "B6", "G"]
VOTE = {"M1", "M3_5", "M3_20", "M4", "DEV_M1"}
SEED, B = 2026, 2000
IOUS = [0.1, 0.2, 0.3, 0.4, 0.5]


def ap(y, s):
    """Average precision (sklearn definition), fast path for the bootstrap."""
    o = np.argsort(-s, kind="mergesort")
    y, s = y[o], s[o]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[last]
    fp = (last + 1) - tp
    P = tp[-1]
    if P == 0:
        return np.nan
    rec = tp / P
    prec = tp / (tp + fp)
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))


def binary(name, s):
    if name in VOTE:
        p = s / np.maximum(s.sum(1, keepdims=True), 1e-9)
        return 1 - p[:, 0]
    return s[:, 1:].max(1) - s[:, 0]


def frames_of(clips, seg_clip, seg_t0, score, frame_counts, files):
    """Per-clip frame score arrays: each frame takes the score of its caption segment."""
    by = defaultdict(list)
    for i, (c, t) in enumerate(zip(seg_clip, seg_t0)):
        by[c].append((t, i))
    out = {}
    for c in clips:
        info = frame_counts[files[c]]
        n, fps = info["frames"], info["fps"]
        segs = sorted(by[c])
        starts = np.array([t for t, _ in segs])
        vals = score[[i for _, i in segs]]
        sec = np.arange(n) / fps
        k = np.clip(np.searchsorted(starts, sec, side="right") - 1, 0, len(segs) - 1)
        out[c] = vals[k]
    return out


def truth_frames(clips, truth, frame_counts, fixed):
    out = {}
    for c in clips:
        t = truth[c]
        n = frame_counts[t["file"]]["frames"]
        y = np.zeros(n, bool)
        for a, b in (fixed[c] if fixed is not None else t["frame_intervals"]):
            y[a:b] = True
        out[c] = y
    return out


def c3_frames(run, clips, truth, frame_counts):
    out = {}
    for c in clips:
        info = frame_counts[truth[c]["file"]]
        n, fps = info["frames"], info["fps"]
        r, score = run[c], float(run[c]["score"])
        segs = r.get("segments", [])
        if segs:
            sc = np.zeros(n)
            for a, b in segs:
                sc[int(a * fps):int(np.ceil(b * fps))] = score
        else:
            sc = np.full(n, score)
        out[c] = sc
    return out


def boot_frame_ap(ys, ss_list, clips, rng):
    """Bootstrap over clips: AP for each score set, same resamples for all (paired)."""
    vals = [[] for _ in ss_list]
    idx_all = np.arange(len(clips))
    for _ in range(B):
        pick = [clips[i] for i in rng.choice(idx_all, len(clips))]
        y = np.concatenate([ys[c] for c in pick])
        for j, ss in enumerate(ss_list):
            vals[j].append(ap(y, np.concatenate([ss[c] for c in pick])))
    return [np.array(v) for v in vals]


def ci(v):
    v = v[~np.isnan(v)]
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def proposals(clip_ids, t0, t1, S):
    """VadCLIP-style detections, own implementation: per clip, runs of consecutive segments whose
    top class (normal included) is c give one proposal of class c scored by its mean class score."""
    props = []
    order = np.lexsort((t0, clip_ids))
    top = S.argmax(1)
    i = 0
    while i < len(order):
        j = i
        a = order[i]
        while j + 1 < len(order) and clip_ids[order[j + 1]] == clip_ids[a] and top[order[j + 1]] == top[a]:
            j += 1
        c = top[a]
        if c != 0:
            run = order[i:j + 1]
            props.append((clip_ids[a], int(c), float(t0[run[0]]), float(t1[run[-1]]), float(S[run, c].mean())))
        i = j + 1
    return props


def detection_map(props, gt):
    """ActivityNet-style mAP over the six violence classes at each IoU threshold."""
    res = {}
    for iou in IOUS:
        aps = []
        for c in range(1, len(CLASSES)):
            g = [(clip, a, b) for clip, cl, a, b in gt if cl == c]
            if not g:
                continue
            p = sorted([x for x in props if x[1] == c], key=lambda x: -x[4])
            used = set()
            tp = []
            for clip, _, a, b, _ in p:
                best, bi = 0, None
                for k, (gc, ga, gb) in enumerate(g):
                    if gc != clip or k in used:
                        continue
                    inter = max(0, min(b, gb) - max(a, ga))
                    u = max(b, gb) - min(a, ga)
                    if u > 0 and inter / u > best:
                        best, bi = inter / u, k
                if best >= iou:
                    used.add(bi)
                    tp.append(1)
                else:
                    tp.append(0)
            tp = np.array(tp)
            if len(tp) == 0:
                aps.append(0.0)
                continue
            ctp = np.cumsum(tp)
            prec = ctp / np.arange(1, len(tp) + 1)
            rec = ctp / len(g)
            aps.append(float(np.sum(prec * tp) / len(g)))
        res[str(iou)] = round(float(np.mean(aps)) * 100, 2)
    res["avg"] = round(float(np.mean([res[str(i)] for i in IOUS])), 2)
    return res


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--dir", default=str(Path.home() / "data/video_a"))
    ap_.add_argument("--data", default=str(Path.home() / "data/XD-Violence"))
    ap_.add_argument("--c3-runs", default=str(Path.home() / "data/XD-Violence/runs"))
    ap_.add_argument("--out", default=str(HERE / "results/video_a.json"))
    ap_.add_argument("--boot", type=int, default=2000, help="bootstrap resamples (2000 for the reported run)")
    a = ap_.parse_args()
    global B
    B = a.boot
    d, data = Path(a.dir), Path(a.data)
    seg = {r["id"]: r for r in csv.DictReader(open(d / "segments.csv"))}
    sc = np.load(d / "scores.npz")
    ids = sc["ids"]
    rows = [seg[i] for i in ids]
    clip = np.array([r["clip"] for r in rows])
    t0 = np.array([float(r["t0"]) for r in rows])
    t1 = np.array([float(r["t1"]) for r in rows])
    Y = np.zeros((len(rows), len(CLASSES)), int)
    for n, r in enumerate(rows):
        for c in r["labels"].split("|"):
            Y[n, CLASSES.index(c)] = 1
    methods = [m for m in ["M1", "M2", "M3_5", "M3_20", "M4", "Z0", "DEV_M1", "DEV_M2"] if m in sc]

    pre = data / "precheck" / "clips.csv"
    truth = c3.load_truth(data / "graphs", data / "annotations.txt", pre if pre.exists() else None)
    frame_counts = json.loads((data / "test_frames.json").read_text())
    files = {c: truth[c]["file"] for c in truth}
    fixed = {}
    for line in open(data / "annotations.txt"):
        p = line.split()
        if p:
            name = p[0][:-4] if p[0].endswith(".mp4") else p[0]
            nums = list(map(int, p[1:]))
            fixed[name] = list(zip(nums[::2], nums[1::2]))
    fixed_by_clip = {c: fixed.get(truth[c]["file"][:-4], []) for c in truth}
    clips = sorted(truth)
    y_fixed = truth_frames(clips, truth, frame_counts, fixed_by_clip)
    cat = lambda dct: np.concatenate([dct[c] for c in clips])

    res = {"segments": len(rows), "methods": {}, "c3_systems": {}, "hypotheses": {}}
    frame_scores = {}
    for m in methods:
        S = sc[m]
        b = binary(m, S)
        fs = frames_of(clips, clip, t0, b, frame_counts, files)
        frame_scores[m] = fs
        pred = S.argmax(1)
        y_single = np.array([p if Y[n, p] else int(np.argmax(Y[n])) for n, p in enumerate(pred)])
        per_class = {CLASSES[c]: round(ap(Y[:, c].astype(bool), S[:, c]), 4) for c in range(1, len(CLASSES))}
        res["methods"][m] = {
            "frame_ap_fixed": round(ap(cat(y_fixed), cat(fs)), 4),
            "segment_ap_violent": round(ap(Y[:, 0] == 0, b), 4),
            "class_ap": per_class,
            "violence_map": round(float(np.mean(list(per_class.values()))), 4),
            "macro_f1_7": round(float(f1_score(y_single, pred, average="macro", labels=list(range(7)))), 4),
            "clip_auc": None,
        }
        clip_score = defaultdict(float)
        for c, v in zip(clip, b):
            clip_score[c] = max(clip_score[c], v)
        yc = [truth[c]["violent"] for c in clips]
        res["methods"][m]["clip_auc"] = round(float(roc_auc_score(yc, [clip_score[c] for c in clips])), 4)

    # fine-grained detection mAP (VadCLIP-style, own implementation): ground truth intervals carry
    # every class of their clip
    gt = []
    for c in clips:
        cls = [x for x in re.findall(r"(B1|B2|B4|B5|B6|G)", truth[c]["file"].split("label_")[-1])]
        for a_, b_ in fixed_by_clip[c]:
            for k in cls:
                gt.append((c, CLASSES.index(k), a_ / 24, b_ / 24))
    for m in methods:
        S = sc[m]
        if m in VOTE:
            S = S / np.maximum(S.sum(1, keepdims=True), 1e-9)
        res["methods"][m]["detection_map"] = detection_map(proposals(clip, t0, t1, S), gt)

    # C3 systems, same frame-level AP under both truths
    c3_scores = {}
    for name in ["s1_omni", "s2.jsonl", "s3.jsonl", "s3v2.jsonl", "s4.jsonl"]:
        p = Path(a.c3_runs) / name
        if not p.exists():
            continue
        run = c3.clip_segments(c3.load_run(p), truth)
        fs = c3_frames(run, clips, truth, frame_counts)
        key = name.split(".")[0].replace("_omni", "")
        c3_scores[key] = fs
        res["c3_systems"][key] = {"frame_ap_fixed": round(ap(cat(y_fixed), cat(fs)), 4)}

    # bands
    band = sc["band"]
    viol = Y[:, 0] == 0
    res["bands"] = {"normal_segments_in_normal": round(float(np.mean(band[~viol] == 0)), 4),
                    "violent_in_warning_or_alert": round(float(np.mean(band[viol] >= 1)), 4),
                    "violent_in_alert": round(float(np.mean(band[viol] == 2)), 4),
                    "share_by_band": {str(k): int(np.sum(band == k)) for k in range(3)}}

    # uncertainty: does it predict M1 errors?
    pred = sc["M1"].argmax(1)
    err = np.array([0 if Y[n, p] else 1 for n, p in enumerate(pred)])
    rng = np.random.default_rng(SEED)
    uc = {}
    for u in ["u_dist", "u_entropy"]:
        v = sc[u]
        bs = []
        cl_idx = defaultdict(list)
        for n, c in enumerate(clip):
            cl_idx[c].append(n)
        keys = list(cl_idx)
        for _ in range(B):
            pick = np.concatenate([cl_idx[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
            if err[pick].min() != err[pick].max():
                bs.append(roc_auc_score(err[pick], v[pick]))
        cov = np.sort(v)
        order = np.argsort(v)
        risk = np.cumsum(err[order]) / np.arange(1, len(v) + 1)
        uc[u] = {"auroc_error": round(float(roc_auc_score(err, v)), 4), "ci": ci(np.array(bs)),
                 "aurc": round(float(risk.mean()), 4), "error_rate": round(float(err.mean()), 4)}
    res["uncertainty"] = uc

    # bootstrap over clips for frame AP: M1, M3_20, M4, DEV_M1 and S3 (paired)
    rng = np.random.default_rng(SEED)
    names = [m for m in ["M1", "M3_20", "M4", "DEV_M1"] if m in frame_scores] + (["s3"] if "s3" in c3_scores else [])
    sets = [frame_scores.get(n, c3_scores.get(n)) for n in names]
    boots = boot_frame_ap(y_fixed, sets, clips, rng)
    bd = dict(zip(names, boots))
    for n in names:
        tgt = res["methods"].get(n, res["c3_systems"].get(n))
        tgt["frame_ap_fixed_ci"] = ci(bd[n])

    # hypotheses
    h = res["hypotheses"]
    if "s3" in bd:
        diff = bd["M1"] - bd["s3"]
        h["HA1"] = {"M1_minus_S3_frame_ap": round(res["methods"]["M1"]["frame_ap_fixed"] - res["c3_systems"]["s3"]["frame_ap_fixed"], 4),
                    "ci": ci(diff), "reading": "passes if the CI is not entirely below 0 and the point estimate is >= 0"}
    # HA2: ratio of violence mAP (segment level), bootstrap over clips
    cl_idx = defaultdict(list)
    for n, c in enumerate(clip):
        cl_idx[c].append(n)
    keys = list(cl_idx)
    ratios = []
    rng = np.random.default_rng(SEED)
    for _ in range(B):
        pick = np.concatenate([cl_idx[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        def vmap(S):
            v = [ap(Y[pick, c].astype(bool), S[pick, c]) for c in range(1, len(CLASSES))]
            return np.nanmean(v)
        ratios.append(vmap(sc["M3_20"]) / vmap(sc["M1"]))
    h["HA2"] = {"ratio_M3_20_over_M1_violence_map": round(res["methods"]["M3_20"]["violence_map"] / res["methods"]["M1"]["violence_map"], 4),
                "ci": ci(np.array(ratios)), "reading": "passes if the ratio is >= 0.90 and its CI is not entirely below 0.90"}
    h["HA3"] = {"u_dist": uc["u_dist"], "u_entropy": uc["u_entropy"], "reading": "passes if the AUROC CI of either signal is above 0.5"}
    h["HA4"] = {"cross_fit_minus_dev_frame_ap": round(res["methods"]["M1"]["frame_ap_fixed"] - res["methods"]["DEV_M1"]["frame_ap_fixed"], 4),
                "ci": ci(bd["M1"] - bd["DEV_M1"]), "reading": "passes if the loss is below 0.05 (point estimate)"}
    res["chosen"] = json.load(open(d / "chosen.json"))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ["methods", "c3_systems", "hypotheses"]}, indent=1)[:6000])


if __name__ == "__main__":
    main()
