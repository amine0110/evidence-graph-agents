"""Video A methods: score every test caption segment with M1 to M4, Z0 and the dev-only graph.

Reads segments.csv (labels.py), emb_qwen3.npz and classes_qwen3.npz (embed.py). Writes
scores.npz: for each method an (N_test, 7) array of class scores (column 0 = normal), plus D,
the band of each segment and the two uncertainty signals. Everything held-out: a test segment is
only ever scored from reference segments of other folds (cross-fit) or from dev clips.

Hyper-parameters are chosen by inner cross-validation inside the four training folds of each outer
fold (criterion: mean per-class segment AP over the six violence classes), never on the held-out fold.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

CLASSES = ["normal", "B1", "B2", "B4", "B5", "B6", "G"]
K_GRID = [5, 10, 20, 50]
DEG_GRID = [10, 20]
SMOOTH_GRID = [0, 1, 2]
SEEDS_PER_CLASS = [5, 20]
ALPHA = 0.99
SEED = 2026
T_PCT = (90, 99)


def onehot(labels):
    y = np.zeros(len(CLASSES), np.float32)
    for c in labels.split("|"):
        y[CLASSES.index(c)] = 1
    return y


def topk_sim(q, d, k, chunk=2048, exclude=None):
    """Top-k cosine similarities of each row of q against d. exclude: (qgroups, dgroups) to mask same group."""
    idx = np.empty((len(q), k), np.int64)
    sim = np.empty((len(q), k), np.float32)
    for s in range(0, len(q), chunk):
        S = q[s:s + chunk] @ d.T
        if exclude is not None:
            qg, dg = exclude
            S[qg[s:s + chunk, None] == dg[None, :]] = -np.inf
        part = np.argpartition(-S, k - 1, axis=1)[:, :k]
        ps = np.take_along_axis(S, part, 1)
        order = np.argsort(-ps, 1)
        idx[s:s + chunk] = np.take_along_axis(part, order, 1)
        sim[s:s + chunk] = np.take_along_axis(ps, order, 1)
    return idx, sim


def vote(idx, sim, Y, k):
    w = np.clip(sim[:, :k], 0, None)[..., None]
    v = (w * Y[idx[:, :k]]).sum(1)
    return v / np.maximum(w.sum(1), 1e-9)


def per_class_max(q, d, Y, chunk=2048):
    out = np.full((len(q), len(CLASSES)), -1.0, np.float32)
    for s in range(0, len(q), chunk):
        S = q[s:s + chunk] @ d.T
        for c in range(len(CLASSES)):
            m = Y[:, c] > 0
            if m.any():
                out[s:s + chunk, c] = S[:, m].max(1)
    return out


def smooth(scores, clip, t0, w):
    if w == 0:
        return scores
    out = scores.copy()
    order = np.lexsort((t0, clip))
    sc, cl = scores[order], clip[order]
    res = np.empty_like(sc)
    n = len(sc)
    for i in range(n):
        lo, hi = i, i
        while lo > 0 and i - lo < w and cl[lo - 1] == cl[i]:
            lo -= 1
        while hi < n - 1 and hi - i < w and cl[hi + 1] == cl[i]:
            hi += 1
        res[i] = sc[lo:hi + 1].mean(0)
    out[order] = res
    return out


def violence_map(scores, Y):
    aps = [average_precision_score(Y[:, c], scores[:, c]) for c in range(1, len(CLASSES)) if Y[:, c].sum() > 0]
    return float(np.mean(aps))


def knn_graph(doc, deg):
    """Symmetric, normalised kNN graph over all rows of doc (no labels used)."""
    from scipy.sparse import coo_matrix, diags
    n = len(doc)
    idx, sim = topk_sim(doc, doc, deg + 1)
    rows = np.repeat(np.arange(n), deg)
    W = coo_matrix((np.clip(sim[:, 1:].ravel(), 0, None), (rows, idx[:, 1:].ravel())), shape=(n, n)).tocsr()
    W = W.maximum(W.T)
    dinv = 1 / np.sqrt(np.maximum(np.asarray(W.sum(1)).ravel(), 1e-9))
    return diags(dinv) @ W @ diags(dinv)


def label_propagation(S, seeds_idx, seeds_Y, iters=30):
    """Zhou et al. (2004) propagation from the seed rows."""
    Y0 = np.zeros((S.shape[0], len(CLASSES)), np.float32)
    Y0[seeds_idx] = seeds_Y
    F = Y0.copy()
    for _ in range(iters):
        F = ALPHA * (S @ F) + (1 - ALPHA) * Y0
    return F / np.maximum(F.sum(1, keepdims=True), 1e-9)


def sample_seeds(ref_rows, Y, n, rng):
    chosen = []
    for c in range(len(CLASSES)):
        pool = [i for i in ref_rows if Y[i, c] > 0]
        chosen += list(rng.choice(pool, min(n, len(pool)), replace=False))
    return np.array(sorted(set(chosen)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path.home() / "data/video_a"))
    a = ap.parse_args()
    d = Path(a.dir)
    seg = list(csv.DictReader(open(d / "segments.csv")))
    emb = np.load(d / "emb_qwen3.npz")
    pos = {i: n for n, i in enumerate(emb["id"])}
    order = np.array([pos[r["id"]] for r in seg])
    Q = emb["query"][order].astype(np.float32)
    D = emb["doc"][order].astype(np.float32)
    split = np.array([r["split"] for r in seg])
    fold = np.array([int(r["fold"]) for r in seg])
    group = np.array([r["group"] for r in seg])
    clip = np.array([r["clip"] for r in seg])
    t0 = np.array([float(r["t0"]) for r in seg])
    Y = np.stack([onehot(r["labels"]) for r in seg])
    test = np.where(split == "test")[0]
    dev = np.where(split == "dev")[0]
    N = len(test)
    tpos = {g: n for n, g in enumerate(test)}
    out = {m: np.zeros((N, len(CLASSES)), np.float32) for m in
           ["M1", "M2", "M3_5", "M3_20", "M4", "Z0", "DEV_M1", "DEV_M2"]}
    Dist = np.zeros(N, np.float32)
    band = np.zeros(N, np.int8)
    u_dist = np.zeros(N, np.float32)
    chosen = {}
    rng = np.random.default_rng(SEED)

    graphs = {deg: knn_graph(D[test], deg) for deg in DEG_GRID}
    cls = np.load(d / "classes_qwen3.npz")
    out["Z0"] = Q[test] @ cls["doc"].astype(np.float32).T

    for f in range(5):
        held = np.where((split == "test") & (fold == f))[0]
        train = np.where((split == "test") & (fold != f))[0]
        # inner CV for k and the smoothing width
        inner = {k: [] for k in K_GRID}
        inner_s = {w: [] for w in SMOOTH_GRID}
        for g in set(fold[train]):
            ih, ir = train[fold[train] == g], train[fold[train] != g]
            idx, sim = topk_sim(Q[ih], D[ir], max(K_GRID))
            for k in K_GRID:
                inner[k].append(violence_map(vote(idx, sim, Y[ir], k), Y[ih]))
        k = max(K_GRID, key=lambda x: np.mean(inner[x]))
        for g in set(fold[train]):
            ih, ir = train[fold[train] == g], train[fold[train] != g]
            idx, sim = topk_sim(Q[ih], D[ir], k)
            v = vote(idx, sim, Y[ir], k)
            for w in SMOOTH_GRID:
                inner_s[w].append(violence_map(smooth(v, clip[ih], t0[ih], w), Y[ih]))
        w = max(SMOOTH_GRID, key=lambda x: np.mean(inner_s[x]))

        idx, sim = topk_sim(Q[held], D[train], max(k, 1))
        hp = [tpos[i] for i in held]
        m1 = vote(idx, sim, Y[train], k)
        out["M1"][hp] = m1
        out["M4"][hp] = smooth(m1, clip[held], t0[held], w)
        pc = per_class_max(Q[held], D[train], Y[train])
        out["M2"][hp] = pc - pc[:, :1]
        u_dist[hp] = 1 - sim[:, 0]

        # distance bands: D = 1 - similarity to the nearest normal reference segment
        normal_ref = train[Y[train, 0] > 0]
        _, sn = topk_sim(Q[held], D[normal_ref], 1)
        Dist[hp] = 1 - sn[:, 0]
        _, sref = topk_sim(Q[normal_ref], D[normal_ref], 1, exclude=(group[normal_ref], group[normal_ref]))
        t1, t2 = np.percentile(1 - sref[:, 0], T_PCT)
        band[hp] = np.where(Dist[hp] < t1, 0, np.where(Dist[hp] < t2, 1, 2))

        # label propagation over all test segments, seeds from the training folds only
        allt = test
        apos = {g: n for n, g in enumerate(allt)}
        deg_score = {}
        for deg in DEG_GRID:  # inner choice of degree: seeds from 3 folds, scored on the 4th
            scores = []
            for g in set(fold[train]):
                ir = train[fold[train] != g]
                ih = train[fold[train] == g]
                s_idx = sample_seeds(list(ir), Y, 20, np.random.default_rng(SEED + g))
                F = label_propagation(graphs[deg], [apos[i] for i in s_idx], Y[s_idx])
                scores.append(violence_map(F[[apos[i] for i in ih]], Y[ih]))
            deg_score[deg] = np.mean(scores)
        deg = max(DEG_GRID, key=deg_score.get)
        for n in SEEDS_PER_CLASS:
            s_idx = sample_seeds(list(train), Y, n, rng)
            F = label_propagation(graphs[deg], [apos[i] for i in s_idx], Y[s_idx])
            out[f"M3_{n}"][hp] = F[[apos[i] for i in held]]
        chosen[f] = {"k": int(k), "smooth": int(w), "degree": int(deg), "T1": float(t1), "T2": float(t2),
                     "inner_k": {kk: float(np.mean(v)) for kk, v in inner.items()},
                     "inner_smooth": {kk: float(np.mean(v)) for kk, v in inner_s.items()},
                     "inner_degree": {kk: float(v) for kk, v in deg_score.items()}}
        print("fold", f, chosen[f], flush=True)

    # dev-only reference graph (clip-level labels), k = median of the chosen k
    kdev = int(np.median([c["k"] for c in chosen.values()]))
    idx, sim = topk_sim(Q[test], D[dev], kdev)
    out["DEV_M1"] = vote(idx, sim, Y[dev], kdev)
    pc = per_class_max(Q[test], D[dev], Y[dev])
    out["DEV_M2"] = pc - pc[:, :1]

    P = np.clip(out["M1"], 1e-9, 1)
    entropy = -(P / P.sum(1, keepdims=True) * np.log(P / P.sum(1, keepdims=True))).sum(1)
    np.savez_compressed(d / "scores.npz", ids=np.array([seg[i]["id"] for i in test]), D=Dist, band=band,
                        u_dist=u_dist, u_entropy=entropy, **out)
    json.dump({"chosen": chosen, "k_dev": kdev}, open(d / "chosen.json", "w"), indent=1)
    print("saved", d / "scores.npz")


if __name__ == "__main__":
    main()
