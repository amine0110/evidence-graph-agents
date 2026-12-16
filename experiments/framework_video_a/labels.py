"""Segment table for Video A: caption nodes, segment labels and cross-fit folds.

Runs on the Mac only (reads clips.csv). Writes
  segments.csv       one row per caption node: id, clip, t0, t1, split, group, fold, labels
  captions.jsonl     id + caption text only (no file name, no label), safe to copy to the cluster

A segment is violent when at least half of it lies inside an annotated interval of
annotations.txt (24 fps); it then takes the clip's classes from the file name. Fourteen entries of
annotations.txt end in ".mp4"; names are normalised so those clips keep their intervals.
Folds: 5, grouped by source (file name before "__"), seed 2026, balanced by segment count.
"""
import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

FPS = 24
CLASSES = ["B1", "B2", "B4", "B5", "B6", "G"]
SEED = 2026


def classes(file):
    m = re.search(r"label_([A-Z0-9\-]+)\.mp4$", file)
    return [c for c in m.group(1).split("-") if c in CLASSES]


def load_intervals(path):
    out = {}
    for line in open(path):
        parts = line.split()
        if parts:
            name = parts[0][:-4] if parts[0].endswith(".mp4") else parts[0]
            nums = list(map(int, parts[1:]))
            out[name] = [(a / FPS, b / FPS) for a, b in zip(nums[::2], nums[1::2])]
    return out


def captions(graph_dir, cid):
    for line in open(Path(graph_dir) / f"{cid}.jsonl"):
        d = json.loads(line)
        if d.get("record") == "node" and d.get("kind") == "caption":
            yield d["id"], d["t_obs"][0], d["t_obs"][1], d["content"]["text"]


def build(graphs_root, split, intervals=None):
    rows = []
    for r in csv.DictReader(open(Path(graphs_root) / "clips.csv")):
        cid, file = r["clip_id"], r["file"]
        cls = classes(file)
        iv = intervals.get(file[:-4], []) if intervals is not None else None
        for nid, t0, t1, text in captions(Path(graphs_root) / "video", cid):
            if iv is None:  # dev: clip-level labels only
                lab = cls
            else:
                ov = sum(max(0.0, min(t1, b) - max(t0, a)) for a, b in iv)
                lab = cls if ov >= 0.5 * (t1 - t0) else []
            rows.append({"id": nid, "clip": cid, "t0": t0, "t1": t1, "split": split,
                         "group": file.split("__")[0], "labels": "|".join(sorted(lab)) or "normal",
                         "text": text})
    return rows


def assign_folds(rows, k=5):
    size = defaultdict(int)
    for r in rows:
        size[r["group"]] += 1
    groups = sorted(size)
    random.Random(SEED).shuffle(groups)
    groups.sort(key=lambda g: -size[g])  # stable: shuffled order kept within equal sizes
    load, fold = [0] * k, {}
    for g in groups:
        f = load.index(min(load))
        fold[g] = f
        load[f] += size[g]
    for r in rows:
        r["fold"] = fold[r["group"]]
    return load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "data/XD-Violence"))
    ap.add_argument("--out", default=str(Path.home() / "data/video_a"))
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    test = build(data / "graphs", "test", load_intervals(data / "annotations.txt"))
    load = assign_folds(test)
    dev = build(data / "dev_work/graphs", "dev")
    for r in dev:
        r["fold"] = -1
    rows = test + dev
    with open(out / "segments.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "clip", "t0", "t1", "split", "group", "fold", "labels"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    with open(out / "captions.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "text": r["text"]}) + "\n")
    counts = defaultdict(int)
    for r in test:
        counts[r["labels"]] += 1
    print("test segments", len(test), "dev segments", len(dev), "fold sizes", load)
    print(dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
