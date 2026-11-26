"""Load a saved C1 edge model (train.py --save) and predict similarity and stance for title pairs.

  from edge_model import EdgeModel
  m = EdgeModel("edge/models/crossfit_g3")
  m.predict([("anchor title - Outlet", "candidate title - Outlet")])
  -> [{"similarity": 0.41, "stance": "undetermined", "stance_probs": [...]}]

Titles are given as in DisStance training, with the outlet suffix ("... - Newsweek").
For C2, an edge whose query title is in cross-fitting group k must come from crossfit_g{k}
(see crossfit_groups.py and frozen/crossfit_titles.csv).

Check after training (cluster): python edge_model.py --model edge/models/all --pairs data/eval_pairs.csv
reloads the model and prints the share of identical stance labels and the largest similarity
difference against the training-time predictions in --preds, when given.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from train import LABELS, text


class EdgeModel(nn.Module):
    def __init__(self, folder, device=None):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        folder = Path(folder)
        meta = torch.load(folder / "heads.pt", map_location="cpu")
        assert meta["encoder"] and meta["labels"] == LABELS
        self.max_len = meta["max_len"]
        self.tok = AutoTokenizer.from_pretrained(folder / "backbone")
        self.lm = AutoModel.from_pretrained(folder / "backbone", dtype=torch.float32)
        h = self.lm.config.hidden_size
        self.sim, self.stance = nn.Linear(h, 1), nn.Linear(h, len(LABELS))
        self.sim.load_state_dict(meta["sim"]); self.stance.load_state_dict(meta["stance"])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device).eval()

    @torch.no_grad()
    def predict(self, pairs, bs=64):
        out = []
        for i in range(0, len(pairs), bs):
            sub = pairs[i:i + bs]
            enc = self.tok([text(a, b) for a, b in sub], padding=True, truncation=True,
                           max_length=self.max_len, return_tensors="pt").to(self.device)
            pooled = self.lm(**enc).last_hidden_state[:, 0].float()
            sims = torch.sigmoid(self.sim(pooled)).squeeze(-1).cpu().tolist()
            probs = self.stance(pooled).softmax(-1).cpu().tolist()
            for s, pr in zip(sims, probs):
                out.append({"similarity": round(s, 5), "stance": LABELS[max(range(4), key=pr.__getitem__)],
                            "stance_probs": [round(x, 5) for x in pr]})
        return out


def main(argv=None):
    import pandas as pd
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--pairs", required=True)
    p.add_argument("--preds", help="training-time preds.jsonl to compare with")
    p.add_argument("--n", type=int, default=256)
    a = p.parse_args(argv)
    pairs = pd.read_csv(a.pairs).set_index("pair_key")
    m = EdgeModel(a.model)
    if a.preds:
        ref = pd.read_json(a.preds, lines=True).head(a.n).set_index("pair_key")
    else:
        ref = pd.DataFrame(index=pairs.index[:a.n])
    sub = pairs.loc[ref.index]
    got = pd.DataFrame(m.predict(list(zip(sub.anchor_title, sub.candidate_title))), index=ref.index)
    res = {"n": len(got), "stance_dist": got.stance.value_counts().to_dict()}
    if a.preds:
        res["same_stance"] = float((got.stance == ref.stance).mean())
        res["max_sim_diff"] = float((got.similarity - ref.similarity).abs().max())
    print(json.dumps(res))


if __name__ == "__main__":
    main()
