"""Baseline B4 data: FNC-1 training pairs mapped to the DisStance labels.

FNC-1 (Pomerleau and Rao, 2017; github.com/FakeNewsChallenge/fnc-1) pairs a headline with an
article body. Mapping: agree -> supporting, disagree -> against, discuss -> undetermined,
unrelated -> not_related. anchor_title = headline, candidate_title = body (truncated by the
tokenizer). Only the official training split is used.
"""
import argparse
import hashlib
from pathlib import Path

import pandas as pd

MAP = {"agree": "supporting", "disagree": "against", "discuss": "undetermined", "unrelated": "not_related"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fnc-dir", required=True, help="folder with train_stances.csv and train_bodies.csv")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    d = Path(a.fnc_dir)
    st, bo = pd.read_csv(d / "train_stances.csv"), pd.read_csv(d / "train_bodies.csv")
    df = st.merge(bo, on="Body ID", validate="many_to_one")
    out = pd.DataFrame({"anchor_title": df.Headline, "candidate_title": df.articleBody.str.replace(r"\s+", " ", regex=True),
                        "majority_label": df.Stance.map(MAP)})
    assert out.majority_label.notna().all()
    out.to_csv(a.out, index=False)
    for f in ("train_stances.csv", "train_bodies.csv"):
        print(f, hashlib.sha256((d / f).read_bytes()).hexdigest())
    print(len(out), out.majority_label.value_counts().to_dict())


if __name__ == "__main__":
    main()
