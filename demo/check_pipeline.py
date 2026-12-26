"""Check a completed demo without loading weights or the GPU runtime."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def check(folder):
    folder = Path(folder)
    raw = json.loads((folder / "generated.json").read_text())
    src = folder / "evaluated.csv"
    dst = folder / "scores.csv"
    profile = json.loads((folder / "scores.csv.run.json").read_text())
    a, b = (pd.read_csv(p, keep_default_na=False) for p in (src, dst))
    if not len(a) or not a.equals(b[a.columns]) or len(a) != profile["scored"]:
        raise ValueError("The scored inputs differ from the evaluation table.")
    if a.duplicated(["description", "smiles"]).any():
        raise ValueError("Duplicate prompt and molecule.")
    if not set(a.description) <= {prompt for prompt, _ in raw}:
        raise ValueError("Unknown prompt in the evaluation table.")
    if not np.isfinite(b.score).all() or not b.score.between(0, 1).all():
        raise ValueError("Scores must be finite and in [0, 1].")
    for file, key in [(src, "input_sha256"), (dst, "output_sha256")]:
        if hashlib.sha256(file.read_bytes()).hexdigest() != profile[key]:
            raise ValueError(f"{file.name} differs from the recorded run.")
    print(json.dumps(dict(prompts=len(raw), draws=sum(len(v) for _, v in raw),
                          scored=len(a), variant=profile["variant"],
                          readout=profile["readout"])))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
