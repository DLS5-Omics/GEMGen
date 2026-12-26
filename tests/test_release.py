"""Opt-in integration tests with a local, trusted export. No downloads."""
import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from gemgen.scorer import GEMGenScorer


@unittest.skipUnless(os.environ.get("GEMGEN_TEST_SCORER"), "Set GEMGEN_TEST_SCORER to an export directory.")
class TestRelease(unittest.TestCase):
    def test_real_export(self):
        ckpt = Path(os.environ["GEMGEN_TEST_SCORER"])
        device = os.environ.get("GEMGEN_TEST_DEVICE", "cpu")
        args = SimpleNamespace(model_path=ckpt / "model.safetensors", dict_path=ckpt,
                               tokenizer_path=ckpt, device=device, max_len=8192,
                               batch_size=3, variant=os.environ.get("SCORER_VARIANT", "auto"))
        model = GEMGenScorer.from_files(args, torch.float32)
        data = pd.read_csv(Path(__file__).resolve().parents[1] / "data/scorer_test_demo.tsv",
                           sep="\t").iloc[[0, 1, 0]]
        first = model.score_frame(data.assign(label=[0, 1, 0], score=[1, 0, 1]))
        second = model.score_frame(data.assign(label=[1, 0, 1], score=[0, 1, 0]))
        torch.testing.assert_close(first, second, atol=0, rtol=0)
        torch.testing.assert_close(first[0], first[2])
        actual = model.score_samples(data.description.tolist(), data.smiles.tolist())
        torch.testing.assert_close(first.sigmoid(), torch.tensor(actual))
