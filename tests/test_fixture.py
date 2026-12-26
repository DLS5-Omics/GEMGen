"""File-level checks for the documented offline workflow."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class TestFixture(unittest.TestCase):
    def test_expected_csv(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "with spaces" / "output.csv"
            subprocess.run([sys.executable, "-m", "gemgen.evaluation",
                            "--input_json", "demo/evaluation_fixture.json",
                            "--output_csv", str(out), "--evaluate_hit",
                            "--gt_csv", "demo/references_fixture.csv"], cwd=ROOT, check=True)
            expected = pd.read_csv(ROOT / "demo/evaluation_expected.csv")
            pd.testing.assert_frame_equal(pd.read_csv(out), expected)

    def test_corrupt_checkpoint_rejected_before_model_construction(self):
        with tempfile.TemporaryDirectory() as temp:
            model = Path(temp) / "model.safetensors"
            model.write_bytes(b"invalid")
            # Exercise failure through the public loader, before model construction.
            from types import SimpleNamespace
            import torch
            from gemgen.scorer import GEMGenScorer
            args = SimpleNamespace(model_path=model, tokenizer_path=temp,
                                   dict_path=temp)
            with self.assertRaisesRegex(ValueError, "Unknown checkpoint"):
                GEMGenScorer.from_files(args, torch.float32)
