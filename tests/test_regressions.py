"""CPU regression tests. No model download or GPU required."""
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import torch
from transformers import LlamaConfig

from gemgen import checkpoint, evaluation
from gemgen.dataset import ScorerDataset, encode_pair, read_table
from gemgen.generator import GEMGenGenerator, release_completed, validate_sampling
from gemgen.scorer import GEMGenScorer
from gemgen.utils import atomic_write, ensure_distinct_output


class TinyTokenizer:
    pad_token_id = 128256
    unk_token_id = 128257
    smiles_re = re.compile(r".")

    def encode(self, text, **kwargs):
        desc, smiles = text.split(" <mol>")
        assert smiles.endswith("</mol>")
        return [128000] + [4] * len(desc) + [128258] + [5] * len(smiles[:-6]) + [128259]


class TestEvaluation(unittest.TestCase):
    def test_zero_and_missing(self):
        calc = evaluation.calculate_max_similarity_for_molecule
        fps = {"O": evaluation.smiles_to_fp("O")}
        self.assertEqual(calc("C", ["O"], fps), (0.0, "O"))
        self.assertEqual(calc("C", ["bad"], fps), (None, None))
        self.assertEqual(calc("C", [], fps), (None, None))
        self.assertEqual(calc("", ["O"], fps), (None, None))

    def test_gt_merge_and_no_cross_prompt(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "gt.csv"
            path.write_text("description,smiles\nA,C\nA,O;N\nB,\nD,O\n")
            df = pd.DataFrame({"description": ["A","B","C","D"], "smiles": ["C"]*4})
            out = evaluation.add_similarity_to_ground_truth(df, path)
            self.assertEqual(out.max_similarity_to_gt.tolist()[0], 1.)
            self.assertEqual(out.max_similarity_to_gt.isna().tolist(), [False, True, True, False])
            self.assertEqual(out.max_similarity_to_gt.iloc[-1], 0.)
            self.assertEqual(out.most_similar_gt_smiles.iloc[-1], "O")

    def test_generator_input_checks(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "candidates.json"
            for invalid in ([], {}, [["A","CO"]], [["A",["Error"]]], [["A",[""]]]):
                path.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    evaluation.process_generator_results(path)
            path.write_text(json.dumps([["A",["OC","CO"]],["A",["CO"]],["B",["CO"]]]))
            out = evaluation.process_generator_results(path)
            self.assertEqual(out.description.tolist(), ["A","B"])
            self.assertEqual(out.smiles.tolist(), ["CO","CO"])

    def test_output_guard(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.csv"
            path.write_text("existing")
            def interrupt(p):
                p.write_text("partial")
                raise RuntimeError("test failure")
            with self.assertRaises(RuntimeError):
                atomic_write(path, interrupt)
            self.assertEqual(path.read_text(), "existing")
            with self.assertRaises(ValueError):
                ensure_distinct_output(path, path)

    def test_bad_delimited_input(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.csv"
            for text in ("description,smiles,smiles\n", "description,smiles\na,b,c\n"):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    read_table(path)

    def test_sampling(self):
        for args in [(0,1,3,1,.95),(2,0,3,1,.95),(2,1,3,0,1),(2,1,3,1,2)]:
            with self.assertRaises(ValueError):
                validate_sampling(*args)
        gen = GEMGenGenerator.__new__(GEMGenGenerator)
        gen.tokenizer = SimpleNamespace(eos_token="EOS", decode=lambda x: x)
        self.assertEqual(gen.decode_and_process("<mol><m>C</mol>EOS"), "C")
        self.assertTrue(gen.decode_and_process("<mol><m>C").startswith("Error"))

    def test_parallel_cleanup(self):
        engine = SimpleNamespace(has_unfinished_requests=lambda: True, seq_id_to_seq_group={"x": None})
        model = SimpleNamespace(llm_engine=engine)
        with self.assertRaises(RuntimeError):
            release_completed(model, "0.7.3")
        group = SimpleNamespace(streaming=False, output_produced=True, to_be_finished={},
                                finished_reqs={"x": SimpleNamespace(is_finished=lambda: True)})
        engine.seq_id_to_seq_group["x"] = group
        engine.has_unfinished_requests = lambda: False
        release_completed(model, "0.7.3")
        self.assertFalse(engine.seq_id_to_seq_group)


class TestScoring(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        d = Path(self.folder.name)
        cfg = LlamaConfig(hidden_size=8, intermediate_size=16, num_attention_heads=2,
                          num_key_value_heads=2, num_hidden_layers=1, vocab_size=130239,
                          max_position_embeddings=128)
        cfg.save_pretrained(d)
        self.args = SimpleNamespace(dict_path=d, tokenizer_path=d, model_path=d/"bad.safetensors",
                                    batch_size=2, max_len=32, device="cpu")
        self.model = GEMGenScorer(self.args).eval()
        self.model._tokenizer = TinyTokenizer()

    def ready(self):
        self.model.load_state_dict(self.model.state_dict())

    def test_reject_incomplete_load_even_after_success(self):
        self.ready()
        for bad in ["num_head.fc1.weight","num_head.fc2.bias","model.embed_tokens.weight"]:
            state = self.model.state_dict()
            del state[bad]
            with self.assertRaises(RuntimeError):
                self.model.load_state_dict(state)
            with self.assertRaises(RuntimeError):
                self.model.score_samples(["a"], ["C"])
        with self.assertRaises(ValueError):
            self.model.load_state_dict({}, strict=False)

    def test_unknown_and_mismatched_checkpoint(self):
        self.args.model_path.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "Unknown checkpoint"):
            checkpoint.verify_checkpoint(self.args)
        self.args.expected_sha256 = "0" * 64
        with self.assertRaisesRegex(ValueError, "mismatch"):
            checkpoint.verify_checkpoint(self.args)
        self.args.expected_sha256 = checkpoint.sha256(self.args.model_path)
        self.args.variant = "historical"
        with self.assertRaisesRegex(ValueError, "historical"):
            checkpoint.verify_checkpoint(self.args)

    def test_nonfinite_weights(self):
        state = self.model.state_dict()
        state["num_head.fc2.bias"] = torch.tensor([float("nan")])
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            self.model.load_state_dict(state)

    def test_oversize_and_invalid_rows(self):
        self.ready()
        frame = pd.DataFrame({"description":["a","x"*300,"b","c"], "smiles":["C","C","CO",""]},
                             index=[22,4,22,9])
        def dataset(policy):
            return ScorerDataset(None, None, 32, frame=frame, tokenizer=TinyTokenizer(), on_invalid=policy)
        with self.assertRaisesRegex(ValueError, "Record 2"):
            dataset("error")
        ds = dataset("keep")
        self.assertEqual(list(ds.errors), [1,3])
        actual = self.model.score_dataset(ds)
        self.assertEqual(actual.isnan().tolist(), [False,True,False,True])
        torch.testing.assert_close(actual[[0,2]], self.model.score_frame(frame.iloc[[0,2]]))
        with self.assertRaises(ValueError):
            self.model.score_samples(["a"], ["C","C"])

    def test_end_position_and_label_invariance(self):
        self.ready()
        frame = pd.DataFrame({"description":["a","long prompt"], "smiles":["C","OC"]})
        ds = ScorerDataset(None, None, frame=frame, tokenizer=TinyTokenizer())
        batch = ds.collate_fn([ds[0], ds[1]])
        idx = batch["num_idxs"].argmax(1)
        self.assertEqual(batch["input_ids"][torch.arange(2),idx].tolist(), [128259]*2)
        self.assertEqual(batch["input_ids"][0,-2:].tolist(), [128256]*2)
        a = self.model.score_frame(frame.assign(label=[0,1],score=[0.,1.]))
        b = self.model.score_frame(frame.assign(label=[1,0],score=[1.,0.]))
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        batch["num_idxs"] = batch["num_idxs"].roll(1,1)
        with self.assertRaises(ValueError):
            self.model.predict_batch(batch, "cpu")

    def test_no_silent_truncation(self):
        for value in ("", "C<malformed>", "C ?", "bad"):
            with self.assertRaises(ValueError):
                encode_pair(TinyTokenizer(),"test",value)

    def test_bad_predictions(self):
        self.ready()
        with patch.object(self.model, "score_logits", return_value=torch.tensor([float("nan")])):
            with self.assertRaises(RuntimeError):
                self.model.score_samples(["a"],["CO"])


if __name__ == "__main__":
    unittest.main()
