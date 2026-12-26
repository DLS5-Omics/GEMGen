"""Strict GEMGen scoring at the final molecule token, without answer tokens."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch
import pandas as pd
import transformers
from safetensors.torch import load_file
from torch import nn
from transformers import LlamaConfig, LlamaModel
from transformers.modeling_utils import no_init_weights

if __package__:
    from .checkpoint import sha256, verify_checkpoint
    from .dataset import ScorerDataset, get_tokenizer, loader, read_table
else:
    from checkpoint import sha256, verify_checkpoint
    from dataset import ScorerDataset, get_tokenizer, loader, read_table


class NumMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(4 * dim, 1)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class GEMGenScorer(nn.Module):
    """Compatible with the project loader and score_samples API.

    Load a complete state dictionary strictly, then call eval(). Prefer from_files
    for integrity checks. The LM projection is retained for file compatibility.
    """
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.config = LlamaConfig.from_pretrained(str(args.dict_path), local_files_only=True)
        self.config._attn_implementation = "sdpa"
        self.model = LlamaModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        self.num_head = NumMLP(self.config.hidden_size)
        self._loaded = False
        self._tokenizer = None

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        self._loaded = False
        if not strict:
            raise ValueError("Partial loading is disabled for this scorer.")
        if any(not torch.is_tensor(t) or not t.is_floating_point() for t in state_dict.values()):
            raise ValueError("Expected a complete floating point state dictionary.")
        result = super().load_state_dict(state_dict, strict=True, **kwargs)
        for name, t in self.state_dict().items():
            for block in t.reshape(-1).split(4_000_000):
                if not torch.isfinite(block).all():
                    raise ValueError(f"Non-finite weights in {name}")
        self._loaded = True
        return result

    @classmethod
    def from_files(cls, args, dtype):
        model_path = Path(args.model_path)
        variant, hashes = verify_checkpoint(args)
        tokenizer = get_tokenizer(args.tokenizer_path)
        if model_path.suffix == ".safetensors":
            weights = load_file(str(model_path), device="cpu")
        elif model_path.suffix in {".pt", ".bin", ".pth"}:
            weights = torch.load(model_path, map_location="cpu", weights_only=True)
            weights = weights.get("model_state_dict", weights)
        else:
            raise ValueError("Use a .safetensors or weights-only PyTorch checkpoint.")
        with no_init_weights():
            model = cls(args)
        model.load_state_dict(weights, strict=True)
        del weights
        model.to(device=args.device, dtype=dtype).eval()
        model.variant = variant
        model.file_hashes = hashes
        model._tokenizer = tokenizer
        return model

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = get_tokenizer(self.args.tokenizer_path)
        return self._tokenizer

    def _encode(self, ids, mask, position_ids=None):
        if not self._loaded or self.training:
            raise RuntimeError("Load all weights and call eval() before scoring.")
        if ids.ndim != 2 or ids.shape[1] < 4:
            raise ValueError("Expected a right-padded batch of molecule prompts.")
        real = ids.ne(128256)
        if mask is not None and not torch.equal(real, mask):
            raise ValueError("Mask does not match the padded input.")
        last = real.long().sum(1) - 1
        rows = torch.arange(len(ids), device=ids.device)
        expected = torch.arange(ids.shape[1], device=ids.device)[None, :] <= last[:, None]
        if (not torch.equal(real, expected) or not torch.all(ids[rows, last] == 128259)
                or not torch.all((ids == 128259).sum(1) == 1)
                or not torch.all((ids == 128258).sum(1) == 1)):
            raise ValueError("The only valid readout is the terminal </mol> before padding.")
        # Right padding is strictly to the right of every readout. SDPA supplies
        # the causal mask internally, as in the archived SFM decoder.
        states = self.model(input_ids=ids, attention_mask=None, position_ids=position_ids,
                            use_cache=False, return_dict=True).last_hidden_state
        return states, rows, last

    def forward(self, input_ids, llm_mask=None, position_ids=None, **kwargs):
        hidden, _, _ = self._encode(input_ids, llm_mask, position_ids)
        return self.lm_head(hidden), self.num_head(hidden)

    def score_logits(self, input_ids, llm_mask, idx_list=None, position_ids=None):
        hidden, row, end = self._encode(input_ids, llm_mask, position_ids)
        if idx_list is not None and not torch.equal(idx_list, input_ids == 128259):
            raise ValueError("Numeric marker must address </mol> exactly once.")
        # Avoid materializing the vocabulary projection and the MLP at every token.
        logits = self.num_head(hidden[row, end]).squeeze(-1).float()
        if logits.shape != (len(input_ids),) or not torch.isfinite(logits).all():
            raise RuntimeError("Scorer returned invalid logits.")
        return logits

    @torch.inference_mode()
    def get_score_result(self, input_ids, llm_mask, idx_list=None, position_ids=None, **kwargs):
        return self.score_logits(input_ids, llm_mask, idx_list, position_ids).sigmoid()

    @torch.inference_mode()
    def predict_batch(self, batch, device):
        return self.get_score_result(batch["input_ids"].to(device), batch["attention_mask"].to(device),
                                     batch["num_idxs"].to(device))

    @torch.inference_mode()
    def score_dataset(self, ds, workers=0):
        device = next(self.parameters()).device
        dl = loader(ds, self.args.batch_size, workers, pin_memory=device.type == "cuda")
        result = torch.full((len(ds.df),), float("nan"), dtype=torch.float32)
        seen = torch.zeros(len(result), dtype=torch.bool)
        for batch in dl:
            indices = batch["row_indices"]
            if (len(indices.unique()) != len(indices) or (indices < 0).any()
                    or (indices >= len(result)).any() or seen[indices].any()):
                raise RuntimeError("Duplicate or invalid row indices.")
            values = [batch[k].to(device, non_blocking=True)
                      for k in ("input_ids", "attention_mask", "num_idxs")]
            logits = self.score_logits(*values).cpu()
            if logits.shape != indices.shape or not torch.isfinite(logits).all():
                raise RuntimeError("Missing or non-finite scores.")
            result[indices] = logits
            seen[indices] = True
        if set(torch.where(~seen)[0].tolist()) != set(ds.errors):
            raise RuntimeError("Score coverage does not match the input.")
        return result

    def score_frame(self, frame, smiles_column="smiles", workers=0):
        ds = ScorerDataset(None, None, min(self.args.max_len, self.config.max_position_embeddings),
                           tokenizer=self.tokenizer, frame=frame, smiles_column=smiles_column)
        return self.score_dataset(ds, workers)

    def score_samples(self, descriptions, smiles):
        if len(descriptions) != len(smiles):
            raise ValueError("Different numbers of descriptions and SMILES.")
        if not len(descriptions):
            return []
        df = pd.DataFrame({"description": list(descriptions), "smiles": list(smiles)})
        return self.score_frame(df).sigmoid().tolist()


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model_path", required=True, type=Path, help="File model.safetensors")
    p.add_argument("--dict_path", type=Path)
    p.add_argument("--tokenizer_path", type=Path)
    p.add_argument("--data_path", type=Path, required=True)
    p.add_argument("--output_path", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--precision", choices=["bf16", "fp32"], default=None)
    p.add_argument("--batch_size", type=int, default=50)
    p.add_argument("--max_len", type=int, default=8192)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--save_input_columns", action="store_true")
    p.add_argument("--smiles_column", choices=["smiles", "smiles_augment"], default="smiles")
    p.add_argument("--variant", choices=["auto", "released", "historical", "custom"], default="auto")
    p.add_argument("--expected_sha256", help="Trusted digest, required for an unrecognized checkpoint.")
    p.add_argument("--on_invalid", choices=["error", "keep"], default="error",
                   help="Keep invalid input rows with blank scores and reasons, or fail immediately.")
    p.add_argument("--include_logits", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    args.dict_path = args.dict_path or args.model_path.parent
    args.tokenizer_path = args.tokenizer_path or args.dict_path
    if args.precision is None:
        args.precision = "bf16" if args.device.startswith("cuda") else "fp32"
    if args.precision == "bf16" and (not args.device.startswith("cuda") or not torch.cuda.is_bf16_supported()):
        p.error("BF16 requires a compatible GPU. Choose --precision fp32 for a CPU check.")
    if args.output_path.suffix.lower() not in (".csv", ".tsv"):
        p.error("Output must be CSV or TSV.")
    if args.output_path.resolve() == args.data_path.resolve():
        p.error("Input and output must be distinct files.")
    if args.batch_size <= 0 or args.num_workers < 0 or not 6 <= args.max_len <= 8192:
        p.error("Invalid batch_size, num_workers or max_len (6 to 8192).")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA is unavailable.")
    return args


def main():
    args = options()
    output = args.output_path
    audit = output.with_suffix(output.suffix + ".run.json")
    if output.is_dir() or audit.is_dir():
        raise IsADirectoryError("Output and metadata paths must be files.")
    if not args.overwrite and (output.exists() or audit.exists()):
        raise FileExistsError(f"Choose a new destination or pass --overwrite: {output}")
    input_hash = sha256(args.data_path)
    data = read_table(args.data_path)
    if args.on_invalid == "keep" and {"score_status", "score_error"}.intersection(data):
        raise ValueError("Input contains reserved diagnostic columns.")
    if "score" in data and "input_score" in data:
        raise ValueError("Choose unique names for historical score columns.")
    if "score_logit" in data:
        raise ValueError("Input already has score_logit.")
    torch.backends.cuda.matmul.allow_tf32 = False
    dataset = ScorerDataset(args.data_path, args.tokenizer_path, args.max_len, frame=data,
                            smiles_column=args.smiles_column, on_invalid=args.on_invalid)
    model = GEMGenScorer.from_files(args, {"bf16": torch.bfloat16, "fp32": torch.float32}[args.precision])
    if max(len(ids) for _, ids in dataset.records) > model.config.max_position_embeddings:
        raise ValueError("A sequence exceeds the model context.")
    logits = model.score_dataset(dataset, args.num_workers)
    if sha256(args.data_path) != input_hash:
        raise RuntimeError("Input changed during scoring.")
    result = data.rename(columns={"score": "input_score"})
    if not args.save_input_columns:
        result = result.drop(columns=["description", "smiles", "smiles_augment"], errors="ignore")
    if args.include_logits:
        result["score_logit"] = logits.tolist()
    result["score"] = logits.sigmoid().tolist()
    if args.on_invalid == "keep":
        result["score_status"] = ["invalid" if i in dataset.errors else "ok" for i in range(len(data))]
        result["score_error"] = [dataset.errors.get(i, "") for i in range(len(data))]
    info = dict(rows=len(data), scored=len(dataset), invalid=len(dataset.errors), readout="mol_end", answer_tokens_in_input=False,
                variant=model.variant, file_hashes=model.file_hashes, on_invalid=args.on_invalid,
                batch_size=args.batch_size, precision=args.precision, max_len=args.max_len,
                torch=torch.__version__, transformers=transformers.__version__,
                device=str(args.device), smiles_column=args.smiles_column,
                model_sha256=model.file_hashes[args.model_path.name], input_sha256=input_hash,
                implementation_sha256={p:sha256(Path(__file__).with_name(p)) for p in
                                       ("dataset.py", "nlm_tokenizer.py", "science_tokens.py", "scorer.py", "checkpoint.py")})
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        table = Path(tmp) / "scores"
        summary = Path(tmp) / "summary"
        result.to_csv(table, sep="\t" if output.suffix.lower()==".tsv" else ",", index=False)
        info["output_sha256"] = sha256(table)
        summary.write_text(json.dumps(info, indent=2) + "\n")
        table.replace(output)
        summary.replace(audit)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
