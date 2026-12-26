"""Prepare right-padded scorer inputs and keep original positional indices."""
import csv
from pathlib import Path

import pandas as pd
import torch
from rdkit import Chem
from torch.utils.data import DataLoader, Dataset

if __package__:
    from .nlm_tokenizer import NatureLM1BTokenizer
else:
    from nlm_tokenizer import NatureLM1BTokenizer


class InvalidRecord(ValueError):
    """Data error that can be reported on one row in explicit keep mode."""


def read_table(path):
    path = Path(path)
    sep = {".csv": ",", ".tsv": "\t"}.get(path.suffix.lower())
    if sep is None:
        raise ValueError("Use a CSV or TSV input.")
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, delimiter=sep, strict=True)
        header = next(reader, [])
        if not header or len(set(header)) != len(header) or any(not h.strip() for h in header):
            raise ValueError("Expected a nonempty table with distinct column names.")
        rows = []
        for i, row in enumerate(reader, 1):
            if len(row) != len(header):
                raise ValueError(f"Record {i} has {len(row)} fields, expected {len(header)}.")
            rows.append(row)
    return pd.DataFrame(rows, columns=header)


def get_tokenizer(path):
    tok = NatureLM1BTokenizer.from_pretrained(
        str(path), local_files_only=True, fix_mistral_regex=False
    )
    if (tok.encode("<mol>CCO</mol>") != [128000, 128258, 128385, 128385, 128389, 128259]
            or tok.pad_token_id != 128256 or len(tok) != 130239):
        raise ValueError("Incompatible GEMGen tokenizer.")
    return tok


def encode_pair(tokenizer, description, smiles, max_len=8192):
    if not isinstance(description, str) or not description.strip():
        raise InvalidRecord("A non-empty description is required.")
    if not isinstance(smiles, str) or not smiles.strip():
        raise InvalidRecord("A non-empty molecular string is required.")
    smiles = smiles.strip()
    if ("<" in smiles or ">" in smiles or "<mol>" in description
            or "</mol>" in description or any(c.isspace() for c in smiles)):
        raise InvalidRecord("Expected a single untagged SMILES and a target description.")
    if "".join(tokenizer.smiles_re.findall(smiles)) != smiles:
        raise InvalidRecord("The tokenizer cannot represent all SMILES characters.")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise InvalidRecord("Invalid SMILES.")
    # Preserve the supplied molecular representation, including augmentation.
    ids = tokenizer.encode(f"{description.strip()} <mol>{smiles}</mol>", prepend_bos=True)
    if (ids[-1] != 128259 or ids.count(128259) != 1 or ids.count(128258) != 1
            or ids[-2] == 128258 or tokenizer.pad_token_id in ids
            or tokenizer.unk_token_id in ids or max(ids) >= 130239):
        raise InvalidRecord("Invalid molecule boundary, padding or unsupported token.")
    if len(ids) + 2 > max_len:
        raise InvalidRecord(f"Input needs {len(ids)+2} slots, limit is {max_len}. No truncation.")
    # The two historical answer slots are masked. Never append a label.
    return ids + [tokenizer.pad_token_id] * 2


class ScorerDataset(Dataset):
    def __init__(self, data_path, tokenizer_path, max_len=8192, padding_idx=None,
                 sep=None, *, smiles_column="smiles", frame=None, tokenizer=None,
                 on_invalid="error"):
        if on_invalid not in ("error", "keep") or max_len < 6:
            raise ValueError("Invalid record policy or max_len.")
        self.tokenizer = get_tokenizer(tokenizer_path) if tokenizer is None else tokenizer
        self.padding_idx = self.tokenizer.pad_token_id
        self.max_len = max_len
        self.df = read_table(data_path) if frame is None else frame
        if not self.df.columns.is_unique or not {"description", smiles_column} <= set(self.df):
            raise ValueError(f"Expected distinct columns including description and {smiles_column}.")
        if self.df.empty:
            raise ValueError("No input records.")
        self.records = []
        self.errors = {}
        for i, (description, smiles) in enumerate(zip(self.df.description, self.df[smiles_column])):
            try:
                ids = encode_pair(self.tokenizer, description, smiles, max_len)
            except InvalidRecord as exc:
                if on_invalid == "error":
                    raise InvalidRecord(f"Record {i+1}: {exc}") from exc
                self.errors[i] = str(exc)
                continue
            self.records.append((i, ids))
        if not self.records:
            raise ValueError("No valid inputs to score.")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        index, ids = self.records[i]
        return index, torch.tensor(ids, dtype=torch.long)

    def collate_fn(self, batch):
        indices, ids = zip(*batch)
        x = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=self.padding_idx)
        return {"input_ids": x, "attention_mask": x.ne(self.padding_idx),
                "num_idxs": x.eq(128259).long(), "row_indices": torch.tensor(indices)}


def loader(dataset, batch_size, num_workers=0, pin_memory=False, persistent_workers=False):
    if batch_size <= 0 or num_workers < 0:
        raise ValueError("Invalid batch size or worker count.")
    return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers,
                      shuffle=False, collate_fn=dataset.collate_fn, pin_memory=pin_memory,
                      persistent_workers=bool(num_workers and persistent_workers))


def get_dataloader(data_path, tokenizer_path, batch_size=8, shuffle=False, max_len=8192,
                   padding_idx=None, sep=None, num_workers=0, pin_memory=False,
                   persistent_workers=False):
    if shuffle:
        raise ValueError("Scoring requires the original input order.")
    return loader(ScorerDataset(data_path, tokenizer_path, max_len), batch_size,
                  num_workers, pin_memory, persistent_workers)
