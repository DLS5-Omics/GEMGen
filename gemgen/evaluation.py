"""Evaluate unique valid molecules, preserving valid zero GT similarities."""
import argparse
import json
import logging
import math
from multiprocessing import Pool, cpu_count

import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import QED, Descriptors, rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer

if __package__:
    from .utils import atomic_write, ensure_distinct_output
else:
    from utils import atomic_write, ensure_distinct_output

logger = logging.getLogger(__name__)


def read_json_results(json_path):
    with open(json_path, encoding="utf-8") as source:
        data = json.load(source)
    if not isinstance(data, list) or not data:
        raise ValueError("Expected a non-empty JSON array of [prompt, candidates] pairs.")
    for i, row in enumerate(data, 1):
        if (not isinstance(row, list) or len(row) != 2
                or not isinstance(row[0], str) or not row[0].strip()
                or not isinstance(row[1], list)
                or not all(isinstance(s, str) for s in row[1])):
            raise ValueError(f"Malformed generator record {i}.")
    return data


def parse_smiles(smiles):
    if not isinstance(smiles, str) or not smiles.strip() or smiles.startswith("Error"):
        return None
    params = Chem.SmilesParserParams()
    params.parseName = False
    mol = Chem.MolFromSmiles(smiles.strip(), params)
    return mol if mol is not None and mol.GetNumAtoms() else None


def is_valid_smiles(smiles):
    return parse_smiles(smiles) is not None


def deduplicate_smiles_for_prompt(prompt_smiles_list):
    seen = {}
    for smiles in prompt_smiles_list:
        mol = parse_smiles(smiles)
        if mol is not None:
            seen[Chem.MolToSmiles(mol, canonical=True)] = None
    return list(seen)


def process_generator_results(json_path, output_csv=None):
    """Return the filtered table. The CLI writes it after all requested checks."""
    seen = set()
    rows = []
    for i, (prompt, candidates) in enumerate(read_json_results(json_path), 1):
        unique = deduplicate_smiles_for_prompt(candidates)
        if not unique:
            logger.warning("Record %d has no valid candidates", i)
        for smiles in unique:
            key = (prompt, smiles)
            if key not in seen:
                rows.append(key)
                seen.add(key)
    if not rows:
        raise ValueError("No valid candidates in any record.")
    return pd.DataFrame(rows, columns=["description", "smiles"])


def compute_properties(smiles):
    mol = parse_smiles(smiles)
    if mol is None:
        raise ValueError(f"Cannot calculate properties for {smiles!r}.")
    ro5 = int(Descriptors.MolWt(mol) <= 500 and Descriptors.MolLogP(mol) <= 5
              and Descriptors.NumHDonors(mol) <= 5 and Descriptors.NumHAcceptors(mol) <= 10)
    qed, sas = QED.qed(mol), sascorer.calculateScore(mol)
    if not math.isfinite(qed) or not math.isfinite(sas):
        raise ValueError(f"Non-finite molecular property for {smiles!r}.")
    return smiles, qed, sas, ro5


def add_property_columns(df, n_jobs=None):
    if n_jobs is not None and n_jobs < 1:
        raise ValueError("n_jobs must be positive.")
    unique = df["smiles"].unique().tolist()
    workers = min(n_jobs or min(cpu_count(), 8), len(unique))
    if workers <= 1:
        results = list(map(compute_properties, unique))
    else:
        with Pool(processes=workers) as pool:
            results = pool.map(compute_properties, unique)
    for j, name in enumerate(("QED", "SAS", "Ro5"), 1):
        df[name] = df["smiles"].map({r[0]: r[j] for r in results})
    return df


def smiles_to_fp(smiles, radius=2, nBits=2048):
    mol = parse_smiles(smiles)
    if mol is None:
        return None
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nBits)
    return generator.GetFingerprint(mol)


def tanimoto_similarity(fp1, fp2):
    if fp1 is None or fp2 is None:
        return None
    return DataStructs.TanimotoSimilarity(fp1, fp2)


def calculate_max_similarity_for_molecule(gen_smiles, gt_smiles_list, gt_fp_dict):
    gen_fp = smiles_to_fp(gen_smiles)
    if gen_fp is None or not gt_smiles_list:
        return None, None
    best, match = None, None
    for smiles in gt_smiles_list:
        similarity = tanimoto_similarity(gen_fp, gt_fp_dict.get(smiles))
        if similarity is not None and (best is None or similarity > best):
            best, match = similarity, smiles
    return best, match


def add_similarity_to_ground_truth(df, gt_csv_path, n_jobs=None):
    gt = pd.read_csv(gt_csv_path, dtype=str, keep_default_na=False, on_bad_lines="error")
    if not {"description", "smiles"} <= set(gt.columns):
        raise ValueError("Ground truth requires description and smiles columns.")
    targets, fingerprints = {}, {}
    for row in gt.itertuples(index=False):
        desc = row.description.strip()
        if not desc:
            raise ValueError("Ground truth contains a blank description.")
        for name in row.smiles.split(";"):
            name = name.strip()
            if not name:
                continue
            if name not in fingerprints:
                fingerprints[name] = smiles_to_fp(name)
                if fingerprints[name] is None:
                    logger.warning("Ignoring invalid reference SMILES %r", name)
            targets.setdefault(desc, {})[name] = None
    results = [calculate_max_similarity_for_molecule(
        row.smiles, targets.get(row.description.strip(), {}), fingerprints
    ) for row in df.itertuples(index=False)]
    df["max_similarity_to_gt"] = [r[0] for r in results]
    df["most_similar_gt_smiles"] = [r[1] for r in results]
    missing = int(df["max_similarity_to_gt"].isna().sum())
    if missing:
        logger.warning("%d rows lack a valid comparison. Leaving similarity blank.", missing)
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_json", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--evaluate_properties", action="store_true")
    parser.add_argument("--evaluate_hit", action="store_true")
    parser.add_argument("--gt_csv", help="Reference CSV with description and smiles columns.")
    parser.add_argument("--n_jobs", type=int, default=None)
    args = parser.parse_args()
    if args.evaluate_hit and not args.gt_csv:
        parser.error("--evaluate_hit requires --gt_csv")
    if args.n_jobs is not None and args.n_jobs < 1:
        parser.error("--n_jobs must be positive")
    ensure_distinct_output(args.output_csv, args.input_json, args.gt_csv)
    df = process_generator_results(args.input_json)
    if args.evaluate_properties:
        df = add_property_columns(df, args.n_jobs)
    if args.evaluate_hit:
        df = add_similarity_to_ground_truth(df, args.gt_csv)
    atomic_write(args.output_csv, lambda p: df.to_csv(p, index=False))
    print(f"Saved {len(df)} rows for {df.description.nunique()} prompts to {args.output_csv}")


if __name__ == "__main__":
    main()
