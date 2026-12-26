
# Inverse Design of Chemical Perturbations for Desired Cellular State Transitions with GEMGen

**GEMGen** (Gene Expression-guided Molecular Generator) is a large language model-based framework for the **inverse design of chemical perturbations** conditioned on desired cellular state transitions.

Whereas conventional perturbation-response modeling asks *what cellular state will result from a given perturbation*, GEMGen addresses the **inverse design problem of perturbation biology**: given transcriptomic profiles representing the initial and target cellular states, it directly generates chemical perturbations (small molecules) predicted to induce the corresponding transition — without restricting the search to predefined compound libraries.

Cellular state transitions are represented as text-based, rank-ordered differential-gene instructions (`<cell type>`, up `<gene list>`, down `<gene list>`), which condition autoregressive molecular generation. The framework consists of the following core components:

- **Generator**: an instruction-tuned LLM that generates molecular candidates (SMILES) autoregressively, conditioned on the desired transcriptomic state transition.
- **Filter**: filters generated molecules for syntactic validity and drug-like properties (e.g., QED, Lipinski's Rule of Five, synthetic accessibility), producing a table of valid, distinct structures and optional descriptors.
- **Scorer**: a compound-response matching model that ranks candidate molecules for a target signature. A score is not a calibrated probability of experimental activity.

The framework is designed for flexible inference and can be easily adapted to different biological contexts and datasets — including chemical perturbation signatures, genetic perturbation (e.g., CRISPRi) signatures, and disease-associated state transitions.

![GEMGen Figure](GEMGen_Figure1.png)
## Preprint
The preprint of our paper is now publicly available on **bioRxiv**.
Read it here: [https://www.biorxiv.org/content/10.64898/2026.01.03.697483v2.full.pdf](https://www.biorxiv.org/content/10.64898/2026.01.03.697483v2.full.pdf)

## Setup

The reference inference environment uses Linux, Python 3.10, an NVIDIA A100 with 80 GB of memory, PyTorch 2.5.1 and CUDA 12.4. Use a separate environment for these pinned dependencies. Generation needs CUDA. Evaluation and the regression tests can run on the CPU.

```bash
git clone https://github.com/DLS5-Omics/GEMGen.git
cd GEMGen
conda create -n gemgen python=3.10 -y
conda activate gemgen
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

Use existing local checkpoints or obtain the published files from [Zenodo](https://zenodo.org/records/18739231). No demo downloads weights. Keep each model with its own config and tokenizer files. The default paths are `models/generator/checkpoint1/` and `models/scorer/`. Override these using `GENERATOR_DIR` and `SCORER_DIR`. Each directory should contain `model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, and `special_tokens_map.json`. Keep any supplied generation configuration and provenance manifest alongside them.

## End-to-end example

From the repository root, run the following command with a fresh output directory.

```bash
SAMPLE_COUNT=10 SEED=0 RESULT_DIR=results/example bash demo/run_pipeline.sh
```

The pipeline feeds the generator output into evaluation and scores the exact rows that pass evaluation. It runs one stage per process and stops on the first error. The final check compares row order, scores and file hashes. [Pipeline_demo.ipynb](Pipeline_demo.ipynb) shows the same stages individually.

| File in the run directory | Expected content |
|---|---|
| `generated.json` | One `[prompt, candidates]` pair per input line. The two example prompts produce 20 total draws with the settings above. |
| `evaluated.csv` | Valid canonical SMILES, deduplicated within each prompt, plus QED, SAS and Ro5. |
| `scores.csv` | Same rows, same order, one finite `score` in [0, 1] per row. |
| `scores.csv.run.json` | Input, output and model checksums, checkpoint identity, readout, row counts, software versions and precision. |

For the A100 smoke test, we used `SAMPLE_COUNT=13 SAMPLE_BATCH_SIZE=10 BATCH_SIZE=8 SEED=20261226` with the two supplied prompts, generator checkpoint 1 and the original scorer. That run produced 26 draws and 26 scored rows. This also exercises the final sampling batch of three.

The number of valid unique outputs depends on sampling. The seed is fixed at engine initialization. Repeated requests use a continuing random stream. GPU, driver, runtime and batching changes can affect outputs. Keep the entire run directory and record the Git revision and environment when sharing results. The pipeline refuses to reuse an existing run directory.

### Supply another expression signature

Put one instruction on each nonblank line of a UTF-8 text file. Use a template from [data/templates.txt](data/templates.txt). Substitute a cell type and two comma-separated lists of genes, ordered by the magnitude of upregulation and downregulation respectively. See [data/generator_prompts.txt](data/generator_prompts.txt) for complete examples.

```bash
PROMPTS=my_prompts.txt RESULT_DIR=results/custom bash demo/run_pipeline.sh
```

To use the stages independently, run `bash demo/run_generator.sh` and `bash demo/run_evaluation.sh`, then run the following command. Without `SCORER_INPUT`, the standalone scorer uses the separate 100-row fixture in `data/scorer_test_demo.tsv`.

```bash
SCORER_INPUT=results/test_evaluation_output.csv SCORER_OUTPUT=results/ranked_input.csv bash demo/run_scorer.sh
```

### Evaluate against references

Set `GT_CSV` for the pipeline or evaluation script. Use the same description text and untagged SMILES. Multiple references for a description can occupy separate rows or a semicolon-separated field. The evaluator uses Morgan radius 2, 2,048 bits without chirality. A true zero retains its matching reference. A missing or entirely invalid reference set leaves both fields blank. The evaluator reports similarities directly. When reproducing a strict recovery threshold, compare with `> 0.6` and define the denominator before analysis.

This small mechanical check uses synthetic inputs and needs no weights.

```bash
python -m gemgen.evaluation --input_json demo/evaluation_fixture.json --output_csv results/check.csv --evaluate_hit --gt_csv demo/references_fixture.csv
diff -u demo/evaluation_expected.csv results/check.csv
```

Expected output includes one 0.0, one 1.0 and one missing comparison. Failed molecule decoding and invalid SMILES are filtered during evaluation. An empty candidate table fails the run.

## Scorer behavior and checkpoint changes

The scoring input contains the target description and the supplied molecular string. The model reads the final hidden state at the closing `</mol>` token before an answer would be predicted. It applies the checkpoint's two-layer MLP and a sigmoid. The two masked trailing slots preserve the historical input layout. Label or prior score columns do not participate in tokenization.

**Compatibility change.** Earlier standalone code appended a fixed `Yes` and read its hidden state. Scores can change even when the weights are unchanged. The original release contains a trained classification head. The historical reconstruction stores the fixed initial head used to reproduce a previous evaluation. These are distinct artifacts. The CLI identifies the file by digest and records the variant. The reconstruction is not bundled here. For a versioned comparison use one of the following commands with the appropriate files.

```bash
SCORER_DIR=models/scorer SCORER_VARIANT=released SCORER_OUTPUT=results/released.tsv bash demo/run_scorer.sh
SCORER_DIR=models/scorer_historical SCORER_VARIANT=historical SCORER_OUTPUT=results/historical.tsv bash demo/run_scorer.sh
```

The historical export also requires its matching `provenance.json`. When comparing against stored scores, preserve the input SMILES representation, precision and batch size. Revalidate any selection threshold after changing the head or readout. The script preserves row order and does not sort by score.

For a new compatible export, keep the previous directory intact. Place the new files in their own folder, select `--variant custom` and pass `--expected_sha256` from a trusted export record. The model must use the same GEMGen tokenizer, the closing molecule readout, and a complete compatible Llama backbone and classification head. Include updated provenance when available. Do not copy an old manifest onto changed weights. Prefer safetensors.

```bash
python -m gemgen.scorer --model_path models/scorer_v2/model.safetensors --variant custom \
  --expected_sha256 "$SCORER_SHA256" --data_path data/scorer_test_demo.tsv \
  --output_path results/v2.tsv --save_input_columns
```

The scorer accepts CSV and TSV. Use `--smiles_column smiles_augment` to select an augmented string explicitly. Invalid input or an overlength sequence stops the run with a one-based record number. Use `--on_invalid keep` to retain individual invalid rows with a blank score, `score_status` and `score_error`. Malformed tables, all-invalid inputs, missing weights, incompatible tensors, checksum failures and non-finite model outputs always fail. Use a fresh output name or explicitly request `--overwrite`.

### Validate a local scorer export

The optional integration test checks actual weights on three input rows, including a repeated sample. It checks that altering label and score columns has no effect. It defaults to CPU FP32 and can take several minutes.

```bash
GEMGEN_TEST_SCORER=models/scorer python -m unittest discover -s tests -v
```

To reproduce the fixed evaluation path use a CSV with the original `description` and `smiles_augment` columns and stable row identifiers. Do not use target labels as input text.

```bash
python -m gemgen.scorer --model_path models/scorer_historical/model.safetensors \
  --variant historical --smiles_column smiles_augment --include_logits \
  --batch_size 50 --precision bf16 --device cuda \
  --data_path pairs.csv --output_path results/replay.csv
```

## Scope

This repository provides inference, example data and regression tests. Full training, data preprocessing and main-figure generation workflows are outside this inference package.

## License

See [LICENSE](LICENSE).
