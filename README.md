# Hallucination Judge Benchmark

Evaluate how well six model judges detect five types of hallucination in candidate responses. The repository includes the evaluation code, category-specific prompts, and eight binary dataset views. The full benchmark evaluates 9,852 rows per judge across 48 dataset–judge runs.

## Quick start

Use Python 3.12. Start by previewing the evaluation plan from the repository root.

```sh
python scripts/run_all.py
```

The preview runs offline and checks sample IDs and label counts before printing the commands. To run a judge, first install the dependencies.

```sh
python -m pip install -r requirements.txt
```

Set the credentials for your selected judges as environment variables or put one `KEY=value` assignment per line in a local `secrets.env` file at the repository root. The file is ignored by Git. These values are also used by the retry script.

| `--model` value | Judge | Decision key | Required environment variables |
| --- | --- | --- | --- |
| `CLEF` | Cloudflare CLEF | `clef` | `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_AUTH_TOKEN` |
| `D1` | Liquid `d1:free` | `d1` | `LIQUID_API_KEY` |
| `JEV` | TypeSafe `jev-latest` | `jev` | `TYPESAFE_API_KEY` |
| `OPENAI_DECISIONS` | OpenAI Decisions `gpt-6-luna` | `openai-decisions` | `OPENAI_API_KEY` |
| `PPLX` | OpenRouter `perplexity/pplx-decider-v1.1-27b` | `pplx` | `OPENROUTER_API_KEY` |
| `SOL` | OpenAI `gpt-6-sol` | `sol` | `OPENAI_API_KEY` |

The first command runs one dataset with JEV. The second evaluates the full benchmark and skips existing result files.

```sh
python scripts/run_all.py --execute --view FF_FAVABench --model JEV
python scripts/run_all.py --execute --skip-existing
```

Repeat `--view` or `--model` to select several values. The runner uses seed `2026` and evaluates every row in each selected view. `--skip-existing` skips any combination whose result JSONL already exists. If an interruption leaves a partially written JSONL, move it aside before rerunning that combination. Hosted model versions and service behavior can change between runs.

For a small test, the individual JEV runner can evaluate ten rows and save the result outside `results/full/`.

```sh
python run_jev.py benchmark --file data/02_factual_fabrication/FAVABench/binary_inclusive.jsonl --category factual_fabrication --limit 10 --seed 2026 --output results/smoke/FF_FAVABench/JEV.jsonl
```

## Evaluation data

Each JSONL row contains a candidate response and a binary gold label. `H` (`label=1`) means the target hallucination is present. `N` (`label=0`) means the response meets that view’s negative-label criteria. The benchmark sends the response and any available instruction, context, or reference to the judge. The gold labels and source annotations are reserved for evaluation.

| `--view` value | Target category | Dataset file | Rows | H | N |
| --- | --- | --- | ---: | ---: | ---: |
| `FC_FAVABench` | Factual contradiction | [binary_inclusive.jsonl](data/01_factual_contradiction/FAVABench/binary_inclusive.jsonl) | 377 | 224 | 153 |
| `FC_HADTest` | Factual contradiction | [binary_pure.jsonl](data/01_factual_contradiction/HADTest/binary_pure.jsonl) | 1,244 | 120 | 1,124 |
| `FF_FAVABench` | Factual fabrication | [binary_inclusive.jsonl](data/02_factual_fabrication/FAVABench/binary_inclusive.jsonl) | 351 | 198 | 153 |
| `FF_HADTest` | Factual fabrication | [binary_pure.jsonl](data/02_factual_fabrication/HADTest/binary_pure.jsonl) | 1,265 | 141 | 1,124 |
| `CI_RAGTruth` | Context inconsistency | [binary.jsonl](data/03_context_inconsistency/RAGTruth/binary.jsonl) | 2,675 | 943 | 1,732 |
| `LI_ContraDoc` | Logical inconsistency | [binary.jsonl](data/04_logical_inconsistency/ContraDoc/binary.jsonl) | 891 | 449 | 442 |
| `LI_ROSCOE` | Logical inconsistency | [binary.jsonl](data/04_logical_inconsistency/ROSCOE/binary.jsonl) | 755 | 89 | 666 |
| `II_IFRewardBench` | Instruction inconsistency | [binary_english.jsonl](data/05_instruction_inconsistency/IFRewardBench/binary_english.jsonl) | 2,294 | 1,600 | 694 |
| **Total** | | | **9,852** | **3,764** | **6,088** |

The two FAVABench views share 153 negatives. Each view excludes responses annotated only for the other factual error type. Responses annotated with both types count as positives in both views. The two HADTest views share 1,124 `None`-labeled negatives. The total counts rows across views, so shared examples contribute once per view. See [data/README.md](data/README.md) for label mappings and upstream sources.

## Results and retries

The batch runner writes `results/full/<view>/<model>.jsonl` and a companion `<model>.summary.json`. The JSONL includes each sample’s `id`, `gold_label`, and predictions under `decisions`. The summary reports accuracy, precision, recall, F1, confusion counts, and failed judgments. Metrics use rows with valid predictions.

To retry failed judgments in a complete result file, pass the **decision key** from the model table. For JEV, use `jev`.

```sh
python scripts/rerun_failed.py --result-file results/full/FF_FAVABench/JEV.jsonl --model jev
```

The script backs up the original result and its summary as `.bak` files before rewriting them.

### Export results with source data

The offline merge requires complete results and valid decisions for all 48 combinations. Run it before exporting CSV files.

```sh
python scripts/build_enriched.py
python scripts/jsonl_to_csv.py
```

The merge checks source counts, IDs, gold labels, and decisions. It writes 48 enriched JSONL files and a `manifest.json` under `results/enriched_with_source/`. RAGTruth exports use the original `prompt` and `source_info` field names. The CSV script writes 48 files to `results/enriched_with_source/csv/`. Generated files under `results/` are ignored by Git.

## Implementation

- [decision_models/](decision_models/) contains the shared CLI, provider backends, and [category prompts](decision_models/prompts/README.md).
- [scripts/config.py](scripts/config.py) defines the evaluation matrix and output paths shared by the batch runner and the merge script.
