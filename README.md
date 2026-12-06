# Pruning, quantizing and repairing small language models with input activations

Code for a reimplementation of Wanda pruning (Sun et al., ICLR 2024) on
Qwen2.5-0.5B and Qwen2.5-1.5B, compared with row-wise magnitude pruning and
4-bit GPTQ under one evaluation protocol. An extension restores 1% of the GPTQ
bytes as FP16 rows, chosen by activation-weighted output error, by weight error
or at random.

**Paper:** [Pruning, Quantizing, and Repairing Small Language Models with Input
Activations: A Wanda Reimplementation on Qwen2.5](paper/Omar_Itani_COE549_Final_Paper.pdf)
(Omar Itani, COE 549 Advanced Large Language Models, Lebanese American University).
All result tables in this repository are reported in the paper.

No compression library is used: Wanda, magnitude pruning, GPTQ and the repair
patches are implemented directly in PyTorch.

## Contents

| Path | What it holds |
| --- | --- |
| `notebooks/qwen05b_pipeline.py` | Qwen2.5-0.5B: environment record, evaluation data, C4 calibration sets, scorers, dense baselines, Wanda (20/30/50%, seeds 42-44), magnitude pruning, 4-bit GPTQ (seeds 42-44). 64 evaluations. |
| `notebooks/qwen15b_pipeline_and_repair.py` | Qwen2.5-1.5B: the same 64 evaluations, then the FP16 row-repair study on GPTQ seeds 42 and 43 (10 WikiText-2 evaluations). |
| `results/` | Summary tables used in the paper (see below). |
| `paper/` | The final paper (PDF). |
| `requirements.txt` | Python packages imported by the notebooks. |

Each notebook file is Kaggle notebook code in the order it was run. Every
`# %%` line starts one cell, and the comment block at the top of each file maps
the cells to the stages of the experiment. Kaggle sessions are time-limited, so
some cells only back up the project folder or restore it in a new session; they
run no experiments.

## Environment

- Kaggle notebook, one NVIDIA Tesla T4 GPU, internet enabled
- Python 3.13.16, PyTorch 2.11.0 (CUDA 13.0 build), Transformers 5.20.2
- Logged GPU time for all runs: about 11.5 hours

Outside Kaggle, install the packages with:

```bash
pip install -r requirements.txt
```

## Models and data

| Item | Source | Revision |
| --- | --- | --- |
| Qwen2.5-0.5B (base, FP16) | `Qwen/Qwen2.5-0.5B` | `060db649` |
| Qwen2.5-1.5B (base, FP16) | `Qwen/Qwen2.5-1.5B` | `8faed761` |
| C4 English, calibration | `allenai/c4`, shard `en/c4-train.00000-of-01024` | `1588ec45` |
| WikiText-2 test | `Salesforce/wikitext` | `b08601e0` |
| ARC-Easy, ARC-Challenge test | `allenai/ai2_arc` | `210d026f` |
| HellaSwag validation (2,000 sampled with seed 42) | `allenai/hellaswag` | `55aa5662` |

Every downloaded file is hashed with SHA-256, and the notebooks stop if a saved
file changes.

## How to run

1. Convert a notebook file to `.ipynb` (or paste its cells into a new Kaggle
   notebook one `# %%` block at a time):

   ```bash
   pip install jupytext
   jupytext --to notebook notebooks/qwen05b_pipeline.py
   ```

2. Upload `qwen05b_pipeline.ipynb` to Kaggle, select a T4 GPU, turn on
   internet access and run the cells from top to bottom. Results are written
   to `/kaggle/working/wanda_qwen_final/`.
3. Save the finished project folder as a Kaggle dataset named
   `qwen05b-quality-complete-64evals` and attach it to a second notebook made
   from `notebooks/qwen15b_pipeline_and_repair.py`. Run that notebook the same
   way.

Paths under `/kaggle/input/datasets/omaritani10/` point to the backup datasets
used in the original runs. Replace them with your own dataset paths. Backup and
resume cells are only needed when a session restarts.

## Settings

| Setting | Value |
| --- | --- |
| Compressed layers | q, k, v, o, gate, up and down projections of every block |
| Calibration | C4, 128 sequences x 2,048 tokens, seeds 42, 43, 44 |
| Sparsity | 20%, 30%, 50%, unstructured, same number pruned in every output row |
| Wanda score | \|W_ij\| x L2 norm of input feature j, sequential block replay |
| GPTQ | 4 bits, group 128, block 128, damping 0.01, no activation reordering |
| Repair budget | 1% of the packed GPTQ bytes; random controls use seeds 101, 102, 103 |
| Perplexity | WikiText-2, window 2,048, stride 1,024 |
| Multiple choice | zero-shot, raw and character-normalized log-likelihood |
| Statistics | paired percentile bootstrap, 10,000 resamples, seed 2026, unadjusted |

## Results files

| File | Contents |
| --- | --- |
| `qwen05b_wanda_three_seed_summary.csv` | Qwen2.5-0.5B Wanda per-seed scores, mean and SD per sparsity |
| `qwen05b_wanda_vs_magnitude_perplexity.csv` | Qwen2.5-0.5B perplexity, Wanda against magnitude pruning |
| `qwen05b_gptq_three_seed_summary.csv` | Qwen2.5-0.5B GPTQ per-seed scores, mean and SD |
| `qwen15b_36_evaluations_from_logs.csv` | Qwen2.5-1.5B Wanda 50%, magnitude and GPTQ scores as logged; a later rerun of all 36 evaluations matched these values exactly |
| `qwen15b_paired_intervals_from_rerun.csv` | Qwen2.5-1.5B paired bootstrap intervals computed from the rerun's per-question files |
| `qwen15b_seed42_repair_results.csv`, `qwen15b_seed43_repair_results.csv` | Repair patches: rows restored, patch bytes and hashes, perplexity and recovery |
