# Qwen2.5-1.5B: dense baselines, Wanda, magnitude pruning, 4-bit GPTQ and
# FP16 row repair of GPTQ.
#
# Second Kaggle notebook (one NVIDIA Tesla T4 GPU), in the order it was run.
# It reuses the evaluation data, calibration sets and scorers saved by the
# Qwen2.5-0.5B notebook, attached as the Kaggle dataset
# "qwen05b-quality-complete-64evals". Each "# %%" line starts one notebook
# cell. Backup and resume cells only save or restore the project folder
# between time-limited Kaggle sessions.
#
# Stages
#   Cell 1-3     Find the saved 0.5B project, load Qwen2.5-1.5B and verify
#                the benchmark inputs
#   Cell 4-6     Dense FP16 baselines on the four benchmarks
#   Cell 7-8     Record the pruning scope; check C4 inputs and block replay
#   Cell 9-16    Wanda 20% for seeds 42, 43, 44
#   Cell 17-22   Wanda 30% for seeds 42, 43, 44
#   Backup/Resume  Save at 92 of 128 evaluations and restore in a new session
#   Cell 24-30   Wanda 50% for seeds 42, 43, 44 and the final Wanda summary
#   Cell 31-36   Row-wise magnitude pruning at 20%, 30% and 50%
#   Cell 37-43   4-bit GPTQ (group size 128) for seeds 42, 43, 44
#   Cell 44      Verify all 128 evaluations and back up the project
#   Repair pilot (GPTQ seed 42) and Repair replication (GPTQ seed 43)
#                Rebuild the GPTQ model, select rows to restore to FP16
#                under a 1% byte budget (activation error, weight error or
#                random rows) and score each patch on WikiText-2

# %% Cell 1 — Identify the completed 0.5B checkpoint in the new notebook

from pathlib import Path
import json
import zipfile

inputs = Path("/kaggle/input")
dataset_name = "qwen05b-quality-complete-64evals"
mounts = [p for p in inputs.rglob(dataset_name) if p.is_dir()]
assert len(mounts) == 1, (
    f"Expected one attached dataset named {dataset_name}. Found: {mounts}"
)
mount = mounts[0]

# Kaggle may show the uploaded files directly or keep them inside a ZIP.
notes = list(mount.rglob("resume_checkpoint.json"))
if len(notes) == 1:
    checkpoint = json.loads(notes[0].read_text(encoding="utf-8"))
    print("Backup format: extracted files")
elif not notes:
    archives = list(mount.rglob("*.zip"))
    assert len(archives) == 1, f"Expected one backup ZIP. Found: {archives}"
    with zipfile.ZipFile(archives[0]) as archive:
        names = [
            n for n in archive.namelist()
            if n.endswith("configs/resume_checkpoint.json")
        ]
        assert len(names) == 1, "Could not identify the restart note in the ZIP."
        checkpoint = json.loads(archive.read(names[0]))
    print("Backup format: ZIP")
else:
    raise RuntimeError(f"Multiple restart notes found: {notes}")

assert checkpoint.get("completed_model") == "Qwen/Qwen2.5-0.5B", checkpoint
assert checkpoint.get("verified_completed_evaluations") == 64, checkpoint
assert checkpoint.get("next_model") == "Qwen/Qwen2.5-1.5B", checkpoint

print("Dataset:", mount)
print("Checkpoint confirmed: Qwen2.5-0.5B, 64 completed evaluations.")
print("Next model:", checkpoint["next_model"])


# %% Cell 2 — Load and verify the dense Qwen2.5-1.5B baseline

import json
import time
from pathlib import Path

import torch
import transformers
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
MODEL_ID = "Qwen/Qwen2.5-1.5B"
MODEL_KEY = "qwen2_5_1_5b"
DEVICE = torch.device("cuda:0")

config_dir = PROJECT_ROOT / "configs"
result_dir = PROJECT_ROOT / "results" / MODEL_KEY
config_dir.mkdir(parents=True, exist_ok=True)
result_dir.mkdir(parents=True, exist_ok=True)

revision_path = config_dir / f"{MODEL_KEY}_revision.json"
report_path = result_dir / "fp16_loading_test.json"

if not torch.cuda.is_available():
    raise RuntimeError("Enable the GPU accelerator in Kaggle, then rerun this cell.")

# Pin the model and tokenizer to the same checkpoint across all experiments.
if revision_path.exists():
    saved = json.loads(revision_path.read_text())
    assert saved["model_id"] == MODEL_ID, f"Unexpected model in {revision_path}"
    revision = saved["revision"]
else:
    revision = HfApi().model_info(MODEL_ID).sha
    assert revision, "Could not resolve the model revision."
    revision_path.write_text(
        json.dumps({"model_id": MODEL_ID, "revision": revision}, indent=2)
    )

print("GPU:", torch.cuda.get_device_name(DEVICE))
print("Model:", MODEL_ID)
print("Pinned revision:", revision)
print("Loading tokenizer and original dense FP16 weights...", flush=True)

torch.cuda.reset_peak_memory_stats(DEVICE)
start = time.perf_counter()

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    revision=revision,
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
).eval()

torch.cuda.synchronize(DEVICE)
load_seconds = time.perf_counter() - start

parameters = list(model.parameters())
assert all(p.device == DEVICE for p in parameters), "Some weights are off GPU 0."
assert all(p.dtype == torch.float16 for p in parameters), "Unexpected weight dtype."

prompt = "The purpose of a scientific experiment is to"
inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

with torch.inference_mode():
    logits = model(**inputs, use_cache=False).logits
    assert logits.shape[:2] == inputs["input_ids"].shape
    assert torch.isfinite(logits).all().item(), "Non-finite logits detected."
    next_token_id = logits[0, -1].argmax().item()

report = {
    "model_id": MODEL_ID,
    "revision": revision,
    "parameter_count": sum(p.numel() for p in parameters),
    "transformer_blocks": model.config.num_hidden_layers,
    "dtype": str(parameters[0].dtype),
    "device": str(DEVICE),
    "gpu": torch.cuda.get_device_name(DEVICE),
    "attention_implementation": "sdpa",
    "torch_version": str(torch.__version__),
    "transformers_version": transformers.__version__,
    "load_seconds_including_any_download": round(load_seconds, 2),
    "finite_logits": True,
    "prompt": prompt,
    "greedy_next_token": tokenizer.decode([next_token_id]),
    "load_and_smoke_test_peak_allocated_GiB": round(
        torch.cuda.max_memory_allocated(DEVICE) / 2**30, 3
    ),
}
del parameters, logits, inputs

report_path.write_text(json.dumps(report, indent=2))
print("\nQWEN2.5-1.5B DENSE LOADING TEST PASSED")
print(json.dumps(report, indent=2))
print("\nSaved:", report_path)


# %% Cell 3 — Verify benchmark inputs before evaluating Qwen2.5-1.5B

import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

BACKUP = Path("/kaggle/input/datasets/omaritani10/qwen05b-quality-complete-64evals")
PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
RESULT_DIR = PROJECT_ROOT / "results" / "qwen2_5_1_5b"
REPORT_PATH = RESULT_DIR / "evaluation_input_check.json"

assert "model" in globals() and "tokenizer" in globals(), "Run Cell 2 first."
assert next(model.parameters()).device == torch.device("cuda:0")
assert model.config.num_hidden_layers == 28
assert tokenizer.name_or_path == "Qwen/Qwen2.5-1.5B"

# Locate the restored data even if the ZIP had a top-level project folder.
matches = [
    p.parent for p in BACKUP.rglob("wikitext2_test.jsonl")
    if p.parent.name == "evaluation"
]
assert len(matches) == 1, f"Expected one evaluation data folder. Found: {matches}"
EVAL_DATA_DIR = matches[0]

expected = {
    "wikitext2_test.jsonl": (
        4358, "a26bd387e6f1d19e45ddbd7fe6fd5aef3f97f457863f0973e3327e68ac6daee8"
    ),
    "arc_easy_test.jsonl": (
        2376, "09ab01ecb7493f88ebe45f4183360b102937d3879f566216e62f4ddeececdf56"
    ),
    "arc_challenge_test.jsonl": (
        1172, "86ccaace4cd159b5c02b6b3339ebe8a7022a54f1b488e433c060b3bc38ac1f63"
    ),
    "hellaswag_validation_2000.jsonl": (
        2000, "eee7d51e57b5f86e413030ccb896b03836c71ace869e8bd712da86b83835be5e"
    ),
}

checked = {}
for filename, (expected_rows, expected_hash) in expected.items():
    path = EVAL_DATA_DIR / filename
    contents = path.read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    assert digest == expected_hash, f"{filename}: SHA256 mismatch; observed {digest}"
    rows = [json.loads(line) for line in contents.splitlines()]
    assert len(rows) == expected_rows, f"{filename}: found {len(rows)} rows"
    checked[filename] = {"rows": len(rows), "sha256": digest}
    if filename == "wikitext2_test.jsonl":
        # Preserve empty text entries and the separators used in the dense baseline.
        wiki_text = "\n\n".join(row["text"] for row in rows)
    print(f"Verified {filename} — {len(rows):,} rows")

reference_tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen2.5-0.5B",
    revision="060db6499f32faf8b98477b0a26969ef7d8b9987",
)
assert reference_tokenizer.get_vocab() == tokenizer.get_vocab(), "Vocabulary mismatch."

def encode_wikitext(tok):
    return tok(
        wiki_text,
        add_special_tokens=False,
        truncation=False,
        verbose=False,
    )["input_ids"]

reference_ids = encode_wikitext(reference_tokenizer)
current_ids = encode_wikitext(tokenizer)
assert len(reference_ids) == 299_078, (
    f"Reconstructed {len(reference_ids):,} tokens; the 0.5B run used 299,078."
)
assert current_ids == reference_ids, "WikiText-2 token IDs differ between tokenizers."

# Keep the verified input on CPU for the next cell's sliding-window evaluation.
wiki_input_ids = torch.tensor(current_ids, dtype=torch.long).unsqueeze(0)

report = {
    "model_id": "Qwen/Qwen2.5-1.5B",
    "model_revision": "8faed761d45a263340a0528343f099c05c9a4323",
    "evaluation_data_dir": str(EVAL_DATA_DIR),
    "benchmark_files": checked,
    "vocabularies_match": True,
    "wikitext2_token_ids_match": True,
    "wikitext2_input_tokens": wiki_input_ids.shape[1],
    "wikitext2_expected_scored_tokens": wiki_input_ids.shape[1] - 1,
}
REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("\nEVALUATION INPUT CHECK PASSED")
print(f"WikiText-2: {wiki_input_ids.shape[1]:,} identical input tokens")
print(f"Expected scored tokens: {wiki_input_ids.shape[1] - 1:,}")
print(f"Saved: {REPORT_PATH}")


# %% Cell 4 — Qwen2.5-1.5B dense FP16 baseline on WikiText-2

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

RESULT_DIR = Path("/kaggle/working/wanda_qwen_final/results/qwen2_5_1_5b")
OUTPUT = RESULT_DIR / "fp16_wikitext2_test.json"
WINDOW = 2048
STRIDE = 1024
DEVICE = torch.device("cuda:0")

assert "model" in globals(), "Run Cell 2 to load the original dense model."
assert "wiki_input_ids" in globals(), "Run Cell 3 to verify and prepare WikiText-2."
assert model.config._name_or_path == "Qwen/Qwen2.5-1.5B"
assert next(model.parameters()).device == DEVICE
assert next(model.parameters()).dtype == torch.float16
assert tuple(wiki_input_ids.shape) == (1, 299_078)

def evaluate_wikitext(model, input_ids):
    model.eval()
    total_tokens = input_ids.shape[1]
    expected_scored = total_tokens - 1
    previous_end = 0
    scored_tokens = 0
    windows = 0
    nll_sum = 0.0

    torch.cuda.synchronize(DEVICE)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    start = time.perf_counter()

    with torch.inference_mode():
        for begin in range(0, total_tokens, STRIDE):
            end = min(begin + WINDOW, total_tokens)
            batch = input_ids[:, begin:end].to(DEVICE)

            # Target at local index j is predicted by logits at j - 1.
            # The first window starts scoring at 1. Later windows start
            # at the first target beyond the preceding window.
            first_target = max(1, previous_end - begin)
            targets = batch[0, first_target:]
            logits = model(batch, use_cache=False).logits
            predictions = logits[0, first_target - 1 : -1, :].float()

            loss_sum = F.cross_entropy(predictions, targets, reduction="sum").item()
            if not math.isfinite(loss_sum):
                raise ValueError(f"Non-finite loss in window {windows + 1}.")

            nll_sum += loss_sum
            scored_tokens += targets.numel()
            windows += 1
            previous_end = end
            del predictions, logits, targets, batch

            if windows % 25 == 0 or end == total_tokens:
                elapsed = time.perf_counter() - start
                print(
                    f"{100 * scored_tokens / expected_scored:6.1f}% | "
                    f"{scored_tokens:,}/{expected_scored:,} scored | "
                    f"{elapsed:.1f} s",
                    flush=True,
                )
            if end == total_tokens:
                break

    assert scored_tokens == expected_scored, f"Unexpected scored count: {scored_tokens}"
    assert windows == 292, f"Unexpected window count: {windows}"

    torch.cuda.synchronize(DEVICE)
    elapsed = time.perf_counter() - start
    mean_nll = nll_sum / scored_tokens
    return {
        "model_id": "Qwen/Qwen2.5-1.5B",
        "revision": "8faed761d45a263340a0528343f099c05c9a4323",
        "configuration": "fp16",
        "dataset": "wikitext2_test",
        "window": WINDOW,
        "stride": STRIDE,
        "input_tokens": total_tokens,
        "scored_tokens": scored_tokens,
        "windows": windows,
        "mean_nll": mean_nll,
        "perplexity": math.exp(mean_nll),
        "evaluation_seconds": elapsed,
        "scored_tokens_per_second": scored_tokens / elapsed,
        "evaluation_peak_allocated_GiB": torch.cuda.max_memory_allocated(DEVICE) / 2**30,
        "evaluation_peak_reserved_GiB": torch.cuda.max_memory_reserved(DEVICE) / 2**30,
    }

if OUTPUT.exists():
    print(f"A baseline result already exists at {OUTPUT}")
    print(OUTPUT.read_text(encoding="utf-8"))
else:
    print("Evaluating dense Qwen2.5-1.5B on WikiText-2...", flush=True)
    result = evaluate_wikitext(model, wiki_input_ids)
    temporary = OUTPUT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(OUTPUT)
    print("\nDENSE 1.5B WIKITEXT-2 BASELINE COMPLETE")
    print(json.dumps(result, indent=2))
    print(f"Saved: {OUTPUT}")


# %% Cell 5 — Inspect the saved multiple-choice evaluator

import ast
from pathlib import Path

backup = Path("/kaggle/input/datasets/omaritani10/qwen05b-quality-complete-64evals")
matches = sorted(backup.rglob("magnitude_s20_evaluation_cell.py"))
if len(matches) != 1:
    available = sorted(p.name for p in backup.rglob("*evaluation*.py"))
    raise RuntimeError(
        f"Expected one magnitude_s20_evaluation_cell.py; found {len(matches)}. "
        f"Available evaluation scripts: {available}"
    )

script = matches[0]
source = script.read_text(encoding="utf-8")
tree = ast.parse(source)
print(f"Reading {script.relative_to(backup)}\n")

# Show the reusable functions and the top-level code that invokes them.
# Leave out the WikiText function body since that benchmark is complete.
for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        name = node.name.lower()
        if "wikitext" in name or "perplexity" in name:
            print(f"# WikiText function omitted: {node.name}\n")
            continue
    print(ast.get_source_segment(source, node))
    print()


# %% Cell 6 — Dense Qwen2.5-1.5B multiple-choice baselines

import ast
import hashlib
import json
import math
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path("/kaggle/working/wanda_qwen_final")
OUT = ROOT / "results" / "qwen2_5_1_5b"
MODEL_ID = "Qwen/Qwen2.5-1.5B"
REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
DEVICE = torch.device("cuda:0")

assert "model" in globals() and "tokenizer" in globals(), "Run Cell 2 first."
assert model.config._name_or_path == MODEL_ID
assert tokenizer.name_or_path == MODEL_ID
assert next(model.parameters()).device == DEVICE
assert next(model.parameters()).dtype == torch.float16
assert getattr(model, "_compression_run_id", None) is None
assert model.config._attn_implementation == "sdpa"
model.eval()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)

input_check = read_json(OUT / "evaluation_input_check.json")
assert input_check["model_revision"] == REVISION
data_dir = Path(input_check["evaluation_data_dir"])
backup_root = data_dir.parent.parent
reference_dir = backup_root / "results" / "qwen2_5_0_5b"

# Reuse the exact three scoring functions inspected in Cell 5.
source_path = backup_root / "scripts" / "magnitude_s20_evaluation_cell.py"
source = source_path.read_text(encoding="utf-8")
helper_names = {"clean_hellaswag", "prepare_mc_example", "score_answer"}
helpers = [
    node for node in ast.parse(source).body
    if isinstance(node, ast.FunctionDef) and node.name in helper_names
]
assert {node.name for node in helpers} == helper_names
helper_module = ast.Module(body=helpers, type_ignores=[])
helper_env = dict(
    re=re, math=math, torch=torch, F=F,
    model=model, tokenizer=tokenizer, DEVICE=DEVICE,
)
exec(compile(helper_module, str(source_path), "exec"), helper_env)
prepare_example = helper_env["prepare_mc_example"]
score_answer = helper_env["score_answer"]

tasks = {
    "arc_easy": ("arc_easy_test", 2376),
    "arc_challenge": ("arc_challenge_test", 1172),
    "hellaswag": ("hellaswag_validation_2000", 2000),
}

@torch.inference_mode()
def evaluate_task(task, dataset_key, expected_count):
    data_path = data_dir / f"{dataset_key}.jsonl"
    raw_data = data_path.read_bytes()
    digest = hashlib.sha256(raw_data).hexdigest()
    assert digest == input_check["benchmark_files"][data_path.name]["sha256"]

    rows = [json.loads(line) for line in raw_data.splitlines()]
    reference = read_json(reference_dir / f"fp16_{dataset_key}.json")
    assert len(rows) == len(reference["records"]) == expected_count

    spec = {
        "model": MODEL_ID,
        "revision": REVISION,
        "method": "fp16",
        "dataset": dataset_key,
        "dataset_sha256": digest,
        "protocol": reference["run_spec"]["protocol"],
        "scorer_source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "attention_implementation": "sdpa",
    }
    final = OUT / f"fp16_{dataset_key}.json"
    checkpoint = OUT / f"fp16_{dataset_key}.progress.json"

    if final.exists():
        saved = read_json(final)
        assert saved["run_spec"] == spec and len(saved["records"]) == expected_count
        print(f"{task} already complete.")
        return saved["summary"]

    records = []
    elapsed = 0.0
    if checkpoint.exists():
        saved = read_json(checkpoint)
        assert saved["run_spec"] == spec, "Checkpoint settings differ."
        records = saved["records"]
        elapsed = saved["elapsed_seconds"]
        assert len(records) <= expected_count
        for i, record in enumerate(records):
            assert record["row_index"] == i
            assert record["source_id"] == reference["records"][i]["source_id"]
            assert record["gold_index"] == reference["records"][i]["gold_index"]

    print(f"\nRunning {task} from {len(records):,}/{expected_count:,}", flush=True)
    started = time.perf_counter()

    for i in range(len(records), expected_count):
        row = rows[i]
        prompt, choices, gold = prepare_example(task, row)
        ref = reference["records"][i]
        source_id = str(row.get("id", row.get("ind", i)))
        assert source_id == ref["source_id"] and gold == ref["gold_index"]

        scores = [
            score_answer(prompt, answer, verify_builtin=(i == 0))
            for answer in choices
        ]
        # Confirm the same answer lengths used in the 0.5B evaluation.
        for score, old_score in zip(scores, ref["scores"], strict=True):
            assert score["answer_tokens"] == old_score["answer_tokens"]
            assert score["answer_characters"] == old_score["answer_characters"]

        raw = max(range(len(scores)), key=lambda j: scores[j]["log_probability"])
        norm = max(range(len(scores)), key=lambda j: scores[j]["char_normalized_score"])
        records.append({
            "row_index": i,
            "source_id": source_id,
            "gold_index": gold,
            "raw_prediction": raw,
            "normalized_prediction": norm,
            "raw_correct": raw == gold,
            "normalized_correct": norm == gold,
            "scores": scores,
        })

        if len(records) % 100 == 0 or len(records) == expected_count:
            elapsed += time.perf_counter() - started
            save_json(checkpoint, {
                "run_spec": spec, "records": records, "elapsed_seconds": elapsed,
            })
            print(f"  {len(records):,}/{expected_count:,} | {elapsed/60:.1f} min",
                  flush=True)
            started = time.perf_counter()

    raw_correct = sum(r["raw_correct"] for r in records)
    normalized_correct = sum(r["normalized_correct"] for r in records)
    summary = {
        "examples": len(records),
        "raw_correct": raw_correct,
        "accuracy": raw_correct / len(records),
        "normalized_correct": normalized_correct,
        "accuracy_char_normalized": normalized_correct / len(records),
        "evaluation_seconds": elapsed,
    }
    save_json(final, {"run_spec": spec, "summary": summary, "records": records})
    print(f"Saved {final.name}", flush=True)
    return summary

summaries = {}
for task, (dataset_key, count) in tasks.items():
    summaries[task] = evaluate_task(task, dataset_key, count)
    print(json.dumps(summaries[task], indent=2))

print("\nDENSE 1.5B BASELINE COMPLETE — 68/128 PROJECT EVALUATIONS")


# %% Cell 7 — Record the dense Qwen2.5-1.5B pruning scope

import json
from pathlib import Path

import torch

root = Path("/kaggle/working/wanda_qwen_final")
scope_path = root / "configs" / "qwen2_5_1_5b_pruning_scope.json"
scope_path.parent.mkdir(parents=True, exist_ok=True)

assert "model" in globals(), "Run Cell 2 to load the original dense model."
assert model.config._name_or_path == "Qwen/Qwen2.5-1.5B"
assert getattr(model, "_compression_run_id", None) is None
assert next(model.parameters()).device == torch.device("cuda:0")

projection_names = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
    "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)

blocks = model.model.layers
assert len(blocks) == 28

layers = []
eligible_weights = 0
initial_zeros = 0

with torch.inference_mode():
    for block_index, block in enumerate(blocks):
        block_linears = {
            name for name, module in block.named_modules()
            if isinstance(module, torch.nn.Linear)
        }
        assert block_linears == set(projection_names), (
            f"Unexpected linear-layer scope in block {block_index}: {block_linears}"
        )

        for name in projection_names:
            weight = block.get_submodule(name).weight
            assert weight.dtype == torch.float16
            count = weight.numel()
            zeros = count - int(torch.count_nonzero(weight).item())

            eligible_weights += count
            initial_zeros += zeros
            layers.append({
                "name": f"model.layers.{block_index}.{name}",
                "shape": list(weight.shape),
                "weights": count,
                "initial_zeros": zeros,
            })

total_parameters = sum(p.numel() for p in model.parameters())
assert total_parameters == 1_543_714_304
assert len(layers) == 196

report = {
    "model": "Qwen/Qwen2.5-1.5B",
    "revision": "8faed761d45a263340a0528343f099c05c9a4323",
    "transformer_blocks": len(blocks),
    "eligible_linear_layers": len(layers),
    "total_parameters": total_parameters,
    "eligible_weights": eligible_weights,
    "eligible_share_percent": 100 * eligible_weights / total_parameters,
    "initial_eligible_zeros": initial_zeros,
    "initial_eligible_sparsity_percent": 100 * initial_zeros / eligible_weights,
    "layers": layers,
}

if scope_path.exists():
    previous = json.loads(scope_path.read_text(encoding="utf-8"))
    assert previous == report, "Current weights or scope differ from the saved dense check."
else:
    temporary = scope_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(scope_path)

print("1.5B PRUNING SCOPE CHECK PASSED")
print(f"Transformer blocks: {len(blocks)}")
print(f"Eligible linear layers: {len(layers)}")
print(f"Total model parameters: {total_parameters:,}")
print(f"Eligible weights: {eligible_weights:,} ({report['eligible_share_percent']:.2f}%)")
print(f"Initial eligible zeros: {initial_zeros:,}")
print(f"Initial eligible-weight sparsity: {report['initial_eligible_sparsity_percent']:.6f}%")
print("\nFirst block:")
for entry in layers[:7]:
    print(f"  {entry['name']}: {entry['shape']}")
print(f"\nSaved: {scope_path}")


# %% Cell 8 — Verify seed-42 C4 inputs and dense block replay for Qwen2.5-1.5B

import hashlib
import json
from pathlib import Path

import torch

ROOT = Path("/kaggle/working/wanda_qwen_final")
OUT = ROOT / "results" / "qwen2_5_1_5b"
DEVICE = torch.device("cuda:0")
EXPECTED_HASH = "3cd26f5c111319900449d36d7cdc5e0107b0642665dd3bd2c9c64ae93fc73254"

assert "model" in globals(), "Run Cell 2 to load the dense model."
assert model.config._name_or_path == "Qwen/Qwen2.5-1.5B"
assert next(model.parameters()).device == DEVICE
assert getattr(model, "_compression_run_id", None) is None
model.eval()

input_report = json.loads((OUT / "evaluation_input_check.json").read_text())
data_dir = Path(input_report["evaluation_data_dir"]).parent
seed_file = data_dir / "calibration" / "c4_seed_42.json"
raw = seed_file.read_bytes()
digest = hashlib.sha256(raw).hexdigest()
assert digest == EXPECTED_HASH, (
    f"Seed-42 file hash differs from the original run.\n"
    f"Expected: {EXPECTED_HASH}\nObserved: {digest}\nFile: {seed_file}"
)

# Accept either a plain list of sequences or sequences nested in JSON records.
def token_sequences(value):
    if isinstance(value, list):
        if len(value) == 2048 and all(type(token) is int for token in value):
            yield value
        else:
            for item in value:
                if isinstance(item, (list, dict)):
                    yield from token_sequences(item)
    elif isinstance(value, dict):
        if "input_ids" in value:
            yield from token_sequences(value["input_ids"])
        else:
            for item in value.values():
                if isinstance(item, (list, dict)):
                    yield from token_sequences(item)

sequences = list(token_sequences(json.loads(raw)))
assert len(sequences) == 128, f"Expected 128 token sequences; found {len(sequences)}."
calibration_ids_42 = torch.tensor(sequences, dtype=torch.long)  # stays on CPU
assert tuple(calibration_ids_42.shape) == (128, 2048)
vocab_size = model.get_input_embeddings().num_embeddings
assert calibration_ids_42.min().item() >= 0
assert calibration_ids_42.max().item() < vocab_size
print("Seed 42 verified: 128 sequences × 2,048 tokens = 262,144 tokens.")

blocks = model.model.layers
assert len(blocks) == 28

def hidden_tensor(output):
    return output[0] if isinstance(output, (tuple, list)) else output

@torch.inference_mode()
def check_replay(ids):
    # Capture the actual block arguments from the installed Transformers version.
    calls = []
    first_input = []
    last_output = []

    def capture_input(module, args, kwargs):
        kwargs = dict(kwargs)
        if args:
            hidden = args[0]
            tail = args[1:]
            positional = True
        else:
            hidden = kwargs.pop("hidden_states")
            tail = ()
            positional = False
        if not calls:
            first_input.append(hidden.detach().clone())
        calls.append((positional, tail, kwargs))

    def capture_output(module, args, output):
        last_output.append(hidden_tensor(output).detach().clone())

    handles = []
    try:
        for block in blocks:
            handles.append(block.register_forward_pre_hook(capture_input, with_kwargs=True))
        handles.append(blocks[-1].register_forward_hook(capture_output))
        model.model(input_ids=ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()

    assert len(calls) == len(blocks) and len(last_output) == 1
    hidden = first_input[0]
    for block, (positional, tail, kwargs) in zip(blocks, calls, strict=True):
        if positional:
            output = block(hidden, *tail, **kwargs)
        else:
            output = block(hidden_states=hidden, **kwargs)
        hidden = hidden_tensor(output)

    reference = last_output[0]
    assert torch.isfinite(reference).all() and torch.isfinite(hidden).all()
    difference = (hidden.float() - reference.float()).abs()
    max_error = difference.max().item()
    assert torch.equal(hidden, reference), f"Block replay mismatch: max error {max_error}"
    return {
        "sequence_length": ids.shape[1],
        "blocks": len(calls),
        "max_absolute_difference": max_error,
        "mean_absolute_difference": difference.mean().item(),
    }

checks = []
for index in (0, 1):
    ids = calibration_ids_42[index:index + 1, :256].to(DEVICE)
    result = check_replay(ids)
    checks.append({"sample_index": index, **result})
    print(f"Sample {index}: 28 blocks replayed, max difference "
          f"{result['max_absolute_difference']:.6g}")

report = {
    "model": model.config._name_or_path,
    "revision": input_report["model_revision"],
    "calibration_file": str(seed_file),
    "calibration_sha256": digest,
    "calibration_shape": list(calibration_ids_42.shape),
    "checks": checks,
}
path = OUT / "seed42_calibration_and_block_replay.json"
path.write_text(json.dumps(report, indent=2), encoding="utf-8")
print("\n1.5B CALIBRATION AND BLOCK REPLAY PASSED")
print(f"Saved: {path}")


# %% Cell 9 — Qwen2.5-1.5B, sequential Wanda, 20% sparsity, C4 seed 42

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/kaggle/working/wanda_qwen_final")
MODEL_KEY = "qwen2_5_1_5b"
RUN_ID = "wanda_s20_seed42"
DEVICE = torch.device("cuda:0")
TARGET = 0.20

run_dir = ROOT / "results" / MODEL_KEY / RUN_ID
mask_dir = ROOT / "data" / "pruning_masks"
run_dir.mkdir(parents=True, exist_ok=True)
mask_dir.mkdir(parents=True, exist_ok=True)
report_path = run_dir / "pruning_report.json"
mask_path = mask_dir / f"{MODEL_KEY}_{RUN_ID}.npz"

assert "model" in globals() and "calibration_ids_42" in globals(), "Run Cells 2 and 8."
assert model.config._name_or_path == "Qwen/Qwen2.5-1.5B"
assert getattr(model, "_compression_run_id", None) is None, (
    "This model already has a compression tag. Use the original dense model."
)
assert tuple(calibration_ids_42.shape) == (128, 2048)
assert next(model.parameters()).device == DEVICE
assert next(model.parameters()).dtype == torch.float16
assert not report_path.exists(), f"This pruning run already has a report: {report_path}"

scope = json.loads((ROOT / "configs" / f"{MODEL_KEY}_pruning_scope.json").read_text())
replay = json.loads(
    (ROOT / "results" / MODEL_KEY / "seed42_calibration_and_block_replay.json").read_text()
)
assert all(check["max_absolute_difference"] == 0 for check in replay["checks"])
assert replay["calibration_sha256"] == (
    "3cd26f5c111319900449d36d7cdc5e0107b0642665dd3bd2c9c64ae93fc73254"
)

model.eval()
blocks = model.model.layers
assert len(blocks) == 28
projection_names = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
    "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)

# Check each eligible layer against its recorded dense shape and zero count.
for entry in scope["layers"]:
    weight = model.get_submodule(entry["name"]).weight
    assert list(weight.shape) == entry["shape"]
    zeros = weight.numel() - torch.count_nonzero(weight).item()
    assert zeros == entry["initial_zeros"], f"Dense check failed: {entry['name']}"

class FirstBlockCaptured(Exception):
    pass

@torch.inference_mode()
def prune_wanda():
    cpu_ids = calibration_ids_42.cpu()
    sample_count, seq_len = cpu_ids.shape
    hidden_size = model.config.hidden_size

    # Hold calibration activations in CPU RAM. Only one sequence is on the T4
    # during each block forward. Rows can be updated in place after pruning.
    states = torch.empty((sample_count, seq_len, hidden_size), dtype=torch.float16)
    block_args = []

    # Capture the block arguments for a full-length sequence. All 128 inputs
    # have identical length, no padding, identical positions and no KV cache.
    def capture_args(module, args, kwargs):
        kwargs = dict(kwargs)
        if args:
            tail = args[1:]
            positional = True
            first_hidden = args[0]
        else:
            tail = ()
            positional = False
            first_hidden = kwargs.pop("hidden_states")
        block_args.append((positional, tail, kwargs, first_hidden.detach()))
        raise FirstBlockCaptured()

    handle = blocks[0].register_forward_pre_hook(capture_args, with_kwargs=True)
    try:
        try:
            model.model(input_ids=cpu_ids[:1].to(DEVICE), use_cache=False)
        except FirstBlockCaptured:
            pass
    finally:
        handle.remove()

    assert len(block_args) == 1
    positional, tail, kwargs, first_hidden = block_args.pop()
    embed = model.get_input_embeddings()
    assert torch.equal(embed(cpu_ids[:1].to(DEVICE)), first_hidden), (
        "First-block input differs from the embedding output."
    )
    for i in range(sample_count):
        states[i].copy_(embed(cpu_ids[i:i + 1].to(DEVICE))[0])

    def run_block(block, hidden):
        if positional:
            output = block(hidden, *tail, **kwargs)
        else:
            output = block(hidden_states=hidden, **kwargs)
        return output[0] if isinstance(output, (tuple, list)) else output

    packed_masks = {}
    layer_info = []
    selected_total = 0
    actual_zeros_total = 0

    for block_index, block in enumerate(blocks):
        block_start = time.perf_counter()
        modules = {name: block.get_submodule(name) for name in projection_names}
        sums = {
            name: torch.zeros(module.in_features, device=DEVICE, dtype=torch.float32)
            for name, module in modules.items()
        }

        def accumulator(name):
            def hook(module, args):
                x = args[0].detach().reshape(-1, module.in_features).float()
                sums[name].add_(x.square().sum(dim=0))
            return hook

        handles = []
        try:
            for name, module in modules.items():
                handles.append(module.register_forward_pre_hook(accumulator(name)))
            for i in range(sample_count):
                run_block(block, states[i:i + 1].to(DEVICE))
        finally:
            for handle in handles:
                handle.remove()

        for name, module in modules.items():
            weight = module.weight
            rows, cols = weight.shape
            per_row = math.floor(TARGET * cols)
            scale = (sums[name] / sample_count).sqrt()
            assert torch.isfinite(scale).all().item()

            # Pack each row separately. Bit 1 marks a selected weight.
            packed = np.empty((rows, (cols + 7) // 8), dtype=np.uint8)
            for start in range(0, rows, 128):
                stop = min(start + 128, rows)
                part = weight[start:stop]
                scores = part.float().abs() * scale
                indices = torch.argsort(scores, dim=1, stable=True)[:, :per_row]
                mask = torch.zeros_like(part, dtype=torch.bool)
                mask.scatter_(1, indices, True)
                part.masked_fill_(mask, 0)
                packed[start:stop] = np.packbits(
                    mask.cpu().numpy(), axis=1, bitorder="little"
                )

            full_name = f"model.layers.{block_index}.{name}"
            packed_masks[full_name] = packed
            selected = rows * per_row
            actual_zeros = weight.numel() - torch.count_nonzero(weight).item()
            assert actual_zeros >= selected
            selected_total += selected
            actual_zeros_total += actual_zeros
            layer_info.append({
                "name": full_name, "shape": [rows, cols],
                "selected_per_row": per_row, "selected": selected,
                "actual_zeros": actual_zeros,
            })

        # Propagate pruned outputs before collecting the next block's statistics.
        for i in range(sample_count):
            hidden = run_block(block, states[i:i + 1].to(DEVICE))
            states[i].copy_(hidden[0])

        if not torch.isfinite(states[-1]).all().item():
            raise ValueError(f"Non-finite calibration output at block {block_index + 1}")
        print(f"Block {block_index + 1:02d}/28 complete | "
              f"{time.perf_counter() - block_start:.1f} s", flush=True)

    return packed_masks, layer_info, selected_total, actual_zeros_total

torch.cuda.synchronize(DEVICE)
torch.cuda.reset_peak_memory_stats(DEVICE)
started = time.perf_counter()
model._compression_run_id = f"{RUN_ID}_in_progress"

print("Starting Wanda 20%, seed 42 on the original dense Qwen2.5-1.5B...", flush=True)
packed_masks, layer_info, selected, actual_zeros = prune_wanda()
torch.cuda.synchronize(DEVICE)
pruning_seconds = time.perf_counter() - started

eligible = sum(math.prod(entry["shape"]) for entry in layer_info)
assert eligible == scope["eligible_weights"] and len(layer_info) == 196
assert selected <= actual_zeros <= selected + scope["initial_eligible_zeros"]

mask_tmp = mask_path.with_suffix(".tmp")
with mask_tmp.open("wb") as f:
    np.savez_compressed(f, **packed_masks)
with np.load(mask_tmp, allow_pickle=False) as saved:
    assert set(saved.files) == set(packed_masks)
    for name, packed in packed_masks.items():
        assert np.array_equal(saved[name], packed), f"Mask verification failed: {name}"
mask_tmp.replace(mask_path)
del packed_masks

report = {
    "status": "completed",
    "run_id": RUN_ID,
    "model": scope["model"],
    "revision": scope["revision"],
    "method": "sequential row-wise Wanda",
    "calibration_seed": 42,
    "calibration_sha256": replay["calibration_sha256"],
    "calibration_shape": list(calibration_ids_42.shape),
    "requested_eligible_sparsity": TARGET,
    "eligible_weights": eligible,
    "selected_weights": selected,
    "selected_mask_fraction": selected / eligible,
    "actual_eligible_sparsity": actual_zeros / eligible,
    "pruning_seconds_excluding_mask_save": pruning_seconds,
    "peak_allocated_GiB": torch.cuda.max_memory_allocated(DEVICE) / 2**30,
    "mask_sha256": hashlib.sha256(mask_path.read_bytes()).hexdigest(),
    "mask_format": "per-layer uint8 arrays, packed along input columns, little bit order",
    "layers": layer_info,
}
tmp = report_path.with_suffix(".json.tmp")
tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
tmp.replace(report_path)
model._compression_run_id = RUN_ID

print("\nWANDA 1.5B — 20%, SEED 42 READY FOR EVALUATION")
print(f"Selected eligible weights: {selected:,}/{eligible:,} ({100 * selected / eligible:.6f}%)")
print(f"Actual eligible sparsity: {100 * actual_zeros / eligible:.6f}%")
print(f"Pruning time: {pruning_seconds / 60:.2f} min")
print(f"Peak allocated GPU memory: {report['peak_allocated_GiB']:.3f} GiB")
print(f"Report: {report_path}")
print(f"Masks: {mask_path}")


# %% Cell 10 — Evaluate Qwen2.5-1.5B, Wanda 20%, calibration seed 42

import hashlib
import json
import time
from pathlib import Path

import torch

ROOT = Path("/kaggle/working/wanda_qwen_final")
BASE = ROOT / "results" / "qwen2_5_1_5b"
RUN = "wanda_s20_seed42"
DEST = BASE / RUN

assert getattr(model, "_compression_run_id", None) == RUN, (
    f"Expected the loaded {RUN} model. Stop and check the model before evaluating."
)
assert helper_env["model"] is model, "The multiple-choice scorer references a different model."
assert helper_env["tokenizer"] is tokenizer
assert (WINDOW, STRIDE) == (2048, 1024)
assert tuple(wiki_input_ids.shape) == (1, 299_078)
model.eval()

pruning = read_json(DEST / "pruning_report.json")
assert pruning["status"] == "completed" and pruning["run_id"] == RUN
assert pruning["selected_weights"] == 261_918_720
mask_path = ROOT / "data" / "pruning_masks" / f"qwen2_5_1_5b_{RUN}.npz"
assert hashlib.sha256(mask_path.read_bytes()).hexdigest() == pruning["mask_sha256"]

run_info = {
    "model": pruning["model"],
    "revision": pruning["revision"],
    "method": RUN,
    "calibration_seed": 42,
    "calibration_sha256": pruning["calibration_sha256"],
    "pruning_mask_sha256": pruning["mask_sha256"],
}
print(f"Verified loaded run: {RUN}", flush=True)

# 1. WikiText-2, using the same overlapping windows as the dense baseline.
wiki_path = DEST / "wikitext2_test.json"
dense_wiki = read_json(BASE / "fp16_wikitext2_test.json")
wiki_spec = {
    **run_info,
    "dataset": "wikitext2_test",
    "dataset_sha256": input_check["benchmark_files"]["wikitext2_test.jsonl"]["sha256"],
    "window": WINDOW,
    "stride": STRIDE,
}

if wiki_path.exists():
    saved = read_json(wiki_path)
    assert saved["run_spec"] == wiki_spec
    wiki = saved["summary"]
    assert wiki["scored_tokens"] == dense_wiki["scored_tokens"]
else:
    print("\nRunning WikiText-2...", flush=True)
    wiki = evaluate_wikitext(model, wiki_input_ids)
    # Cell 4's evaluator labels its output "fp16" for the dense run.
    # Record the actual compression configuration for this run.
    wiki["configuration"] = RUN
    assert wiki["scored_tokens"] == dense_wiki["scored_tokens"] == 299_077
    assert wiki["windows"] == dense_wiki["windows"] == 292
    baseline_ppl = dense_wiki["perplexity"]
    wiki["baseline_perplexity"] = baseline_ppl
    wiki["perplexity_change"] = wiki["perplexity"] - baseline_ppl
    wiki["perplexity_relative_change_percent"] = 100 * (
        wiki["perplexity"] / baseline_ppl - 1
    )
    save_json(wiki_path, {"run_spec": wiki_spec, "summary": wiki})

print(f"WikiText-2 perplexity: {wiki['perplexity']:.4f} "
      f"({wiki['perplexity_relative_change_percent']:+.2f}% vs dense)", flush=True)

# 2–4. Multiple choice, paired against this model's dense predictions.
@torch.inference_mode()
def evaluate_pruned_mc(task, dataset_key, expected_count):
    dense = read_json(BASE / f"fp16_{dataset_key}.json")
    path = data_dir / f"{dataset_key}.jsonl"
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == dense["run_spec"]["dataset_sha256"]
    rows = [json.loads(line) for line in data.splitlines()]
    assert len(rows) == len(dense["records"]) == expected_count
    assert dense["run_spec"]["model"] == run_info["model"]
    assert dense["run_spec"]["revision"] == run_info["revision"]

    spec = {**dense["run_spec"], **run_info}
    final = DEST / f"{dataset_key}.json"
    checkpoint = DEST / f"{dataset_key}.progress.json"

    if final.exists():
        saved = read_json(final)
        assert saved["run_spec"] == spec and len(saved["records"]) == expected_count
        print(f"{task}: using completed result.", flush=True)
        return saved["summary"]

    records = []
    elapsed = 0.0
    if checkpoint.exists():
        previous = read_json(checkpoint)
        assert previous["run_spec"] == spec
        records = previous["records"]
        elapsed = previous["elapsed_seconds"]
        assert len(records) <= expected_count
        for i, record in enumerate(records):
            ref = dense["records"][i]
            assert record["row_index"] == i
            assert (record["source_id"], record["gold_index"]) == (
                ref["source_id"], ref["gold_index"]
            )

    print(f"\nRunning {task} from {len(records):,}/{expected_count:,}", flush=True)
    started = time.perf_counter()

    for i in range(len(records), expected_count):
        row = rows[i]
        ref = dense["records"][i]
        prompt, choices, gold = prepare_example(task, row)
        source_id = str(row.get("id", row.get("ind", i)))
        assert source_id == ref["source_id"] and gold == ref["gold_index"]

        scores = [
            score_answer(prompt, answer, verify_builtin=(i == 0))
            for answer in choices
        ]
        for current, original in zip(scores, ref["scores"], strict=True):
            assert current["answer_tokens"] == original["answer_tokens"]
            assert current["answer_characters"] == original["answer_characters"]

        raw = max(range(len(scores)), key=lambda j: scores[j]["log_probability"])
        norm = max(range(len(scores)), key=lambda j: scores[j]["char_normalized_score"])
        records.append({
            "row_index": i,
            "source_id": source_id,
            "gold_index": gold,
            "raw_prediction": raw,
            "normalized_prediction": norm,
            "raw_correct": raw == gold,
            "normalized_correct": norm == gold,
            "scores": scores,
        })

        if len(records) % 100 == 0 or len(records) == expected_count:
            elapsed += time.perf_counter() - started
            save_json(checkpoint, {
                "run_spec": spec, "records": records, "elapsed_seconds": elapsed,
            })
            print(f"  {len(records):,}/{expected_count:,} | {elapsed/60:.1f} min",
                  flush=True)
            started = time.perf_counter()

    raw_correct = sum(r["raw_correct"] for r in records)
    norm_correct = sum(r["normalized_correct"] for r in records)
    raw_acc = raw_correct / expected_count
    norm_acc = norm_correct / expected_count
    baseline = dense["summary"]
    summary = {
        "examples": expected_count,
        "raw_correct": raw_correct,
        "accuracy": raw_acc,
        "normalized_correct": norm_correct,
        "accuracy_char_normalized": norm_acc,
        "raw_change_percentage_points": 100 * (raw_acc - baseline["accuracy"]),
        "normalized_change_percentage_points": 100 * (
            norm_acc - baseline["accuracy_char_normalized"]
        ),
        "evaluation_seconds": elapsed,
    }
    save_json(final, {"run_spec": spec, "summary": summary, "records": records})
    return summary

results = {"wikitext2": wiki}
for task, (dataset_key, count) in tasks.items():
    results[task] = evaluate_pruned_mc(task, dataset_key, count)
    print(json.dumps(results[task], indent=2), flush=True)

print("\nWANDA 1.5B 20%, SEED 42 — ALL FOUR BENCHMARKS COMPLETE")
print("Project progress: 72/128 evaluations")
print(f"Results saved in: {DEST}")


# %% Cell 10 recovery — resume the three multiple-choice benchmarks

import hashlib
import json
from pathlib import Path

assert getattr(model, "_compression_run_id", None) == "wanda_s20_seed42", (
    "This cell needs the seed-42 pruned model from Cell 9."
)
assert helper_env["model"] is model, "The scorer must reference the loaded pruned model."

# Cell 6 and evaluate_pruned_mc use this global as the evaluation folder.
input_check = read_json(BASE / "evaluation_input_check.json")
data_dir = Path(input_check["evaluation_data_dir"])

for task, (dataset_key, count) in tasks.items():
    path = data_dir / f"{dataset_key}.jsonl"
    expected = input_check["benchmark_files"][path.name]
    assert path.is_file(), f"Missing evaluation file: {path}"
    assert expected["rows"] == count
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected["sha256"]
    print(f"Verified {task}: {count:,} examples")

wiki_saved = read_json(DEST / "wikitext2_test.json")
assert wiki_saved["run_spec"]["method"] == "wanda_s20_seed42"
wiki = wiki_saved["summary"]
assert wiki["scored_tokens"] == 299_077
print(f"\nUsing saved WikiText-2 perplexity: {wiki['perplexity']:.4f}")

results = {"wikitext2": wiki}
for task, (dataset_key, count) in tasks.items():
    results[task] = evaluate_pruned_mc(task, dataset_key, count)
    print(f"\n{task} complete")
    print(json.dumps(results[task], indent=2), flush=True)

print("\nWANDA 1.5B 20%, SEED 42 — ALL FOUR BENCHMARKS COMPLETE")
print("Project progress: 72/128 evaluations")
print(f"Results saved in: {DEST}")


# %% Cell 11 — Paired accuracy analysis: dense vs Wanda 20%, seed 42

import json
from pathlib import Path

import numpy as np
import pandas as pd

base = Path("/kaggle/working/wanda_qwen_final/results/qwen2_5_1_5b")
run_id = "wanda_s20_seed42"
run_dir = base / run_id
bootstrap_draws = 20_000
bootstrap_seed = 2026
rng = np.random.default_rng(bootstrap_seed)

datasets = {
    "ARC-Easy": ("arc_easy_test", 2376),
    "ARC-Challenge": ("arc_challenge_test", 1172),
    "HellaSwag": ("hellaswag_validation_2000", 2000),
}
metrics = {
    "Raw accuracy": ("raw_correct", "raw_change_percentage_points"),
    "Character-normalized accuracy": (
        "normalized_correct", "normalized_change_percentage_points"
    ),
}

analysis = []
for task, (dataset, expected_count) in datasets.items():
    dense = json.loads((base / f"fp16_{dataset}.json").read_text())
    pruned = json.loads((run_dir / f"{dataset}.json").read_text())

    assert pruned["run_spec"]["method"] == run_id
    for key in ("model", "revision", "dataset_sha256", "protocol"):
        assert dense["run_spec"][key] == pruned["run_spec"][key], (task, key)

    before = dense["records"]
    after = pruned["records"]
    assert len(before) == len(after) == expected_count

    for i, (a, b) in enumerate(zip(before, after, strict=True)):
        assert a["row_index"] == b["row_index"] == i
        assert (a["source_id"], a["gold_index"]) == (b["source_id"], b["gold_index"])

    for metric, (correct_key, change_key) in metrics.items():
        differences = np.array([
            int(b[correct_key]) - int(a[correct_key])
            for a, b in zip(before, after, strict=True)
        ])
        improved = int((differences == 1).sum())
        worsened = int((differences == -1).sum())
        unchanged = expected_count - improved - worsened
        change_pp = 100 * differences.mean()
        assert np.isclose(change_pp, pruned["summary"][change_key])

        # Each paired question contributes +1, -1, or 0. Resampling these
        # three counts is equivalent to resampling the paired questions.
        probs = np.array([improved, worsened, unchanged]) / expected_count
        counts = rng.multinomial(expected_count, probs, size=bootstrap_draws)
        boot_pp = 100 * (counts[:, 0] - counts[:, 1]) / expected_count
        lower, upper = np.quantile(boot_pp, [0.025, 0.975])

        analysis.append({
            "task": task,
            "metric": metric,
            "change_percentage_points": change_pp,
            "ci95_lower_pp": lower,
            "ci95_upper_pp": upper,
            "improved_questions": improved,
            "worsened_questions": worsened,
        })

table = pd.DataFrame(analysis)
table.to_csv(run_dir / "paired_accuracy_analysis.csv", index=False)
(run_dir / "paired_accuracy_analysis.json").write_text(json.dumps({
    "run": run_id,
    "comparison": "pruned minus dense",
    "interval": "paired question-level percentile bootstrap, unadjusted",
    "bootstrap_draws": bootstrap_draws,
    "bootstrap_seed": bootstrap_seed,
    "results": table.to_dict(orient="records"),
}, indent=2))

print("1.5B WANDA 20%, SEED 42 — PAIRED ANALYSIS COMPLETE")
print(table.round(3).to_string(index=False))
print(f"\nSaved in: {run_dir}")


# %% Cell 12 — Repeat Qwen2.5-1.5B Wanda 20% with calibration seed 43

import gc
import hashlib
import inspect
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = Path("/kaggle/working/wanda_qwen_final")
MODEL_KEY = "qwen2_5_1_5b"
MODEL_ID = "Qwen/Qwen2.5-1.5B"
REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
BASE = ROOT / "results" / MODEL_KEY
DEVICE = torch.device("cuda:0")
TARGET = 0.20
SEED = 43
RUN_ID = "wanda_s20_seed43"
EXPECTED_HASH = "24b65876bab5097afa8708ec0fb47261d603c08a059dec3c8c89f5b0c57e3f9f"

run_dir = BASE / RUN_ID
mask_dir = ROOT / "data" / "pruning_masks"
report_path = run_dir / "pruning_report.json"
mask_path = mask_dir / f"{MODEL_KEY}_{RUN_ID}.npz"

assert not report_path.exists(), f"A completed pruning report already exists: {report_path}"
assert "prune_wanda" in globals() and "token_sequences" in globals(), (
    "This cell uses the helpers from Cells 8 and 9 in the current session."
)

# Give Cell 9's verified function an explicit calibration argument so later
# seeds can use it without overwriting the seed-42 calibration tensor.
source = inspect.getsource(inspect.unwrap(prune_wanda))
old_header = "def prune_wanda():"
old_input = "cpu_ids = calibration_ids_42.cpu()"
assert source.count(old_header) == 1 and source.count(old_input) == 1
source = source.replace(old_header, "def prune_wanda_for_ids(calibration_ids):")
source = source.replace(old_input, "cpu_ids = calibration_ids.cpu()")

script_path = ROOT / "scripts" / "qwen_1_5b_wanda_for_ids.py"
script_path.parent.mkdir(parents=True, exist_ok=True)
script_path.write_text(source, encoding="utf-8")
exec(compile(source, str(script_path), "exec"), globals())

# Read from the calibration folder without changing the evaluation folder.
input_check = json.loads((BASE / "evaluation_input_check.json").read_text())
evaluation_dir = Path(input_check["evaluation_data_dir"])
seed_path = evaluation_dir.parent / "calibration" / "c4_seed_43.json"
raw = seed_path.read_bytes()
assert hashlib.sha256(raw).hexdigest() == EXPECTED_HASH, "Seed-43 file hash mismatch."

calibration_ids_43 = torch.tensor(
    list(token_sequences(json.loads(raw))), dtype=torch.long
)
assert tuple(calibration_ids_43.shape) == (128, 2048)
print("Seed-43 C4 file verified: 128 sequences × 2,048 tokens.", flush=True)

# Release the previous model, including references held by the scorer and
# the block list. The saved seed-42 predictions and masks are already on disk.
helper_env.pop("model", None)
for variable in ("model", "blocks", "weight"):
    globals().pop(variable, None)
gc.collect()
torch.cuda.empty_cache()

print("Reloading original dense Qwen2.5-1.5B...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
).eval()
helper_env["model"] = model
blocks = model.model.layers

scope = json.loads((ROOT / "configs" / f"{MODEL_KEY}_pruning_scope.json").read_text())
assert len(blocks) == 28 and len(scope["layers"]) == 196
assert calibration_ids_43.min().item() >= 0
assert calibration_ids_43.max().item() < model.get_input_embeddings().num_embeddings

for entry in scope["layers"]:
    weight = model.get_submodule(entry["name"]).weight
    assert list(weight.shape) == entry["shape"]
    zeros = weight.numel() - torch.count_nonzero(weight).item()
    assert zeros == entry["initial_zeros"], f"Dense check failed: {entry['name']}"
del weight
print("Dense starting weights verified across all 196 eligible layers.", flush=True)

run_dir.mkdir(parents=True, exist_ok=True)
mask_dir.mkdir(parents=True, exist_ok=True)
model._compression_run_id = RUN_ID + "_in_progress"
torch.cuda.synchronize(DEVICE)
torch.cuda.reset_peak_memory_stats(DEVICE)
started = time.perf_counter()

with torch.inference_mode():
    packed, layer_info, selected, actual_zeros = prune_wanda_for_ids(calibration_ids_43)

torch.cuda.synchronize(DEVICE)
elapsed = time.perf_counter() - started
peak_gib = torch.cuda.max_memory_allocated(DEVICE) / 2**30
eligible = scope["eligible_weights"]
assert len(layer_info) == 196
assert selected == 261_918_720, "Mask size differs from the matched seed-42 run."
assert selected <= actual_zeros <= selected + scope["initial_eligible_zeros"]

temporary = mask_path.with_suffix(".npz.tmp")
with temporary.open("wb") as f:
    np.savez_compressed(f, **packed)
with np.load(temporary, allow_pickle=False) as saved:
    assert set(saved.files) == set(packed)
    for name, mask in packed.items():
        assert np.array_equal(saved[name], mask), f"Saved mask mismatch: {name}"
temporary.replace(mask_path)
del packed

report = {
    "status": "completed",
    "run_id": RUN_ID,
    "model": MODEL_ID,
    "revision": REVISION,
    "method": "sequential row-wise Wanda",
    "calibration_seed": SEED,
    "calibration_sha256": EXPECTED_HASH,
    "calibration_shape": list(calibration_ids_43.shape),
    "requested_eligible_sparsity": TARGET,
    "eligible_weights": eligible,
    "selected_weights": selected,
    "selected_mask_fraction": selected / eligible,
    "actual_eligible_sparsity": actual_zeros / eligible,
    "pruning_seconds_excluding_mask_save": elapsed,
    "peak_allocated_GiB": peak_gib,
    "mask_sha256": hashlib.sha256(mask_path.read_bytes()).hexdigest(),
    "mask_format": "per-layer uint8 arrays, packed along input columns, little bit order",
    "layers": layer_info,
}
save_json(report_path, report)
model._compression_run_id = RUN_ID

print("\nWANDA 1.5B — 20%, SEED 43 READY FOR EVALUATION")
print(f"Selected eligible sparsity: {100 * selected / eligible:.6f}%")
print(f"Actual eligible sparsity: {100 * actual_zeros / eligible:.6f}%")
print(f"Pruning time: {elapsed / 60:.2f} min")
print(f"Peak allocated GPU memory: {peak_gib:.3f} GiB")
print(f"Report: {report_path}")
print(f"Masks: {mask_path}")


# %% Cell 13 — Qwen2.5-1.5B, Wanda 20%, seed 43, all four benchmarks

import hashlib
import json
from pathlib import Path

import torch

ROOT = Path("/kaggle/working/wanda_qwen_final")
BASE = ROOT / "results" / "qwen2_5_1_5b"
RUN = "wanda_s20_seed43"
DEST = BASE / RUN

# Cell 10's multiple-choice evaluator reads BASE, DEST, run_info, and
# data_dir at call time. Set all of them explicitly for this run.
assert getattr(model, "_compression_run_id", None) == RUN, (
    "Expected the seed-43 pruned model from Cell 12."
)
assert helper_env["model"] is model
assert helper_env["tokenizer"] is tokenizer
assert (WINDOW, STRIDE) == (2048, 1024)
assert tuple(wiki_input_ids.shape) == (1, 299_078)
model.eval()

pruning = read_json(DEST / "pruning_report.json")
assert pruning["status"] == "completed" and pruning["run_id"] == RUN
assert pruning["calibration_seed"] == 43
assert pruning["calibration_sha256"] == (
    "24b65876bab5097afa8708ec0fb47261d603c08a059dec3c8c89f5b0c57e3f9f"
)
assert pruning["selected_weights"] == 261_918_720

mask_path = ROOT / "data" / "pruning_masks" / f"qwen2_5_1_5b_{RUN}.npz"
assert hashlib.sha256(mask_path.read_bytes()).hexdigest() == pruning["mask_sha256"]

input_check = read_json(BASE / "evaluation_input_check.json")
data_dir = Path(input_check["evaluation_data_dir"])
tasks = {
    "arc_easy": ("arc_easy_test", 2376),
    "arc_challenge": ("arc_challenge_test", 1172),
    "hellaswag": ("hellaswag_validation_2000", 2000),
}

# Check all three paths before spending GPU time on WikiText-2.
for dataset_key, count in tasks.values():
    path = data_dir / f"{dataset_key}.jsonl"
    expected = input_check["benchmark_files"][path.name]
    assert path.is_file(), f"Missing evaluation file: {path}"
    assert expected["rows"] == count
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected["sha256"]

run_info = {
    "model": pruning["model"],
    "revision": pruning["revision"],
    "method": RUN,
    "calibration_seed": 43,
    "calibration_sha256": pruning["calibration_sha256"],
    "pruning_mask_sha256": pruning["mask_sha256"],
}
print(f"Verified loaded model, saved mask, and evaluation inputs for {RUN}.",
      flush=True)

dense_wiki = read_json(BASE / "fp16_wikitext2_test.json")
wiki_path = DEST / "wikitext2_test.json"
wiki_spec = {
    **run_info,
    "dataset": "wikitext2_test",
    "dataset_sha256": input_check["benchmark_files"]["wikitext2_test.jsonl"]["sha256"],
    "window": WINDOW,
    "stride": STRIDE,
}

if wiki_path.exists():
    saved = read_json(wiki_path)
    assert saved["run_spec"] == wiki_spec
    wiki = saved["summary"]
    assert wiki["scored_tokens"] == 299_077 and wiki["windows"] == 292
    print("Using completed seed-43 WikiText-2 result.")
else:
    print("\nRunning WikiText-2...", flush=True)
    wiki = evaluate_wikitext(model, wiki_input_ids)
    wiki["configuration"] = RUN
    assert wiki["scored_tokens"] == dense_wiki["scored_tokens"] == 299_077
    assert wiki["windows"] == dense_wiki["windows"] == 292

    dense_ppl = dense_wiki["perplexity"]
    wiki["baseline_perplexity"] = dense_ppl
    wiki["perplexity_change"] = wiki["perplexity"] - dense_ppl
    wiki["perplexity_relative_change_percent"] = 100 * (
        wiki["perplexity"] / dense_ppl - 1
    )
    save_json(wiki_path, {"run_spec": wiki_spec, "summary": wiki})

print(f"WikiText-2 perplexity: {wiki['perplexity']:.4f} "
      f"({wiki['perplexity_relative_change_percent']:+.2f}% vs dense)",
      flush=True)

results = {"wikitext2": wiki}
for task, (dataset_key, count) in tasks.items():
    results[task] = evaluate_pruned_mc(task, dataset_key, count)
    print(f"\n{task} complete")
    print(json.dumps(results[task], indent=2), flush=True)

print("\nWANDA 1.5B 20%, SEED 43 — ALL FOUR BENCHMARKS COMPLETE")
print("Project progress: 76/128 evaluations")
print(f"Results saved in: {DEST}")


# %% Cell 14 — Qwen2.5-1.5B, dense vs Wanda 20%, seed 43

import json
from pathlib import Path

import numpy as np
import pandas as pd

def paired_accuracy_analysis(base, run_id):
    run_dir = base / run_id
    tasks_to_check = {
        "ARC-Easy": ("arc_easy_test", 2376),
        "ARC-Challenge": ("arc_challenge_test", 1172),
        "HellaSwag": ("hellaswag_validation_2000", 2000),
    }
    metrics_to_check = {
        "Raw accuracy": ("raw_correct", "raw_change_percentage_points"),
        "Character-normalized accuracy": (
            "normalized_correct", "normalized_change_percentage_points"
        ),
    }

    draws = 20_000
    bootstrap_seed = 2026
    rng = np.random.default_rng(bootstrap_seed)
    analysis = []

    for task, (dataset, n) in tasks_to_check.items():
        dense = json.loads((base / f"fp16_{dataset}.json").read_text())
        pruned = json.loads((run_dir / f"{dataset}.json").read_text())

        assert pruned["run_spec"]["method"] == run_id
        for key in ("model", "revision", "dataset_sha256", "protocol"):
            assert dense["run_spec"][key] == pruned["run_spec"][key], (task, key)

        before, after = dense["records"], pruned["records"]
        assert len(before) == len(after) == n

        for i, (a, b) in enumerate(zip(before, after, strict=True)):
            assert a["row_index"] == b["row_index"] == i
            assert (a["source_id"], a["gold_index"]) == (b["source_id"], b["gold_index"])

        for metric, (correct_key, change_key) in metrics_to_check.items():
            diff = np.array([
                int(b[correct_key]) - int(a[correct_key])
                for a, b in zip(before, after, strict=True)
            ])
            improved = int((diff == 1).sum())
            worsened = int((diff == -1).sum())
            unchanged = n - improved - worsened
            change_pp = 100 * diff.mean()
            assert np.isclose(change_pp, pruned["summary"][change_key])

            # Resample paired questions using their three possible changes.
            probs = np.array([improved, worsened, unchanged]) / n
            counts = rng.multinomial(n, probs, size=draws)
            boot_pp = 100 * (counts[:, 0] - counts[:, 1]) / n
            low, high = np.quantile(boot_pp, [0.025, 0.975])

            analysis.append({
                "task": task,
                "metric": metric,
                "change_percentage_points": change_pp,
                "ci95_lower_pp": low,
                "ci95_upper_pp": high,
                "improved_questions": improved,
                "worsened_questions": worsened,
            })

    table = pd.DataFrame(analysis)
    table.to_csv(run_dir / "paired_accuracy_analysis.csv", index=False)
    (run_dir / "paired_accuracy_analysis.json").write_text(json.dumps({
        "run": run_id,
        "comparison": "pruned minus dense",
        "interval": "paired question-level percentile bootstrap, unadjusted",
        "bootstrap_draws": draws,
        "bootstrap_seed": bootstrap_seed,
        "results": table.to_dict(orient="records"),
    }, indent=2), encoding="utf-8")

    print(f"{run_id} — PAIRED ANALYSIS COMPLETE")
    print(table.round(3).to_string(index=False))
    print(f"\nSaved in: {run_dir}")

paired_accuracy_analysis(
    Path("/kaggle/working/wanda_qwen_final/results/qwen2_5_1_5b"),
    "wanda_s20_seed43",
)


# %% Cell 15 — Qwen2.5-1.5B, sequential Wanda 20%, C4 seed 44

import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = Path("/kaggle/working/wanda_qwen_final")
MODEL_KEY = "qwen2_5_1_5b"
MODEL_ID = "Qwen/Qwen2.5-1.5B"
REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
BASE = ROOT / "results" / MODEL_KEY
DEVICE = torch.device("cuda:0")
TARGET = 0.20
SEED = 44
RUN_ID = "wanda_s20_seed44"
EXPECTED_HASH = "9d7d578c15df1ebb046b05114702ab696c292c8dabc39169125db75955faa778"

run_dir = BASE / RUN_ID
mask_dir = ROOT / "data" / "pruning_masks"
report_path = run_dir / "pruning_report.json"
mask_path = mask_dir / f"{MODEL_KEY}_{RUN_ID}.npz"

assert callable(globals().get("prune_wanda_for_ids")), "Cell 12's pruning helper is needed."
assert not report_path.exists(), f"Seed 44 already has a pruning report: {report_path}"

# Keep the evaluation folder available to the benchmark scorer.
input_check = read_json(BASE / "evaluation_input_check.json")
data_dir = Path(input_check["evaluation_data_dir"])
seed_path = data_dir.parent / "calibration" / "c4_seed_44.json"
raw = seed_path.read_bytes()
assert hashlib.sha256(raw).hexdigest() == EXPECTED_HASH, "Seed-44 C4 hash mismatch."

calibration_ids_44 = torch.tensor(
    list(token_sequences(json.loads(raw))), dtype=torch.long
)
assert tuple(calibration_ids_44.shape) == (128, 2048)
print("Seed-44 calibration verified: 128 sequences × 2,048 tokens.", flush=True)

# Release references to the seed-43 GPU model before loading fresh weights.
helper_env.pop("model", None)
for variable in ("model", "blocks", "weight"):
    globals().pop(variable, None)
gc.collect()
torch.cuda.empty_cache()

print("Loading the original dense Qwen2.5-1.5B checkpoint...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
).eval()
blocks = model.model.layers
helper_env["model"] = model

scope = read_json(ROOT / "configs" / f"{MODEL_KEY}_pruning_scope.json")
assert len(blocks) == 28 and len(scope["layers"]) == 196
assert 0 <= calibration_ids_44.min().item()
assert calibration_ids_44.max().item() < model.get_input_embeddings().num_embeddings

for entry in scope["layers"]:
    weight = model.get_submodule(entry["name"]).weight
    assert list(weight.shape) == entry["shape"]
    zeros = weight.numel() - torch.count_nonzero(weight).item()
    assert zeros == entry["initial_zeros"], f"Dense check failed: {entry['name']}"
del weight
print("Dense starting weights verified across all 196 eligible layers.", flush=True)

run_dir.mkdir(parents=True, exist_ok=True)
mask_dir.mkdir(parents=True, exist_ok=True)
model._compression_run_id = RUN_ID + "_in_progress"
torch.cuda.synchronize(DEVICE)
torch.cuda.reset_peak_memory_stats(DEVICE)
started = time.perf_counter()

with torch.inference_mode():
    packed, layer_info, selected, actual_zeros = prune_wanda_for_ids(calibration_ids_44)

torch.cuda.synchronize(DEVICE)
elapsed = time.perf_counter() - started
peak_gib = torch.cuda.max_memory_allocated(DEVICE) / 2**30
eligible = scope["eligible_weights"]

assert len(layer_info) == 196
assert selected == 261_918_720, "Selected count differs from seeds 42 and 43."
assert selected <= actual_zeros <= selected + scope["initial_eligible_zeros"]

temporary = mask_path.with_suffix(".npz.tmp")
with temporary.open("wb") as f:
    np.savez_compressed(f, **packed)
with np.load(temporary, allow_pickle=False) as saved:
    assert set(saved.files) == set(packed)
    for name, mask in packed.items():
        assert np.array_equal(saved[name], mask), f"Saved mask mismatch: {name}"
temporary.replace(mask_path)
del packed

report = {
    "status": "completed",
    "run_id": RUN_ID,
    "model": MODEL_ID,
    "revision": REVISION,
    "method": "sequential row-wise Wanda",
    "calibration_seed": SEED,
    "calibration_sha256": EXPECTED_HASH,
    "calibration_shape": list(calibration_ids_44.shape),
    "requested_eligible_sparsity": TARGET,
    "eligible_weights": eligible,
    "selected_weights": selected,
    "selected_mask_fraction": selected / eligible,
    "actual_eligible_sparsity": actual_zeros / eligible,
    "pruning_seconds_excluding_mask_save": elapsed,
    "peak_allocated_GiB": peak_gib,
    "mask_sha256": hashlib.sha256(mask_path.read_bytes()).hexdigest(),
    "mask_format": "per-layer uint8 arrays, packed along input columns, little bit order",
    "layers": layer_info,
}
save_json(report_path, report)
model._compression_run_id = RUN_ID

print("\nWANDA 1.5B — 20%, SEED 44 READY FOR EVALUATION")
print(f"Selected eligible sparsity: {100 * selected / eligible:.6f}%")
print(f"Actual eligible sparsity: {100 * actual_zeros / eligible:.6f}%")
print(f"Pruning time: {elapsed / 60:.2f} min")
print(f"Peak allocated GPU memory: {peak_gib:.3f} GiB")
print(f"Report: {report_path}")
print(f"Masks: {mask_path}")


# %% Cell 16 — Evaluate Wanda 20%, seed 44 and summarize all three 1.5B runs

import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path("/kaggle/working/wanda_qwen_final")
BASE = ROOT / "results" / "qwen2_5_1_5b"
RUN = "wanda_s20_seed44"
DEST = BASE / RUN

assert getattr(model, "_compression_run_id", None) == RUN, (
    "Expected the seed-44 pruned model from Cell 15."
)
assert helper_env["model"] is model and helper_env["tokenizer"] is tokenizer
assert (WINDOW, STRIDE) == (2048, 1024)
assert tuple(wiki_input_ids.shape) == (1, 299_078)
model.eval()

pruning = read_json(DEST / "pruning_report.json")
assert pruning["status"] == "completed" and pruning["run_id"] == RUN
assert pruning["calibration_seed"] == 44
assert pruning["calibration_sha256"] == (
    "9d7d578c15df1ebb046b05114702ab696c292c8dabc39169125db75955faa778"
)
assert pruning["selected_weights"] == 261_918_720

mask_path = ROOT / "data" / "pruning_masks" / f"qwen2_5_1_5b_{RUN}.npz"
assert hashlib.sha256(mask_path.read_bytes()).hexdigest() == pruning["mask_sha256"]

# evaluate_pruned_mc reads data_dir, DEST and run_info when called.
input_check = read_json(BASE / "evaluation_input_check.json")
data_dir = Path(input_check["evaluation_data_dir"])
tasks = {
    "arc_easy": ("arc_easy_test", 2376),
    "arc_challenge": ("arc_challenge_test", 1172),
    "hellaswag": ("hellaswag_validation_2000", 2000),
}
for dataset_key, count in tasks.values():
    path = data_dir / f"{dataset_key}.jsonl"
    expected = input_check["benchmark_files"][path.name]
    assert expected["rows"] == count
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected["sha256"]

run_info = {
    "model": pruning["model"],
    "revision": pruning["revision"],
    "method": RUN,
    "calibration_seed": 44,
    "calibration_sha256": pruning["calibration_sha256"],
    "pruning_mask_sha256": pruning["mask_sha256"],
}
print(f"Verified {RUN}. Starting evaluation.", flush=True)

# WikiText-2
dense_wiki = read_json(BASE / "fp16_wikitext2_test.json")
wiki_path = DEST / "wikitext2_test.json"
wiki_spec = {
    **run_info,
    "dataset": "wikitext2_test",
    "dataset_sha256": input_check["benchmark_files"]["wikitext2_test.jsonl"]["sha256"],
    "window": WINDOW,
    "stride": STRIDE,
}

if wiki_path.exists():
    saved = read_json(wiki_path)
    assert saved["run_spec"] == wiki_spec
    wiki = saved["summary"]
    assert wiki["scored_tokens"] == 299_077 and wiki["windows"] == 292
    print("Using completed seed-44 WikiText-2 result.")
else:
    print("\nRunning WikiText-2...", flush=True)
    wiki = evaluate_wikitext(model, wiki_input_ids)
    wiki["configuration"] = RUN
    assert wiki["scored_tokens"] == dense_wiki["scored_tokens"] == 299_077
    assert wiki["windows"] == dense_wiki["windows"] == 292
    dense_ppl = dense_wiki["perplexity"]
    wiki["baseline_perplexity"] = dense_ppl
    wiki["perplexity_change"] = wiki["perplexity"] - dense_ppl
    wiki["perplexity_relative_change_percent"] = 100 * (
        wiki["perplexity"] / dense_ppl - 1
    )
    save_json(wiki_path, {"run_spec": wiki_spec, "summary": wiki})

print(f"WikiText-2 perplexity: {wiki['perplexity']:.4f} "
      f"({wiki['perplexity_relative_change_percent']:+.2f}% vs dense)")

# ARC-Easy, ARC-Challenge and HellaSwag
for task, (dataset_key, count) in tasks.items():
    result = evaluate_pruned_mc(task, dataset_key, count)
    print(
        f"{task} complete | raw accuracy {100 * result['accuracy']:.2f}% | "
        f"character-normalized {100 * result['accuracy_char_normalized']:.2f}%",
        flush=True,
    )

print("\nALL FOUR SEED-44 BENCHMARKS COMPLETE — 80/128 PROJECT EVALUATIONS")

# Same question-level paired analysis used for seed 43.
paired_accuracy_analysis(BASE, RUN)

# Build a descriptive summary from the saved results for seeds 42, 43 and 44.
seeds = (42, 43, 44)
summary_rows = []

def add_summary_row(task_name, metric, unit, baseline, values):
    series = pd.Series(values, dtype=float)
    summary_rows.append({
        "task": task_name,
        "metric": metric,
        "unit": unit,
        "baseline": baseline,
        **{f"seed_{s}": v for s, v in zip(seeds, values, strict=True)},
        "seed_mean": series.mean(),
        "seed_sample_sd": series.std(ddof=1),
        "mean_change_from_dense": series.mean() - baseline,
    })

def load_three_summaries(dataset_key):
    summaries = []
    for seed in seeds:
        run = f"wanda_s20_seed{seed}"
        saved = read_json(BASE / run / f"{dataset_key}.json")
        assert saved["run_spec"]["method"] == run
        assert saved["run_spec"]["calibration_seed"] == seed
        summaries.append(saved["summary"])
    return summaries

wiki_runs = load_three_summaries("wikitext2_test")
add_summary_row(
    "WikiText-2", "perplexity", "PPL", dense_wiki["perplexity"],
    [r["perplexity"] for r in wiki_runs],
)

task_labels = {
    "arc_easy": "ARC-Easy",
    "arc_challenge": "ARC-Challenge",
    "hellaswag": "HellaSwag",
}
for task, (dataset_key, count) in tasks.items():
    dense = read_json(BASE / f"fp16_{dataset_key}.json")["summary"]
    runs = load_three_summaries(dataset_key)
    assert all(r["examples"] == count for r in runs)
    for metric in ("accuracy", "accuracy_char_normalized"):
        add_summary_row(
            task_labels[task], metric, "%", 100 * dense[metric],
            [100 * r[metric] for r in runs],
        )

table = pd.DataFrame(summary_rows)
summary_dir = BASE / "summaries"
summary_dir.mkdir(parents=True, exist_ok=True)
summary_path = summary_dir / "wanda_s20_three_seed_summary.csv"
table.to_csv(summary_path, index=False)

print("\n1.5B WANDA 20% — THREE-SEED SUMMARY")
print(table.round(4).to_string(index=False))
print(f"\nSaved: {summary_path}")


# %% Cell 17 — Qwen2.5-1.5B, sequential Wanda 30%, C4 seed 42

import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = Path("/kaggle/working/wanda_qwen_final")
MODEL_KEY = "qwen2_5_1_5b"
MODEL_ID = "Qwen/Qwen2.5-1.5B"
REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
BASE = ROOT / "results" / MODEL_KEY
DEVICE = torch.device("cuda:0")

# The verified pruning helper reads TARGET when it runs.
TARGET = 0.30
SEED = 42
RUN_ID = "wanda_s30_seed42"
EXPECTED_HASH = "3cd26f5c111319900449d36d7cdc5e0107b0642665dd3bd2c9c64ae93fc73254"

run_dir = BASE / RUN_ID
mask_dir = ROOT / "data" / "pruning_masks"
report_path = run_dir / "pruning_report.json"
mask_path = mask_dir / f"{MODEL_KEY}_{RUN_ID}.npz"

assert callable(globals().get("prune_wanda_for_ids")), "Cell 12's pruning helper is needed."
assert not report_path.exists(), f"This run already has a pruning report: {report_path}"

# Retrieve the exact calibration input used in the matched 20% run.
input_check = read_json(BASE / "evaluation_input_check.json")
data_dir = Path(input_check["evaluation_data_dir"])
seed_path = data_dir.parent / "calibration" / "c4_seed_42.json"
raw = seed_path.read_bytes()
matched_run = read_json(BASE / "wanda_s20_seed42" / "pruning_report.json")
assert hashlib.sha256(raw).hexdigest() == EXPECTED_HASH == matched_run["calibration_sha256"]

calibration_ids = torch.tensor(list(token_sequences(json.loads(raw))), dtype=torch.long)
assert tuple(calibration_ids.shape) == (128, 2048)
print("Verified the same C4 seed-42 input used for Wanda 20%.", flush=True)

# Release the previous pruned model and load the pinned dense checkpoint.
helper_env.pop("model", None)
for variable in ("model", "blocks", "weight"):
    globals().pop(variable, None)
gc.collect()
torch.cuda.empty_cache()

print("Loading original dense Qwen2.5-1.5B...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
).eval()
blocks = model.model.layers
helper_env["model"] = model

scope = read_json(ROOT / "configs" / f"{MODEL_KEY}_pruning_scope.json")
assert len(blocks) == 28 and len(scope["layers"]) == 196
assert 0 <= calibration_ids.min().item()
assert calibration_ids.max().item() < model.get_input_embeddings().num_embeddings

expected_by_layer = {}
for entry in scope["layers"]:
    weight = model.get_submodule(entry["name"]).weight
    assert list(weight.shape) == entry["shape"]
    zeros = weight.numel() - torch.count_nonzero(weight).item()
    assert zeros == entry["initial_zeros"], f"Dense check failed: {entry['name']}"
    rows, cols = entry["shape"]
    expected_by_layer[entry["name"]] = rows * math.floor(TARGET * cols)
del weight

expected_selected = sum(expected_by_layer.values())
eligible = scope["eligible_weights"]
print(f"Dense starting weights verified across 196 layers.")
print(f"Expected selected weights: {expected_selected:,} "
      f"({100 * expected_selected / eligible:.6f}% of eligible weights)", flush=True)

run_dir.mkdir(parents=True, exist_ok=True)
mask_dir.mkdir(parents=True, exist_ok=True)
model._compression_run_id = RUN_ID + "_in_progress"
torch.cuda.synchronize(DEVICE)
torch.cuda.reset_peak_memory_stats(DEVICE)
started = time.perf_counter()

with torch.inference_mode():
    packed, layer_info, selected, actual_zeros = prune_wanda_for_ids(calibration_ids)

torch.cuda.synchronize(DEVICE)
elapsed = time.perf_counter() - started
peak_gib = torch.cuda.max_memory_allocated(DEVICE) / 2**30

assert {layer["name"]: layer["selected"] for layer in layer_info} == expected_by_layer
assert selected == expected_selected
assert selected <= actual_zeros <= selected + scope["initial_eligible_zeros"]

temporary = mask_path.with_suffix(".npz.tmp")
with temporary.open("wb") as f:
    np.savez_compressed(f, **packed)
with np.load(temporary, allow_pickle=False) as saved:
    assert set(saved.files) == set(packed)
    for name, mask in packed.items():
        assert np.array_equal(saved[name], mask), f"Saved mask mismatch: {name}"
temporary.replace(mask_path)
del packed

report = {
    "status": "completed",
    "run_id": RUN_ID,
    "model": MODEL_ID,
    "revision": REVISION,
    "method": "sequential row-wise Wanda",
    "calibration_seed": SEED,
    "calibration_sha256": EXPECTED_HASH,
    "calibration_shape": list(calibration_ids.shape),
    "requested_eligible_sparsity": TARGET,
    "eligible_weights": eligible,
    "selected_weights": selected,
    "selected_mask_fraction": selected / eligible,
    "actual_eligible_sparsity": actual_zeros / eligible,
    "pruning_seconds_excluding_mask_save": elapsed,
    "peak_allocated_GiB": peak_gib,
    "mask_sha256": hashlib.sha256(mask_path.read_bytes()).hexdigest(),
    "mask_format": "per-layer uint8 arrays, packed along input columns, little bit order",
    "layers": layer_info,
}
save_json(report_path, report)
model._compression_run_id = RUN_ID

print("\nWANDA 1.5B — 30%, SEED 42 READY FOR EVALUATION")
print(f"Selected eligible sparsity: {100 * selected / eligible:.6f}%")
print(f"Actual eligible sparsity: {100 * actual_zeros / eligible:.6f}%")
print(f"Pruning time: {elapsed / 60:.2f} min")
print(f"Peak allocated GPU memory: {peak_gib:.3f} GiB")
print(f"Report: {report_path}")
print(f"Masks: {mask_path}")


# %% Cell 18 — Qwen2.5-1.5B, Wanda 30%, seed 42, all four benchmarks

import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path("/kaggle/working/wanda_qwen_final")
BASE = ROOT / "results" / "qwen2_5_1_5b"
RUN = "wanda_s30_seed42"
DEST = BASE / RUN
matched_dir = BASE / "wanda_s20_seed42"

assert getattr(model, "_compression_run_id", None) == RUN, (
    "Expected the 30%, seed-42 model loaded by Cell 17."
)
assert helper_env["model"] is model and helper_env["tokenizer"] is tokenizer
assert (WINDOW, STRIDE) == (2048, 1024)
assert tuple(wiki_input_ids.shape) == (1, 299_078)
model.eval()

pruning = read_json(DEST / "pruning_report.json")
matched = read_json(matched_dir / "pruning_report.json")
assert pruning["status"] == "completed" and pruning["run_id"] == RUN
assert pruning["requested_eligible_sparsity"] == 0.30
assert pruning["selected_weights"] == 392_577_024
assert pruning["calibration_seed"] == matched["calibration_seed"] == 42
assert pruning["calibration_sha256"] == matched["calibration_sha256"]
assert pruning["revision"] == matched["revision"]

mask_path = ROOT / "data" / "pruning_masks" / f"qwen2_5_1_5b_{RUN}.npz"
assert hashlib.sha256(mask_path.read_bytes()).hexdigest() == pruning["mask_sha256"]

# Set the paths and run metadata used by the existing multiple-choice scorer.
input_check = read_json(BASE / "evaluation_input_check.json")
data_dir = Path(input_check["evaluation_data_dir"])
tasks = {
    "arc_easy": ("arc_easy_test", 2376),
    "arc_challenge": ("arc_challenge_test", 1172),
    "hellaswag": ("hellaswag_validation_2000", 2000),
}
for dataset_key, count in tasks.values():
    path = data_dir / f"{dataset_key}.jsonl"
    expected = input_check["benchmark_files"][path.name]
    assert expected["rows"] == count
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected["sha256"]

run_info = {
    "model": pruning["model"],
    "revision": pruning["revision"],
    "method": RUN,
    "calibration_seed": 42,
    "calibration_sha256": pruning["calibration_sha256"],
    "pruning_mask_sha256": pruning["mask_sha256"],
}
print(f"Verified {RUN} and matched seed-42 calibration input.", flush=True)

# WikiText-2
dense_wiki = read_json(BASE / "fp16_wikitext2_test.json")
wiki_path = DEST / "wikitext2_test.json"
wiki_spec = {
    **run_info,
    "dataset": "wikitext2_test",
    "dataset_sha256": input_check["benchmark_files"]["wikitext2_test.jsonl"]["sha256"],
    "window": WINDOW,
    "stride": STRIDE,
}

if wiki_path.exists():
    saved = read_json(wiki_path)
    assert saved["run_spec"] == wiki_spec
    wiki = saved["summary"]
    assert wiki["scored_tokens"] == 299_077 and wiki["windows"] == 292
    print("Using completed WikiText-2 result.")
else:
    print("\nRunning WikiText-2...", flush=True)
    wiki = evaluate_wikitext(model, wiki_input_ids)
    wiki["configuration"] = RUN
    assert wiki["scored_tokens"] == dense_wiki["scored_tokens"] == 299_077
    assert wiki["windows"] == dense_wiki["windows"] == 292
    dense_ppl = dense_wiki["perplexity"]
    wiki["baseline_perplexity"] = dense_ppl
    wiki["perplexity_change"] = wiki["perplexity"] - dense_ppl
    wiki["perplexity_relative_change_percent"] = 100 * (
        wiki["perplexity"] / dense_ppl - 1
    )
    save_json(wiki_path, {"run_spec": wiki_spec, "summary": wiki})

print(f"WikiText-2 perplexity: {wiki['perplexity']:.4f} "
      f"({wiki['perplexity_relative_change_percent']:+.2f}% vs dense)",
      flush=True)

# ARC-Easy, ARC-Challenge and HellaSwag
for task, (dataset_key, count) in tasks.items():
    result = evaluate_pruned_mc(task, dataset_key, count)
    print(
        f"{task} complete | raw {100 * result['accuracy']:.2f}% | "
        f"character-normalized {100 * result['accuracy_char_normalized']:.2f}%",
        flush=True,
    )

print("\nALL FOUR BENCHMARKS COMPLETE — 84/128 PROJECT EVALUATIONS")

# Question-level paired intervals for 30% vs dense.
paired_accuracy_analysis(BASE, RUN)

# Descriptive comparison of the two sparsity levels using the same seed.
wiki20 = read_json(matched_dir / "wikitext2_test.json")["summary"]
comparison = [{
    "benchmark": "WikiText-2",
    "metric": "perplexity",
    "dense": dense_wiki["perplexity"],
    "wanda20": wiki20["perplexity"],
    "wanda30": wiki["perplexity"],
    "change_30_minus_20": wiki["perplexity"] - wiki20["perplexity"],
    "change_unit": "PPL",
}]

for task, (dataset_key, _) in tasks.items():
    dense = read_json(BASE / f"fp16_{dataset_key}.json")["summary"]
    s20 = read_json(matched_dir / f"{dataset_key}.json")["summary"]
    s30 = read_json(DEST / f"{dataset_key}.json")["summary"]
    for metric in ("accuracy", "accuracy_char_normalized"):
        comparison.append({
            "benchmark": task,
            "metric": metric,
            "dense": 100 * dense[metric],
            "wanda20": 100 * s20[metric],
            "wanda30": 100 * s30[metric],
            "change_30_minus_20": 100 * (s30[metric] - s20[metric]),
            "change_unit": "percentage points",
        })

table = pd.DataFrame(comparison)
summary_dir = BASE / "summaries"
summary_dir.mkdir(parents=True, exist_ok=True)
comparison_path = summary_dir / "wanda_s20_vs_s30_seed42.csv"
table.to_csv(comparison_path, index=False)

print("\nDENSE VS WANDA 20% VS WANDA 30% — SEED 42")
print(table.round(4).to_string(index=False))
print(f"\nSaved: {comparison_path}")


# %% Cell 19 — Qwen2.5-1.5B, sequential Wanda 30%, C4 seed 43

import gc
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = Path("/kaggle/working/wanda_qwen_final")
MODEL_KEY = "qwen2_5_1_5b"
BASE = ROOT / "results" / MODEL_KEY
DEVICE = torch.device("cuda:0")

# The pruning helper reads TARGET, model, and blocks from the notebook.
TARGET = 0.30
SEED = 43
RUN_ID = "wanda_s30_seed43"
run_dir = BASE / RUN_ID
report_path = run_dir / "pruning_report.json"
mask_dir = ROOT / "data" / "pruning_masks"
mask_path = mask_dir / f"{MODEL_KEY}_{RUN_ID}.npz"

assert callable(globals().get("prune_wanda_for_ids")), "Run in the current session."
assert not report_path.exists(), f"This run already has a pruning report: {report_path}"

scope = read_json(ROOT / "configs" / f"{MODEL_KEY}_pruning_scope.json")
same_seed = read_json(BASE / "wanda_s20_seed43" / "pruning_report.json")
same_sparsity = read_json(BASE / "wanda_s30_seed42" / "pruning_report.json")

assert same_seed["calibration_seed"] == SEED
assert same_sparsity["requested_eligible_sparsity"] == TARGET
assert scope["revision"] == same_seed["revision"] == same_sparsity["revision"]
assert scope["model"] == "Qwen/Qwen2.5-1.5B"

input_check = read_json(BASE / "evaluation_input_check.json")
data_dir = Path(input_check["evaluation_data_dir"])
seed_file = data_dir.parent / "calibration" / "c4_seed_43.json"
raw = seed_file.read_bytes()
calibration_hash = hashlib.sha256(raw).hexdigest()
assert calibration_hash == same_seed["calibration_sha256"] == (
    "24b65876bab5097afa8708ec0fb47261d603c08a059dec3c8c89f5b0c57e3f9f"
)
calibration_ids = torch.tensor(list(token_sequences(json.loads(raw))), dtype=torch.long)
assert tuple(calibration_ids.shape) == (128, 2048)
print("Verified the same C4 sample used for Wanda 20%, seed 43.", flush=True)

# Release the previous model before loading the dense checkpoint.
helper_env.pop("model", None)
for variable in ("model", "blocks", "weight"):
    globals().pop(variable, None)
gc.collect()
torch.cuda.empty_cache()

print("Loading original dense Qwen2.5-1.5B...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    scope["model"],
    revision=scope["revision"],
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
).eval()
blocks = model.model.layers
helper_env["model"] = model

assert len(blocks) == 28 and len(scope["layers"]) == 196
assert 0 <= calibration_ids.min().item()
assert calibration_ids.max().item() < model.get_input_embeddings().num_embeddings

for entry in scope["layers"]:
    weight = model.get_submodule(entry["name"]).weight
    assert list(weight.shape) == entry["shape"]
    zeros = weight.numel() - torch.count_nonzero(weight).item()
    assert zeros == entry["initial_zeros"], f"Dense check failed: {entry['name']}"
del weight
print("Dense starting weights verified across all 196 eligible layers.", flush=True)

run_dir.mkdir(parents=True, exist_ok=True)
mask_dir.mkdir(parents=True, exist_ok=True)
model._compression_run_id = RUN_ID + "_in_progress"
torch.cuda.synchronize(DEVICE)
torch.cuda.reset_peak_memory_stats(DEVICE)
started = time.perf_counter()

with torch.inference_mode():
    packed, layer_info, selected, actual_zeros = prune_wanda_for_ids(calibration_ids)

torch.cuda.synchronize(DEVICE)
elapsed = time.perf_counter() - started
peak_gib = torch.cuda.max_memory_allocated(DEVICE) / 2**30
eligible = scope["eligible_weights"]

expected_counts = {r["name"]: r["selected"] for r in same_sparsity["layers"]}
observed_counts = {r["name"]: r["selected"] for r in layer_info}
assert observed_counts == expected_counts
assert selected == same_sparsity["selected_weights"] == 392_577_024
assert selected <= actual_zeros <= selected + scope["initial_eligible_zeros"]

temporary = mask_path.with_suffix(".npz.tmp")
with temporary.open("wb") as f:
    np.savez_compressed(f, **packed)
with np.load(temporary, allow_pickle=False) as saved:
    assert set(saved.files) == set(packed)
    for name, mask in packed.items():
        assert np.array_equal(saved[name], mask), f"Saved mask mismatch: {name}"
temporary.replace(mask_path)
del packed

report = {
    "status": "completed",
    "run_id": RUN_ID,
    "model": scope["model"],
    "revision": scope["revision"],
    "method": "sequential row-wise Wanda",
    "calibration_seed": SEED,
    "calibration_sha256": calibration_hash,
    "calibration_shape": list(calibration_ids.shape),
    "requested_eligible_sparsity": TARGET,
    "eligible_weights": eligible,
    "selected_weights": selected,
    "selected_mask_fraction": selected / eligible,
    "actual_eligible_sparsity": actual_zeros / eligible,
    "pruning_seconds_excluding_mask_save": elapsed,
    "peak_allocated_GiB": peak_gib,
    "mask_sha256": hashlib.sha256(mask_path.read_bytes()).hexdigest(),
    "mask_format": same_sparsity["mask_format"],
    "layers": layer_info,
}
save_json(report_path, report)
model._compression_run_id = RUN_ID

print("\nWANDA 1.5B — 30%, SEED 43 READY FOR EVALUATION")
print(f"Selected eligible weights: {selected:,} ({100 * selected / eligible:.6f}%)")
print(f"Actual eligible sparsity: {100 * actual_zeros / eligible:.6f}%")
print(f"Pruning time: {elapsed / 60:.2f} min")
print(f"Peak allocated GPU memory: {peak_gib:.3f} GiB")
print(f"Report: {report_path}")
print(f"Masks: {mask_path}")


# %% Cell 20 — Qwen2.5-1.5B, Wanda 30%, seed 43, all four benchmarks

import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path("/kaggle/working/wanda_qwen_final")
BASE = ROOT / "results" / "qwen2_5_1_5b"
RUN = "wanda_s30_seed43"
DEST = BASE / RUN
matched_dir = BASE / "wanda_s20_seed43"

assert getattr(model, "_compression_run_id", None) == RUN, (
    "Expected the 30%, seed-43 model loaded by Cell 19."
)
assert helper_env["model"] is model and helper_env["tokenizer"] is tokenizer
assert (WINDOW, STRIDE) == (2048, 1024)
assert tuple(wiki_input_ids.shape) == (1, 299_078)
model.eval()

pruning = read_json(DEST / "pruning_report.json")
matched = read_json(matched_dir / "pruning_report.json")
assert pruning["status"] == "completed" and pruning["run_id"] == RUN
assert pruning["requested_eligible_sparsity"] == 0.30
assert pruning["selected_weights"] == 392_577_024
assert pruning["calibration_seed"] == matched["calibration_seed"] == 43
assert pruning["calibration_sha256"] == matched["calibration_sha256"]
assert pruning["revision"] == matched["revision"]

mask_path = ROOT / "data" / "pruning_masks" / f"qwen2_5_1_5b_{RUN}.npz"
assert hashlib.sha256(mask_path.read_bytes()).hexdigest() == pruning["mask_sha256"]

# The existing multiple-choice scorer reads data_dir, DEST, and run_info.
input_check = read_json(BASE / "evaluation_input_check.json")
data_dir = Path(input_check["evaluation_data_dir"])
tasks = {
    "arc_easy": ("arc_easy_test", 2376),
    "arc_challenge": ("arc_challenge_test", 1172),
    "hellaswag": ("hellaswag_validation_2000", 2000),
}
for dataset_key, count in tasks.values():
    path = data_dir / f"{dataset_key}.jsonl"
    expected = input_check["benchmark_files"][path.name]
    assert expected["rows"] == count
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected["sha256"]

run_info = {
    "model": pruning["model"],
    "revision": pruning["revision"],
    "method": RUN,
    "calibration_seed": 43,
    "calibration_sha256": pruning["calibration_sha256"],
    "pruning_mask_sha256": pruning["mask_sha256"],
}
print(f"Verified {RUN} and matched seed-43 calibration input.", flush=True)

# WikiText-2
dense_wiki = read_json(BASE / "fp16_wikitext2_test.json")
wiki_path = DEST / "wikitext2_test.json"
wiki_spec = {
    **run_info,
    "dataset": "wikitext2_test",
    "dataset_sha256": input_check["benchmark_files"]["wikitext2_test.jsonl"]["sha256"],
    "window": WINDOW,
    "stride": STRIDE,
}

if wiki_path.exists():
    saved = read_json(wiki_path)
    assert saved["run_spec"] == wiki_spec
    wiki = saved["summary"]
    assert wiki["scored_tokens"] == 299_077 and wiki["windows"] == 292
    print("Using completed WikiText-2 result.")
else:
    print("\nRunning WikiText-2...", flush=True)
    wiki = evaluate_wikitext(model, wiki_input_ids)
    wiki["configuration"] = RUN
    assert wiki["scored_tokens"] == dense_wiki["scored_tokens"] == 299_077
    assert wiki["windows"] == dense_wiki["windows"] == 292
    dense_ppl = dense_wiki["perplexity"]
    wiki["baseline_perplexity"] = dense_ppl
    wiki["perplexity_change"] = wiki["perplexity"] - dense_ppl
    wiki["perplexity_relative_change_percent"] = 100 * (
        wiki["perplexity"] / dense_ppl - 1
    )
    save_json(wiki_path, {"run_spec": wiki_spec, "summary": wiki})

print(f"WikiText-2 perplexity: {wiki['perplexity']:.4f} "
      f"({wiki['perplexity_relative_change_percent']:+.2f}% vs dense)",
      flush=True)

# ARC-Easy, ARC-Challenge and HellaSwag
for task, (dataset_key, count) in tasks.items():
    result = evaluate_pruned_mc(task, dataset_key, count)
    print(
        f"{task} complete | raw {100 * result['accuracy']:.2f}% | "
        f"character-normalized {100 * result['accuracy_char_normalized']:.2f}%",
        flush=True,
    )

print("\nALL FOUR BENCHMARKS COMPLETE — 88/128 PROJECT EVALUATIONS")

# Paired question-level analysis: 30% pruning against dense.
paired_accuracy_analysis(BASE, RUN)

# Descriptive comparison: 20% and 30% with the same calibration seed.
wiki20 = read_json(matched_dir / "wikitext2_test.json")["summary"]
comparison = [{
    "benchmark": "WikiText-2",
    "metric": "perplexity",
    "dense": dense_wiki["perplexity"],
    "wanda20": wiki20["perplexity"],
    "wanda30": wiki["perplexity"],
    "change_30_minus_20": wiki["perplexity"] - wiki20["perplexity"],
    "change_unit": "PPL",
}]

for task, (dataset_key, _) in tasks.items():
    dense = read_json(BASE / f"fp16_{dataset_key}.json")["summary"]
    s20 = read_json(matched_dir / f"{dataset_key}.json")["summary"]
    s30 = read_json(DEST / f"{dataset_key}.json")["summary"]
    for metric in ("accuracy", "accuracy_char_normalized"):
        comparison.append({
            "benchmark": task,
            "metric": metric,
            "dense": 100 * dense[metric],
            "wanda20": 100 * s20[metric],
            "wanda30": 100 * s30[metric],
            "change_30_minus_20": 100 * (s30[metric] - s20[metric]),
            "change_unit": "percentage points",
        })

table = pd.DataFrame(comparison)
summary_dir = BASE / "summaries"
summary_dir.mkdir(parents=True, exist_ok=True)
comparison_path = summary_dir / "wanda_s20_vs_s30_seed43.csv"
table.to_csv(comparison_path, index=False)

print("\nDENSE VS WANDA 20% VS WANDA 30% — SEED 43")
print(table.round(4).to_string(index=False))
print(f"\nSaved: {comparison_path}")


# %% Cell 21 — Qwen2.5-1.5B, sequential Wanda 30%, C4 seed 44

import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = Path("/kaggle/working/wanda_qwen_final")
MODEL_KEY = "qwen2_5_1_5b"
BASE = ROOT / "results" / MODEL_KEY
DEVICE = torch.device("cuda:0")

# The existing Wanda helper reads TARGET, model, and blocks at call time.
TARGET = 0.30
SEED = 44
RUN_ID = "wanda_s30_seed44"
run_dir = BASE / RUN_ID
mask_dir = ROOT / "data" / "pruning_masks"
report_path = run_dir / "pruning_report.json"
mask_path = mask_dir / f"{MODEL_KEY}_{RUN_ID}.npz"

assert callable(globals().get("prune_wanda_for_ids")), "Use the current notebook session."
assert not report_path.exists(), f"A pruning report already exists: {report_path}"

scope = read_json(ROOT / "configs" / f"{MODEL_KEY}_pruning_scope.json")
same_seed = read_json(BASE / "wanda_s20_seed44" / "pruning_report.json")
same_sparsity = read_json(BASE / "wanda_s30_seed42" / "pruning_report.json")

assert same_seed["calibration_seed"] == SEED
assert same_sparsity["requested_eligible_sparsity"] == TARGET
assert scope["revision"] == same_seed["revision"] == same_sparsity["revision"]
assert scope["model"] == "Qwen/Qwen2.5-1.5B"

input_check = read_json(BASE / "evaluation_input_check.json")
data_dir = Path(input_check["evaluation_data_dir"])
seed_file = data_dir.parent / "calibration" / "c4_seed_44.json"
raw = seed_file.read_bytes()
calibration_hash = hashlib.sha256(raw).hexdigest()
assert calibration_hash == same_seed["calibration_sha256"] == (
    "9d7d578c15df1ebb046b05114702ab696c292c8dabc39169125db75955faa778"
)

calibration_ids = torch.tensor(list(token_sequences(json.loads(raw))), dtype=torch.long)
assert tuple(calibration_ids.shape) == (128, 2048)
print("Verified the same C4 sample used for Wanda 20%, seed 44.", flush=True)

# Load the original checkpoint so the new mask is applied to dense weights.
helper_env.pop("model", None)
for variable in ("model", "blocks", "weight"):
    globals().pop(variable, None)
gc.collect()
torch.cuda.empty_cache()

print("Loading original dense Qwen2.5-1.5B...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    scope["model"],
    revision=scope["revision"],
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
).eval()
blocks = model.model.layers
helper_env["model"] = model

assert len(blocks) == 28 and len(scope["layers"]) == 196
assert calibration_ids.min().item() >= 0
assert calibration_ids.max().item() < model.get_input_embeddings().num_embeddings

for entry in scope["layers"]:
    weight = model.get_submodule(entry["name"]).weight
    assert list(weight.shape) == entry["shape"]
    zeros = weight.numel() - torch.count_nonzero(weight).item()
    assert zeros == entry["initial_zeros"], f"Dense check failed: {entry['name']}"
del weight
print("Dense starting weights verified across all 196 eligible layers.", flush=True)

run_dir.mkdir(parents=True, exist_ok=True)
mask_dir.mkdir(parents=True, exist_ok=True)
model._compression_run_id = RUN_ID + "_in_progress"
torch.cuda.synchronize(DEVICE)
torch.cuda.reset_peak_memory_stats(DEVICE)
started = time.perf_counter()

with torch.inference_mode():
    packed, layer_info, selected, actual_zeros = prune_wanda_for_ids(calibration_ids)

torch.cuda.synchronize(DEVICE)
elapsed = time.perf_counter() - started
peak_gib = torch.cuda.max_memory_allocated(DEVICE) / 2**30
eligible = scope["eligible_weights"]

expected_counts = {r["name"]: r["selected"] for r in same_sparsity["layers"]}
observed_counts = {r["name"]: r["selected"] for r in layer_info}
assert observed_counts == expected_counts
assert selected == same_sparsity["selected_weights"] == 392_577_024
assert selected <= actual_zeros <= selected + scope["initial_eligible_zeros"]

temporary = mask_path.with_suffix(".npz.tmp")
with temporary.open("wb") as f:
    np.savez_compressed(f, **packed)
with np.load(temporary, allow_pickle=False) as saved:
    assert set(saved.files) == set(packed)
    for name, mask in packed.items():
        assert np.array_equal(saved[name], mask), f"Saved mask mismatch: {name}"
temporary.replace(mask_path)
del packed

report = {
    "status": "completed",
    "run_id": RUN_ID,
    "model": scope["model"],
    "revision": scope["revision"],
    "method": "sequential row-wise Wanda",
    "calibration_seed": SEED,
    "calibration_sha256": calibration_hash,
    "calibration_shape": list(calibration_ids.shape),
    "requested_eligible_sparsity": TARGET,
    "eligible_weights": eligible,
    "selected_weights": selected,
    "selected_mask_fraction": selected / eligible,
    "actual_eligible_sparsity": actual_zeros / eligible,
    "pruning_seconds_excluding_mask_save": elapsed,
    "peak_allocated_GiB": peak_gib,
    "mask_sha256": hashlib.sha256(mask_path.read_bytes()).hexdigest(),
    "mask_format": same_sparsity["mask_format"],
    "layers": layer_info,
}
save_json(report_path, report)
model._compression_run_id = RUN_ID

print("\nWANDA 1.5B — 30%, SEED 44 READY FOR EVALUATION")
print(f"Selected eligible weights: {selected:,} ({100 * selected / eligible:.6f}%)")
print(f"Actual eligible sparsity: {100 * actual_zeros / eligible:.6f}%")
print(f"Pruning time: {elapsed / 60:.2f} min")
print(f"Peak allocated GPU memory: {peak_gib:.3f} GiB")
print(f"Report: {report_path}")
print(f"Masks: {mask_path}")


# %% Cell 22 — Qwen2.5-1.5B, Wanda 30%, seed 44 and three-seed comparison

import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path("/kaggle/working/wanda_qwen_final")
BASE = ROOT / "results" / "qwen2_5_1_5b"
RUN = "wanda_s30_seed44"
DEST = BASE / RUN

assert getattr(model, "_compression_run_id", None) == RUN, (
    "Expected the 30%, seed-44 model loaded by Cell 21."
)
assert helper_env["model"] is model and helper_env["tokenizer"] is tokenizer
assert (WINDOW, STRIDE) == (2048, 1024)
assert tuple(wiki_input_ids.shape) == (1, 299_078)
model.eval()

pruning = read_json(DEST / "pruning_report.json")
matched = read_json(BASE / "wanda_s20_seed44" / "pruning_report.json")
assert pruning["status"] == "completed" and pruning["run_id"] == RUN
assert pruning["requested_eligible_sparsity"] == 0.30
assert pruning["selected_weights"] == 392_577_024
assert pruning["calibration_seed"] == matched["calibration_seed"] == 44
assert pruning["calibration_sha256"] == matched["calibration_sha256"]
assert pruning["revision"] == matched["revision"]

mask_path = ROOT / "data" / "pruning_masks" / f"qwen2_5_1_5b_{RUN}.npz"
assert hashlib.sha256(mask_path.read_bytes()).hexdigest() == pruning["mask_sha256"]

# Set the globals used by the existing multiple-choice evaluator.
input_check = read_json(BASE / "evaluation_input_check.json")
data_dir = Path(input_check["evaluation_data_dir"])
tasks = {
    "arc_easy": ("arc_easy_test", 2376),
    "arc_challenge": ("arc_challenge_test", 1172),
    "hellaswag": ("hellaswag_validation_2000", 2000),
}
for dataset_key, count in tasks.values():
    path = data_dir / f"{dataset_key}.jsonl"
    expected = input_check["benchmark_files"][path.name]
    assert expected["rows"] == count
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected["sha256"]

run_info = {
    "model": pruning["model"],
    "revision": pruning["revision"],
    "method": RUN,
    "calibration_seed": 44,
    "calibration_sha256": pruning["calibration_sha256"],
    "pruning_mask_sha256": pruning["mask_sha256"],
}
print(f"Verified {RUN} and matched seed-44 calibration input.", flush=True)

# 1. WikiText-2
dense_wiki = read_json(BASE / "fp16_wikitext2_test.json")
wiki_path = DEST / "wikitext2_test.json"
wiki_spec = {
    **run_info,
    "dataset": "wikitext2_test",
    "dataset_sha256": input_check["benchmark_files"]["wikitext2_test.jsonl"]["sha256"],
    "window": WINDOW,
    "stride": STRIDE,
}

if wiki_path.exists():
    saved = read_json(wiki_path)
    assert saved["run_spec"] == wiki_spec
    wiki = saved["summary"]
    assert wiki["scored_tokens"] == 299_077 and wiki["windows"] == 292
    print("Using completed seed-44 WikiText-2 result.")
else:
    print("\nRunning WikiText-2...", flush=True)
    wiki = evaluate_wikitext(model, wiki_input_ids)
    wiki["configuration"] = RUN
    assert wiki["scored_tokens"] == dense_wiki["scored_tokens"] == 299_077
    assert wiki["windows"] == dense_wiki["windows"] == 292
    dense_ppl = dense_wiki["perplexity"]
    wiki["baseline_perplexity"] = dense_ppl
    wiki["perplexity_change"] = wiki["perplexity"] - dense_ppl
    wiki["perplexity_relative_change_percent"] = 100 * (
        wiki["perplexity"] / dense_ppl - 1
    )
    save_json(wiki_path, {"run_spec": wiki_spec, "summary": wiki})

print(f"WikiText-2 perplexity: {wiki['perplexity']:.4f} "
      f"({wiki['perplexity_relative_change_percent']:+.2f}% vs dense)",
      flush=True)

# 2–4. ARC-Easy, ARC-Challenge and HellaSwag
for task, (dataset_key, count) in tasks.items():
    result = evaluate_pruned_mc(task, dataset_key, count)
    print(
        f"{task} complete | raw {100 * result['accuracy']:.2f}% | "
        f"character-normalized {100 * result['accuracy_char_normalized']:.2f}%",
        flush=True,
    )

print("\nALL FOUR BENCHMARKS COMPLETE — 92/128 PROJECT EVALUATIONS")

# Paired intervals compare the 30% model against dense on the same questions.
paired_accuracy_analysis(BASE, RUN)

# Build the cross-sparsity comparison from the saved full-precision results.
seeds = (42, 43, 44)
benchmarks = [
    ("WikiText-2", "wikitext2_test", ("perplexity",)),
    ("ARC-Easy", "arc_easy_test", ("accuracy", "accuracy_char_normalized")),
    ("ARC-Challenge", "arc_challenge_test", ("accuracy", "accuracy_char_normalized")),
    ("HellaSwag", "hellaswag_validation_2000", ("accuracy", "accuracy_char_normalized")),
]
rows = []

for label, dataset, metrics in benchmarks:
    dense_file = read_json(BASE / f"fp16_{dataset}.json")
    dense = dense_file if dataset == "wikitext2_test" else dense_file["summary"]

    summaries = {}
    for seed in seeds:
        for level in (20, 30):
            run = f"wanda_s{level}_seed{seed}"
            saved = read_json(BASE / run / f"{dataset}.json")
            spec = saved["run_spec"]
            assert spec["method"] == run and spec["calibration_seed"] == seed
            assert spec["revision"] == pruning["revision"]
            summaries[level, seed] = saved

        spec20 = summaries[20, seed]["run_spec"]
        spec30 = summaries[30, seed]["run_spec"]
        for key in ("calibration_sha256", "dataset_sha256"):
            assert spec20[key] == spec30[key], (dataset, seed, key)

    for metric in metrics:
        scale = 1 if metric == "perplexity" else 100
        baseline = scale * dense[metric]
        row = {
            "task": label,
            "metric": metric,
            "unit": "PPL" if metric == "perplexity" else "%",
            "dense": baseline,
        }

        for level in (20, 30):
            values = [
                scale * summaries[level, seed]["summary"][metric] for seed in seeds
            ]
            series = pd.Series(values, dtype=float)
            for seed, value in zip(seeds, values, strict=True):
                row[f"wanda{level}_seed{seed}"] = value
            row[f"wanda{level}_mean"] = series.mean()
            row[f"wanda{level}_seed_sd"] = series.std(ddof=1)

        row["change_30_minus_dense"] = row["wanda30_mean"] - baseline
        row["change_30_minus_20"] = row["wanda30_mean"] - row["wanda20_mean"]
        rows.append(row)

table = pd.DataFrame(rows)
summary_dir = BASE / "summaries"
summary_dir.mkdir(parents=True, exist_ok=True)
comparison_path = summary_dir / "wanda_s20_vs_s30_three_seed_comparison.csv"
table.to_csv(comparison_path, index=False)

display_cols = [
    "task", "metric", "dense", "wanda20_mean", "wanda30_mean",
    "wanda30_seed_sd", "change_30_minus_dense", "change_30_minus_20",
]
print("\nQWEN2.5-1.5B — DENSE VS WANDA 20% VS WANDA 30%")
print(table[display_cols].round(4).to_string(index=False))

ppl = table.loc[table["metric"] == "perplexity"].iloc[0]
relative_change = 100 * (ppl["wanda30_mean"] / ppl["dense"] - 1)
print(f"\n30% mean WikiText-2 perplexity increase vs dense: {relative_change:.2f}%")
print(f"Saved comparison, including individual seed scores: {comparison_path}")


# %% Backup at 92/128 — no GPU work or benchmark runs
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from IPython.display import FileLink, display
import os

root = Path("/kaggle/working/wanda_qwen_final")
base = root / "results" / "qwen2_5_1_5b"
tasks = ["wikitext2_test", "arc_easy_test", "arc_challenge_test",
         "hellaswag_validation_2000"]

expected = [base / f"fp16_{task}.json" for task in tasks]
for level in (20, 30):
    for seed in (42, 43, 44):
        expected.extend(base / f"wanda_s{level}_seed{seed}" / f"{task}.json"
                        for task in tasks)

missing = [str(p) for p in expected if not p.is_file()]
assert not missing, f"Missing evaluation files: {missing}"
assert len(expected) == 28

stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
archive = root.parent / f"qwen15b_progress_92of128_{stamp}.zip"
files = sorted(p for p in root.rglob("*")
               if p.is_file() and "__pycache__" not in p.parts
               and p.suffix not in {".pyc", ".tmp"})

with ZipFile(archive, "x", ZIP_DEFLATED, compresslevel=1) as z:
    for p in files:
        z.write(p, p.relative_to(root))

with ZipFile(archive) as z:
    assert z.testzip() is None, "ZIP integrity check failed."
    names = set(z.namelist())
    assert all(p.relative_to(root).as_posix() in names for p in expected)

print(f"BACKUP VERIFIED — all 28 completed 1.5B evaluations included.")
print(f"{len(files)} project files | {archive.stat().st_size / 2**20:.1f} MiB")
print(archive)
os.chdir(archive.parent)
display(FileLink(archive.name))


# %% Resume at 92/128 — restore and verify the Qwen2.5-1.5B checkpoint

import hashlib
import json
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, is_zipfile

INPUT = Path("/kaggle/input")
ROOT = Path("/kaggle/working/wanda_qwen_final")
MODEL_KEY = "qwen2_5_1_5b"
RESULTS = Path("results") / MODEL_KEY
MARKER = RESULTS / "summaries" / "wanda_s20_vs_s30_three_seed_comparison.csv"
TASKS = {
    "wikitext2_test": 299_077,
    "arc_easy_test": 2_376,
    "arc_challenge_test": 1_172,
    "hellaswag_validation_2000": 2_000,
}

def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def include_file(rel):
    return (
        not rel.is_absolute()
        and ".." not in rel.parts
        and "__pycache__" not in rel.parts
        and rel.suffix not in {".pyc", ".tmp"}
    )

def restore_1p5b():
    # The 1.5B comparison table distinguishes this checkpoint from older backups.
    markers = sorted(
        p for p in INPUT.rglob(MARKER.name)
        if p.parts[-len(MARKER.parts):] == MARKER.parts
    )
    with ExitStack() as stack:
        if markers:
            if len(markers) > 1:
                raise RuntimeError(f"Multiple matching extracted checkpoints: {markers}")
            source = markers[0].parents[len(MARKER.parts) - 1]
            members = {
                p.relative_to(source): p for p in source.rglob("*")
                if p.is_file() and include_file(p.relative_to(source))
            }
            def open_member(rel):
                return members[rel].open("rb")
        else:
            candidates = []
            for path in sorted(INPUT.rglob("*.zip")):
                if not is_zipfile(path):
                    continue
                with ZipFile(path) as z:
                    for name in z.namelist():
                        parts = PurePosixPath(name).parts
                        if parts[-len(MARKER.parts):] == MARKER.parts:
                            candidates.append((path, parts[:-len(MARKER.parts)]))
            if len(candidates) != 1:
                raise RuntimeError(
                    f"Found {len(candidates)} matching ZIP checkpoints. "
                    "Attach the 92/128 backup under Input and rerun this cell."
                )
            source, prefix = candidates[0]
            archive = stack.enter_context(ZipFile(source))
            members = {}
            for info in archive.infolist():
                parts = PurePosixPath(info.filename).parts
                if info.is_dir() or parts[:len(prefix)] != prefix:
                    continue
                rel = Path(*parts[len(prefix):])
                if include_file(rel):
                    if rel in members:
                        raise RuntimeError(f"Duplicate archive member: {rel}")
                    members[rel] = info
            def open_member(rel):
                return archive.open(members[rel])

        print(f"Restoring from {source}", flush=True)
        copied = retained = 0
        for rel in sorted(members):
            target = ROOT / rel
            target.parent.mkdir(parents=True, exist_ok=True)

            if target.exists():
                with open_member(rel) as src:
                    expected_hash = hashlib.file_digest(src, "sha256").hexdigest()
                if sha256_file(target) != expected_hash:
                    raise RuntimeError(f"Different working copy found; preserved it: {target}")
                retained += 1
                continue

            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
                tmp = Path(out.name)
            try:
                with open_member(rel) as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src, out)
                tmp.replace(target)
            finally:
                tmp.unlink(missing_ok=True)
            copied += 1

        print(f"Copied {copied} files; retained {retained} identical files.")

restore_1p5b()

base = ROOT / RESULTS
runs = ["fp16"] + [
    f"wanda_s{level}_seed{seed}"
    for level in (20, 30) for seed in (42, 43, 44)
]
verified = 0
for run in runs:
    for task, expected_count in TASKS.items():
        path = (
            base / f"fp16_{task}.json" if run == "fp16"
            else base / run / f"{task}.json"
        )
        saved = json.loads(path.read_text(encoding="utf-8"))
        summary = saved.get("summary", saved)
        if task == "wikitext2_test":
            assert summary["scored_tokens"] == expected_count and summary["windows"] == 292, path
        else:
            assert summary["examples"] == len(saved["records"]) == expected_count, path
        if run != "fp16":
            assert saved["run_spec"]["method"] == run, path
        verified += 1
    print(f"  {run}: 4/4 evaluations verified")

# Find the shared data from the attached 0.5B dataset.
eval_dirs = [
    p.parent for p in INPUT.rglob("arc_easy_test.jsonl")
    if p.parent.name == "evaluation"
    and (p.parent.parent / "calibration" / "c4_seed_42.json").is_file()
]
expected_eval_hash = json.loads(
    (base / "evaluation_input_check.json").read_text()
)["benchmark_files"]["arc_easy_test.jsonl"]["sha256"]
matching_dirs = [
    p for p in eval_dirs if sha256_file(p / "arc_easy_test.jsonl") == expected_eval_hash
]
assert matching_dirs, "Attach qwen05b-quality-complete-64evals and rerun this cell."
data_dir = matching_dirs[0]

# Determine the actual resume point.
run50 = "wanda_s50_seed42"
report50 = base / run50 / "pruning_report.json"
mask50 = ROOT / "data" / "pruning_masks" / f"{MODEL_KEY}_{run50}.npz"

print(f"\n1.5B evaluations verified: {verified}/28")
print(f"Project checkpoint: {64 + verified}/128")
print(f"Shared evaluation data: {data_dir}")

if report50.is_file() and mask50.is_file():
    report = json.loads(report50.read_text())
    assert report["status"] == "completed" and report["run_id"] == run50
    assert report["selected_weights"] == 655_097_856
    assert sha256_file(mask50) == report["mask_sha256"]
    print("NEXT: Load the dense model, apply the verified 50% seed-42 mask, then evaluate.")
elif not report50.exists() and not mask50.exists():
    print("NEXT: Load the dense model and run Wanda 50%, seed 42.")
else:
    print("NEXT: Inspect the partial 50% checkpoint before using it.")


# %% Resume — Qwen2.5-1.5B, Wanda 50%, C4 seed 42

import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/kaggle/working/wanda_qwen_final")
MODEL_KEY = "qwen2_5_1_5b"
MODEL_ID = "Qwen/Qwen2.5-1.5B"
REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
BASE = ROOT / "results" / MODEL_KEY
RUN = "wanda_s50_seed42"
TARGET = 0.50
DEVICE = torch.device("cuda:0")

DEST = BASE / RUN
report_path = DEST / "pruning_report.json"
mask_path = ROOT / "data" / "pruning_masks" / f"{MODEL_KEY}_{RUN}.npz"
script_path = ROOT / "scripts" / "qwen_1_5b_wanda_for_ids.py"

assert torch.cuda.is_available(), "Enable a Kaggle GPU accelerator, then rerun."
assert script_path.is_file(), f"Missing restored pruning helper: {script_path}"
assert not report_path.exists(), f"A pruning report already exists: {report_path}"

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)

def token_sequences(value):
    if isinstance(value, list):
        if len(value) == 2048 and all(type(token) is int for token in value):
            yield value
        else:
            for item in value:
                if isinstance(item, (list, dict)):
                    yield from token_sequences(item)
    elif isinstance(value, dict):
        if "input_ids" in value:
            yield from token_sequences(value["input_ids"])
        else:
            for item in value.values():
                if isinstance(item, (list, dict)):
                    yield from token_sequences(item)

# data_dir was discovered by the restore cell in this session.
evaluation_dir = Path(data_dir)
seed_file = evaluation_dir.parent / "calibration" / "c4_seed_42.json"
raw = seed_file.read_bytes()
calibration_hash = hashlib.sha256(raw).hexdigest()
assert calibration_hash == (
    "3cd26f5c111319900449d36d7cdc5e0107b0642665dd3bd2c9c64ae93fc73254"
)

scope = read_json(ROOT / "configs" / f"{MODEL_KEY}_pruning_scope.json")
assert scope["model"] == MODEL_ID and scope["revision"] == REVISION
for prior_run in ("wanda_s20_seed42", "wanda_s30_seed42"):
    prior = read_json(BASE / prior_run / "pruning_report.json")
    assert prior["revision"] == REVISION
    assert prior["calibration_seed"] == 42
    assert prior["calibration_sha256"] == calibration_hash

calibration_ids = torch.tensor(list(token_sequences(json.loads(raw))), dtype=torch.long)
assert tuple(calibration_ids.shape) == (128, 2048)
print("Verified the same 262,144 calibration tokens used at 20% and 30%.", flush=True)

# Clear stale model references if retrying following an interruption.
if "helper_env" in globals():
    helper_env.pop("model", None)
for variable in ("model", "blocks", "weight"):
    globals().pop(variable, None)
gc.collect()
torch.cuda.empty_cache()

print(f"Loading original dense {MODEL_ID} on {torch.cuda.get_device_name(0)}...",
      flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
).eval()
blocks = model.model.layers

assert len(blocks) == 28 and len(scope["layers"]) == 196
assert calibration_ids.min().item() >= 0
assert calibration_ids.max().item() < model.get_input_embeddings().num_embeddings

expected_by_layer = {}
for entry in scope["layers"]:
    weight = model.get_submodule(entry["name"]).weight
    rows, cols = entry["shape"]
    assert list(weight.shape) == [rows, cols] and cols % 2 == 0
    zeros = weight.numel() - torch.count_nonzero(weight).item()
    assert zeros == entry["initial_zeros"], f"Dense check failed: {entry['name']}"
    expected_by_layer[entry["name"]] = rows * (cols // 2)
del weight

eligible = scope["eligible_weights"]
assert sum(expected_by_layer.values()) == eligible // 2 == 655_097_856
print("Dense weights verified across all 196 eligible layers.", flush=True)

# Restore the notebook definitions used by the saved pruning function.
projection_names = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
    "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)

class FirstBlockCaptured(Exception):
    pass

script = script_path.read_bytes()
exec(compile(script, str(script_path), "exec"), globals())
assert callable(prune_wanda_for_ids)

DEST.mkdir(parents=True, exist_ok=True)
mask_path.parent.mkdir(parents=True, exist_ok=True)
model._compression_run_id = RUN + "_in_progress"

print("Starting sequential Wanda 50%, seed 42...", flush=True)
torch.cuda.synchronize(DEVICE)
torch.cuda.reset_peak_memory_stats(DEVICE)
started = time.perf_counter()

with torch.inference_mode():
    packed, layer_info, selected, actual_zeros = prune_wanda_for_ids(calibration_ids)

torch.cuda.synchronize(DEVICE)
elapsed = time.perf_counter() - started
peak_gib = torch.cuda.max_memory_allocated(DEVICE) / 2**30

assert {r["name"]: r["selected"] for r in layer_info} == expected_by_layer
assert selected == 655_097_856
assert selected <= actual_zeros <= selected + scope["initial_eligible_zeros"]

temporary = mask_path.with_suffix(".npz.tmp")
with temporary.open("wb") as f:
    np.savez_compressed(f, **packed)
with np.load(temporary, allow_pickle=False) as saved:
    assert set(saved.files) == set(packed)
    for name, mask in packed.items():
        assert np.array_equal(saved[name], mask), f"Saved mask mismatch: {name}"
temporary.replace(mask_path)
del packed

with mask_path.open("rb") as f:
    mask_hash = hashlib.file_digest(f, "sha256").hexdigest()

report = {
    "status": "completed",
    "run_id": RUN,
    "model": MODEL_ID,
    "revision": REVISION,
    "method": "sequential row-wise Wanda",
    "calibration_seed": 42,
    "calibration_sha256": calibration_hash,
    "calibration_shape": list(calibration_ids.shape),
    "requested_eligible_sparsity": TARGET,
    "eligible_weights": eligible,
    "selected_weights": selected,
    "selected_mask_fraction": selected / eligible,
    "actual_eligible_sparsity": actual_zeros / eligible,
    "pruning_seconds_excluding_mask_save": elapsed,
    "peak_allocated_GiB": peak_gib,
    "pruning_script_sha256": hashlib.sha256(script).hexdigest(),
    "mask_sha256": mask_hash,
    "mask_format": "per-layer uint8 arrays, packed along input columns, little bit order",
    "layers": layer_info,
}
save_json(report_path, report)
model._compression_run_id = RUN

print("\nWANDA 1.5B — 50%, SEED 42 READY FOR EVALUATION")
print(f"Selected eligible weights: {selected:,}/{eligible:,}")
print(f"Actual eligible sparsity: {100 * actual_zeros / eligible:.6f}%")
print(f"Pruning time: {elapsed / 60:.2f} min")
print(f"Peak allocated GPU memory: {peak_gib:.3f} GiB")
print(f"Report: {report_path}")
print(f"Masks: {mask_path}")


# %% Cell 24 — Restore the scorers and evaluate Qwen2.5-1.5B, Wanda 50%, seed 42

import ast
import hashlib
import json
import math
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path("/kaggle/working/wanda_qwen_final")
BASE = ROOT / "results" / "qwen2_5_1_5b"
RUN = "wanda_s50_seed42"
DEST = BASE / RUN
DEVICE = torch.device("cuda:0")
WINDOW, STRIDE = 2048, 1024

assert getattr(model, "_compression_run_id", None) == RUN, (
    "This cell needs the 50%, seed-42 model from the preceding cell."
)
assert next(model.parameters()).device == DEVICE
assert next(model.parameters()).dtype == torch.float16
model.eval()

pruning = read_json(DEST / "pruning_report.json")
assert pruning["run_id"] == RUN and pruning["status"] == "completed"
assert pruning["calibration_seed"] == 42
assert pruning["selected_weights"] == 655_097_856
assert pruning["actual_eligible_sparsity"] == 0.5

mask_file = ROOT / "data" / "pruning_masks" / f"qwen2_5_1_5b_{RUN}.npz"
with mask_file.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == pruning["mask_sha256"]

# Use the actual mounted data path discovered during this session's restore.
eval_dir = Path(evaluation_dir)
input_check = read_json(BASE / "evaluation_input_check.json")
assert input_check["model_revision"] == pruning["revision"]
tasks = {
    "arc_easy": ("arc_easy_test", 2376),
    "arc_challenge": ("arc_challenge_test", 1172),
    "hellaswag": ("hellaswag_validation_2000", 2000),
}

def load_verified_rows(dataset):
    path = eval_dir / f"{dataset}.jsonl"
    raw = path.read_bytes()
    expected = input_check["benchmark_files"][path.name]
    assert hashlib.sha256(raw).hexdigest() == expected["sha256"], path
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == expected["rows"], path
    return rows

# Restore only the three scoring functions previously inspected in Cell 5.
scorer_path = eval_dir.parent.parent / "scripts" / "magnitude_s20_evaluation_cell.py"
source_bytes = scorer_path.read_bytes()
scorer_hash = hashlib.sha256(source_bytes).hexdigest()
helper_names = {"clean_hellaswag", "prepare_mc_example", "score_answer"}
nodes = [
    node for node in ast.parse(source_bytes).body
    if isinstance(node, ast.FunctionDef) and node.name in helper_names
]
assert len(nodes) == 3 and {node.name for node in nodes} == helper_names
helper_env = {
    "re": re, "math": math, "torch": torch, "F": F,
    "model": model, "tokenizer": tokenizer, "DEVICE": DEVICE,
}
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(scorer_path), "exec"), helper_env)
prepare_example = helper_env["prepare_mc_example"]
score_answer = helper_env["score_answer"]

# Check the dense references before starting the GPU work.
for dataset, count in tasks.values():
    reference = read_json(BASE / f"fp16_{dataset}.json")
    assert reference["run_spec"]["scorer_source_sha256"] == scorer_hash
    assert reference["run_spec"]["revision"] == pruning["revision"]
    assert len(reference["records"]) == count

run_info = {
    "model": pruning["model"],
    "revision": pruning["revision"],
    "method": RUN,
    "calibration_seed": pruning["calibration_seed"],
    "calibration_sha256": pruning["calibration_sha256"],
    "pruning_mask_sha256": pruning["mask_sha256"],
}

@torch.inference_mode()
def evaluate_wiki():
    dataset = "wikitext2_test"
    path = DEST / f"{dataset}.json"
    dense = read_json(BASE / f"fp16_{dataset}.json")
    spec = {
        **run_info,
        "dataset": dataset,
        "dataset_sha256": input_check["benchmark_files"][f"{dataset}.jsonl"]["sha256"],
        "window": WINDOW,
        "stride": STRIDE,
    }

    if path.exists():
        saved = read_json(path)
        assert saved["run_spec"] == spec
        assert saved["summary"]["scored_tokens"] == 299_077
        assert saved["summary"]["windows"] == 292
        return saved["summary"]

    rows = load_verified_rows(dataset)
    text = "\n\n".join(row["text"] for row in rows)
    ids = tokenizer(
        text, add_special_tokens=False, truncation=False, verbose=False,
        return_tensors="pt",
    )["input_ids"]
    total = ids.shape[1]
    assert total == dense["input_tokens"] == 299_078

    previous_end = scored = windows = 0
    nll_sum = 0.0
    torch.cuda.synchronize(DEVICE)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    started = time.perf_counter()

    for begin in range(0, total, STRIDE):
        end = min(begin + WINDOW, total)
        batch = ids[:, begin:end].to(DEVICE)
        first_target = max(1, previous_end - begin)
        targets = batch[0, first_target:]
        logits = model(batch, use_cache=False).logits
        predictions = logits[0, first_target - 1:-1, :].float()
        loss = F.cross_entropy(predictions, targets, reduction="sum").item()
        assert math.isfinite(loss), f"Non-finite loss at window {windows + 1}"

        nll_sum += loss
        scored += targets.numel()
        windows += 1
        previous_end = end
        del predictions, logits, targets, batch

        if windows % 25 == 0 or end == total:
            print(f"  {100 * scored / (total - 1):5.1f}% | "
                  f"{time.perf_counter() - started:.1f} s", flush=True)
        if end == total:
            break

    torch.cuda.synchronize(DEVICE)
    elapsed = time.perf_counter() - started
    assert scored == dense["scored_tokens"] == 299_077
    assert windows == dense["windows"] == 292
    ppl = math.exp(nll_sum / scored)
    baseline = dense["perplexity"]
    summary = {
        "configuration": RUN,
        "input_tokens": total,
        "scored_tokens": scored,
        "windows": windows,
        "mean_nll": nll_sum / scored,
        "perplexity": ppl,
        "baseline_perplexity": baseline,
        "perplexity_change": ppl - baseline,
        "perplexity_relative_change_percent": 100 * (ppl / baseline - 1),
        "evaluation_seconds": elapsed,
        "scored_tokens_per_second": scored / elapsed,
        "evaluation_peak_allocated_GiB": torch.cuda.max_memory_allocated(DEVICE) / 2**30,
        "evaluation_peak_reserved_GiB": torch.cuda.max_memory_reserved(DEVICE) / 2**30,
    }
    save_json(path, {"run_spec": spec, "summary": summary})
    return summary

@torch.inference_mode()
def evaluate_mc(task, dataset, count):
    rows = load_verified_rows(dataset)
    dense = read_json(BASE / f"fp16_{dataset}.json")
    assert len(rows) == len(dense["records"]) == count
    spec = {**dense["run_spec"], **run_info}
    final = DEST / f"{dataset}.json"
    checkpoint = DEST / f"{dataset}.progress.json"

    if final.exists():
        saved = read_json(final)
        assert saved["run_spec"] == spec and len(saved["records"]) == count
        return saved["summary"]

    records = []
    elapsed = 0.0
    if checkpoint.exists():
        saved = read_json(checkpoint)
        assert saved["run_spec"] == spec
        records, elapsed = saved["records"], saved["elapsed_seconds"]
        assert len(records) <= count
        for i, record in enumerate(records):
            ref = dense["records"][i]
            assert record["row_index"] == i
            assert (record["source_id"], record["gold_index"]) == (
                ref["source_id"], ref["gold_index"]
            )

    print(f"\nRunning {task} from {len(records):,}/{count:,}", flush=True)
    started = time.perf_counter()
    for i in range(len(records), count):
        row = rows[i]
        prompt, choices, gold = prepare_example(task, row)
        ref = dense["records"][i]
        source_id = str(row.get("id", row.get("ind", i)))
        assert source_id == ref["source_id"] and gold == ref["gold_index"]

        scores = [
            score_answer(prompt, answer, verify_builtin=(i == 0))
            for answer in choices
        ]
        for score, old in zip(scores, ref["scores"], strict=True):
            assert score["answer_tokens"] == old["answer_tokens"]
            assert score["answer_characters"] == old["answer_characters"]

        raw = max(range(len(scores)), key=lambda j: scores[j]["log_probability"])
        norm = max(range(len(scores)), key=lambda j: scores[j]["char_normalized_score"])
        records.append({
            "row_index": i, "source_id": source_id, "gold_index": gold,
            "raw_prediction": raw, "normalized_prediction": norm,
            "raw_correct": raw == gold, "normalized_correct": norm == gold,
            "scores": scores,
        })

        if len(records) % 100 == 0 or len(records) == count:
            elapsed += time.perf_counter() - started
            save_json(checkpoint, {
                "run_spec": spec, "elapsed_seconds": elapsed, "records": records,
            })
            print(f"  {len(records):,}/{count:,} | {elapsed / 60:.1f} min", flush=True)
            started = time.perf_counter()

    raw_correct = sum(r["raw_correct"] for r in records)
    norm_correct = sum(r["normalized_correct"] for r in records)
    raw_acc, norm_acc = raw_correct / count, norm_correct / count
    summary = {
        "examples": count,
        "raw_correct": raw_correct,
        "accuracy": raw_acc,
        "normalized_correct": norm_correct,
        "accuracy_char_normalized": norm_acc,
        "raw_change_percentage_points": 100 * (raw_acc - dense["summary"]["accuracy"]),
        "normalized_change_percentage_points": 100 * (
            norm_acc - dense["summary"]["accuracy_char_normalized"]
        ),
        "evaluation_seconds": elapsed,
    }
    save_json(final, {"run_spec": spec, "summary": summary, "records": records})
    return summary

print(f"Verified {RUN}. Running WikiText-2...", flush=True)
wiki = evaluate_wiki()
print(f"WikiText-2 perplexity: {wiki['perplexity']:.4f} "
      f"({wiki['perplexity_relative_change_percent']:+.2f}% vs dense)", flush=True)

results = {"wikitext2": wiki}
for task, (dataset, count) in tasks.items():
    results[task] = evaluate_mc(task, dataset, count)
    print(f"\n{task} complete")
    print(json.dumps(results[task], indent=2), flush=True)

print("\nWANDA 1.5B 50%, SEED 42 — ALL FOUR BENCHMARKS COMPLETE")
print("Project progress: 96/128 evaluations")
print(f"Saved in: {DEST}")


# %% Cell 25 — Paired question-level analysis for Qwen2.5-1.5B, Wanda 50%, seed 42

import json
from pathlib import Path

import numpy as np
import pandas as pd

def paired_accuracy_analysis(base, run_id):
    run_dir = base / run_id
    datasets = {
        "ARC-Easy": ("arc_easy_test", 2376),
        "ARC-Challenge": ("arc_challenge_test", 1172),
        "HellaSwag": ("hellaswag_validation_2000", 2000),
    }
    metrics = {
        "Raw accuracy": ("raw_correct", "raw_change_percentage_points"),
        "Character-normalized accuracy": (
            "normalized_correct", "normalized_change_percentage_points"
        ),
    }
    draws = 20_000
    bootstrap_seed = 2026
    rng = np.random.default_rng(bootstrap_seed)
    rows = []

    for task, (dataset, n) in datasets.items():
        dense = json.loads((base / f"fp16_{dataset}.json").read_text())
        pruned = json.loads((run_dir / f"{dataset}.json").read_text())
        assert pruned["run_spec"]["method"] == run_id
        for key in ("model", "revision", "dataset_sha256", "protocol"):
            assert dense["run_spec"][key] == pruned["run_spec"][key], (task, key)

        before, after = dense["records"], pruned["records"]
        assert len(before) == len(after) == n
        for i, (a, b) in enumerate(zip(before, after, strict=True)):
            assert a["row_index"] == b["row_index"] == i
            assert (a["source_id"], a["gold_index"]) == (b["source_id"], b["gold_index"])

        for metric, (correct_key, change_key) in metrics.items():
            differences = np.array([
                int(b[correct_key]) - int(a[correct_key])
                for a, b in zip(before, after, strict=True)
            ])
            improved = int((differences == 1).sum())
            worsened = int((differences == -1).sum())
            unchanged = n - improved - worsened
            change_pp = 100 * differences.mean()
            assert np.isclose(change_pp, pruned["summary"][change_key])

            probabilities = np.array([improved, worsened, unchanged]) / n
            counts = rng.multinomial(n, probabilities, size=draws)
            boot_pp = 100 * (counts[:, 0] - counts[:, 1]) / n
            lower, upper = np.quantile(boot_pp, [0.025, 0.975])

            rows.append({
                "task": task,
                "metric": metric,
                "change_percentage_points": change_pp,
                "ci95_lower_pp": lower,
                "ci95_upper_pp": upper,
                "improved_questions": improved,
                "worsened_questions": worsened,
            })

    table = pd.DataFrame(rows)
    table.to_csv(run_dir / "paired_accuracy_analysis.csv", index=False)
    (run_dir / "paired_accuracy_analysis.json").write_text(json.dumps({
        "run": run_id,
        "comparison": "pruned minus dense",
        "interval": "paired question-level percentile bootstrap, unadjusted",
        "bootstrap_draws": draws,
        "bootstrap_seed": bootstrap_seed,
        "results": table.to_dict(orient="records"),
    }, indent=2), encoding="utf-8")

    print(f"{run_id} — PAIRED ANALYSIS COMPLETE")
    print(table.round(3).to_string(index=False))
    print(f"\nSaved in: {run_dir}")

paired_accuracy_analysis(
    Path("/kaggle/working/wanda_qwen_final/results/qwen2_5_1_5b"),
    "wanda_s50_seed42",
)


# %% Cell 26 — Qwen2.5-1.5B, sequential Wanda 50%, C4 seed 43

import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = Path("/kaggle/working/wanda_qwen_final")
MODEL_KEY = "qwen2_5_1_5b"
BASE = ROOT / "results" / MODEL_KEY
RUN = "wanda_s50_seed43"
DEST = BASE / RUN
DEVICE = torch.device("cuda:0")
TARGET = 0.50

report_path = DEST / "pruning_report.json"
mask_path = ROOT / "data" / "pruning_masks" / f"{MODEL_KEY}_{RUN}.npz"
script_path = ROOT / "scripts" / "qwen_1_5b_wanda_for_ids.py"

assert not report_path.exists(), f"This run already has a report: {report_path}"
scope = read_json(ROOT / "configs" / f"{MODEL_KEY}_pruning_scope.json")
seed42_report = read_json(BASE / "wanda_s50_seed42" / "pruning_report.json")
assert seed42_report["status"] == "completed"
assert seed42_report["revision"] == scope["revision"]
assert seed42_report["requested_eligible_sparsity"] == TARGET

# Cell 24 established eval_dir from the attached, verified dataset.
seed_file = Path(eval_dir).parent / "calibration" / "c4_seed_43.json"
raw = seed_file.read_bytes()
calibration_hash = hashlib.sha256(raw).hexdigest()
assert calibration_hash == (
    "24b65876bab5097afa8708ec0fb47261d603c08a059dec3c8c89f5b0c57e3f9f"
)
for earlier_run in ("wanda_s20_seed43", "wanda_s30_seed43"):
    earlier = read_json(BASE / earlier_run / "pruning_report.json")
    assert earlier["calibration_sha256"] == calibration_hash
    assert earlier["revision"] == scope["revision"]

def token_sequences(value):
    if isinstance(value, list):
        if len(value) == 2048 and all(type(token) is int for token in value):
            yield value
        else:
            for item in value:
                if isinstance(item, (list, dict)):
                    yield from token_sequences(item)
    elif isinstance(value, dict):
        if "input_ids" in value:
            yield from token_sequences(value["input_ids"])
        else:
            for item in value.values():
                if isinstance(item, (list, dict)):
                    yield from token_sequences(item)

calibration_ids = torch.tensor(list(token_sequences(json.loads(raw))), dtype=torch.long)
assert tuple(calibration_ids.shape) == (128, 2048)
print("Verified the seed-43 C4 sample used at 20% and 30%.", flush=True)

# Restore the same pruning function and block settings used for seed 42.
projection_names = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
    "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)

class FirstBlockCaptured(Exception):
    pass

script = script_path.read_bytes()
script_hash = hashlib.sha256(script).hexdigest()
if "pruning_script_sha256" in seed42_report:
    assert script_hash == seed42_report["pruning_script_sha256"]
exec(compile(script, str(script_path), "exec"), globals())

# Release seed 42 and bind the evaluator to the fresh model.
helper_env.pop("model", None)
for variable in ("model", "blocks", "weight"):
    globals().pop(variable, None)
gc.collect()
torch.cuda.empty_cache()

print("Loading original dense Qwen2.5-1.5B...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    scope["model"],
    revision=scope["revision"],
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
).eval()
blocks = model.model.layers
helper_env["model"] = model

assert len(blocks) == 28 and len(scope["layers"]) == 196
assert calibration_ids.min().item() >= 0
assert calibration_ids.max().item() < model.get_input_embeddings().num_embeddings

for entry in scope["layers"]:
    weight = model.get_submodule(entry["name"]).weight
    assert list(weight.shape) == entry["shape"]
    zeros = weight.numel() - torch.count_nonzero(weight).item()
    assert zeros == entry["initial_zeros"], f"Dense check failed: {entry['name']}"
del weight
print("Dense starting weights verified across all 196 eligible layers.", flush=True)

DEST.mkdir(parents=True, exist_ok=True)
mask_path.parent.mkdir(parents=True, exist_ok=True)
model._compression_run_id = RUN + "_in_progress"
torch.cuda.synchronize(DEVICE)
torch.cuda.reset_peak_memory_stats(DEVICE)
started = time.perf_counter()

with torch.inference_mode():
    packed, layer_info, selected, actual_zeros = prune_wanda_for_ids(calibration_ids)

torch.cuda.synchronize(DEVICE)
elapsed = time.perf_counter() - started
peak_gib = torch.cuda.max_memory_allocated(DEVICE) / 2**30
eligible = scope["eligible_weights"]

expected_counts = {r["name"]: r["selected"] for r in seed42_report["layers"]}
assert {r["name"]: r["selected"] for r in layer_info} == expected_counts
assert selected == seed42_report["selected_weights"] == 655_097_856
assert selected <= actual_zeros <= selected + scope["initial_eligible_zeros"]

temporary = mask_path.with_suffix(".npz.tmp")
with temporary.open("wb") as f:
    np.savez_compressed(f, **packed)
with np.load(temporary, allow_pickle=False) as saved:
    assert set(saved.files) == set(packed)
    for name, mask in packed.items():
        assert np.array_equal(saved[name], mask), f"Saved mask mismatch: {name}"
temporary.replace(mask_path)
del packed

with mask_path.open("rb") as f:
    mask_hash = hashlib.file_digest(f, "sha256").hexdigest()

report = {
    "status": "completed",
    "run_id": RUN,
    "model": scope["model"],
    "revision": scope["revision"],
    "method": "sequential row-wise Wanda",
    "calibration_seed": 43,
    "calibration_sha256": calibration_hash,
    "calibration_shape": list(calibration_ids.shape),
    "requested_eligible_sparsity": TARGET,
    "eligible_weights": eligible,
    "selected_weights": selected,
    "selected_mask_fraction": selected / eligible,
    "actual_eligible_sparsity": actual_zeros / eligible,
    "pruning_seconds_excluding_mask_save": elapsed,
    "peak_allocated_GiB": peak_gib,
    "pruning_script_sha256": script_hash,
    "mask_sha256": mask_hash,
    "mask_format": seed42_report["mask_format"],
    "layers": layer_info,
}
save_json(report_path, report)
model._compression_run_id = RUN

print("\nWANDA 1.5B — 50%, SEED 43 READY FOR EVALUATION")
print(f"Selected eligible weights: {selected:,}/{eligible:,}")
print(f"Actual eligible sparsity: {100 * actual_zeros / eligible:.6f}%")
print(f"Pruning time: {elapsed / 60:.2f} min")
print(f"Peak allocated GPU memory: {peak_gib:.3f} GiB")
print(f"Report: {report_path}")
print(f"Masks: {mask_path}")


# %% Cell 27 — Qwen2.5-1.5B, Wanda 50%, seed 43

import hashlib
from pathlib import Path

ROOT = Path("/kaggle/working/wanda_qwen_final")
BASE = ROOT / "results" / "qwen2_5_1_5b"
RUN = "wanda_s50_seed43"
DEST = BASE / RUN

# Cell 24's scorers read RUN, DEST, run_info, and the model at call time.
assert getattr(model, "_compression_run_id", None) == RUN, (
    "Expected the seed-43 model loaded by Cell 26."
)
assert helper_env["model"] is model and helper_env["tokenizer"] is tokenizer
assert (WINDOW, STRIDE) == (2048, 1024)
model.eval()

pruning = read_json(DEST / "pruning_report.json")
assert pruning["status"] == "completed" and pruning["run_id"] == RUN
assert pruning["model"] == "Qwen/Qwen2.5-1.5B"
assert pruning["revision"] == input_check["model_revision"]
assert pruning["calibration_seed"] == 43
assert pruning["calibration_sha256"] == (
    "24b65876bab5097afa8708ec0fb47261d603c08a059dec3c8c89f5b0c57e3f9f"
)
assert pruning["selected_weights"] == 655_097_856
assert pruning["actual_eligible_sparsity"] == 0.5

mask_path = ROOT / "data" / "pruning_masks" / f"qwen2_5_1_5b_{RUN}.npz"
with mask_path.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == pruning["mask_sha256"]

run_info = {
    "model": pruning["model"],
    "revision": pruning["revision"],
    "method": RUN,
    "calibration_seed": pruning["calibration_seed"],
    "calibration_sha256": pruning["calibration_sha256"],
    "pruning_mask_sha256": pruning["mask_sha256"],
}

print(f"Verified {RUN}. Running WikiText-2...", flush=True)
wiki = evaluate_wiki()
print(f"WikiText-2 perplexity: {wiki['perplexity']:.4f} "
      f"({wiki['perplexity_relative_change_percent']:+.2f}% vs dense)",
      flush=True)

results = {"wikitext2": wiki}
for task, (dataset, count) in tasks.items():
    summary = evaluate_mc(task, dataset, count)
    results[task] = summary
    print(
        f"\n{task} complete | "
        f"raw {100 * summary['accuracy']:.2f}% "
        f"({summary['raw_change_percentage_points']:+.2f} pp vs dense) | "
        f"character-normalized {100 * summary['accuracy_char_normalized']:.2f}% "
        f"({summary['normalized_change_percentage_points']:+.2f} pp vs dense)",
        flush=True,
    )

print("\nALL FOUR BENCHMARKS COMPLETE — 100/128 PROJECT EVALUATIONS")

# Reuse Cell 25's question-level analysis and save it in the seed-43 folder.
paired_accuracy_analysis(BASE, RUN)

seed42 = read_json(BASE / "wanda_s50_seed42" / "wikitext2_test.json")["summary"]
print(f"\n50% WikiText-2 perplexity | seed 42: {seed42['perplexity']:.4f} "
      f"| seed 43: {wiki['perplexity']:.4f}")
print(f"Results saved in: {DEST}")


# %% Cell 28 — Qwen2.5-1.5B, sequential Wanda 50%, C4 seed 44

import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = Path("/kaggle/working/wanda_qwen_final")
MODEL_KEY = "qwen2_5_1_5b"
BASE = ROOT / "results" / MODEL_KEY
RUN = "wanda_s50_seed44"
DEST = BASE / RUN
DEVICE = torch.device("cuda:0")
TARGET = 0.50

report_path = DEST / "pruning_report.json"
mask_path = ROOT / "data" / "pruning_masks" / f"{MODEL_KEY}_{RUN}.npz"
assert callable(globals().get("prune_wanda_for_ids")), "Use the current Cell 26 session."
assert not report_path.exists(), f"A pruning report already exists: {report_path}"

scope = read_json(ROOT / "configs" / f"{MODEL_KEY}_pruning_scope.json")
reference = read_json(BASE / "wanda_s50_seed43" / "pruning_report.json")
assert reference["status"] == "completed"
assert reference["revision"] == scope["revision"]
assert reference["requested_eligible_sparsity"] == TARGET

seed_file = Path(eval_dir).parent / "calibration" / "c4_seed_44.json"
raw = seed_file.read_bytes()
calibration_hash = hashlib.sha256(raw).hexdigest()
assert calibration_hash == (
    "9d7d578c15df1ebb046b05114702ab696c292c8dabc39169125db75955faa778"
)
for prior_run in ("wanda_s20_seed44", "wanda_s30_seed44"):
    prior = read_json(BASE / prior_run / "pruning_report.json")
    assert prior["calibration_sha256"] == calibration_hash
    assert prior["revision"] == scope["revision"]

calibration_ids = torch.tensor(list(token_sequences(json.loads(raw))), dtype=torch.long)
assert tuple(calibration_ids.shape) == (128, 2048)
print("Verified the seed-44 calibration sample used at 20% and 30%.", flush=True)

# Release the seed-43 model and bind the scorer to the new model.
helper_env.pop("model", None)
for variable in ("model", "blocks", "weight"):
    globals().pop(variable, None)
gc.collect()
torch.cuda.empty_cache()

print("Loading original dense Qwen2.5-1.5B...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    scope["model"],
    revision=scope["revision"],
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
).eval()
blocks = model.model.layers
helper_env["model"] = model

assert len(blocks) == 28 and len(scope["layers"]) == 196
assert calibration_ids.min().item() >= 0
assert calibration_ids.max().item() < model.get_input_embeddings().num_embeddings
for entry in scope["layers"]:
    weight = model.get_submodule(entry["name"]).weight
    assert list(weight.shape) == entry["shape"]
    zeros = weight.numel() - torch.count_nonzero(weight).item()
    assert zeros == entry["initial_zeros"], f"Dense check failed: {entry['name']}"
del weight

DEST.mkdir(parents=True, exist_ok=True)
mask_path.parent.mkdir(parents=True, exist_ok=True)
model._compression_run_id = RUN + "_in_progress"
torch.cuda.synchronize(DEVICE)
torch.cuda.reset_peak_memory_stats(DEVICE)
started = time.perf_counter()

with torch.inference_mode():
    packed, layer_info, selected, actual_zeros = prune_wanda_for_ids(calibration_ids)

torch.cuda.synchronize(DEVICE)
elapsed = time.perf_counter() - started
peak_gib = torch.cuda.max_memory_allocated(DEVICE) / 2**30
eligible = scope["eligible_weights"]

expected_counts = {r["name"]: r["selected"] for r in reference["layers"]}
assert {r["name"]: r["selected"] for r in layer_info} == expected_counts
assert selected == reference["selected_weights"] == 655_097_856
assert selected <= actual_zeros <= selected + scope["initial_eligible_zeros"]

temporary = mask_path.with_suffix(".npz.tmp")
with temporary.open("wb") as f:
    np.savez_compressed(f, **packed)
with np.load(temporary, allow_pickle=False) as saved:
    assert set(saved.files) == set(packed)
    for name, mask in packed.items():
        assert np.array_equal(saved[name], mask), f"Saved mask mismatch: {name}"
temporary.replace(mask_path)
del packed

with mask_path.open("rb") as f:
    mask_hash = hashlib.file_digest(f, "sha256").hexdigest()

report = {
    "status": "completed",
    "run_id": RUN,
    "model": scope["model"],
    "revision": scope["revision"],
    "method": "sequential row-wise Wanda",
    "calibration_seed": 44,
    "calibration_sha256": calibration_hash,
    "calibration_shape": list(calibration_ids.shape),
    "requested_eligible_sparsity": TARGET,
    "eligible_weights": eligible,
    "selected_weights": selected,
    "selected_mask_fraction": selected / eligible,
    "actual_eligible_sparsity": actual_zeros / eligible,
    "pruning_seconds_excluding_mask_save": elapsed,
    "peak_allocated_GiB": peak_gib,
    "pruning_script_sha256": reference["pruning_script_sha256"],
    "mask_sha256": mask_hash,
    "mask_format": reference["mask_format"],
    "layers": layer_info,
}
save_json(report_path, report)
model._compression_run_id = RUN

print("\nWANDA 1.5B — 50%, SEED 44 READY FOR EVALUATION")
print(f"Selected eligible weights: {selected:,}/{eligible:,}")
print(f"Actual eligible sparsity: {100 * actual_zeros / eligible:.6f}%")
print(f"Pruning time: {elapsed / 60:.2f} min")
print(f"Peak allocated GPU memory: {peak_gib:.3f} GiB")
print(f"Report: {report_path}")
print(f"Masks: {mask_path}")


# %% Cell 29 — Recover the saved 50%, seed-44 mask and finish its evaluations

import gc
import hashlib
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = Path("/kaggle/working/wanda_qwen_final")
BASE = ROOT / "results" / "qwen2_5_1_5b"
RUN = "wanda_s50_seed44"
DEST = BASE / RUN
DEVICE = torch.device("cuda:0")

report_path = DEST / "pruning_report.json"
mask_path = ROOT / "data" / "pruning_masks" / f"qwen2_5_1_5b_{RUN}.npz"

# Verify the saved run before releasing the model currently in memory.
pruning = read_json(report_path)
scope = read_json(ROOT / "configs" / "qwen2_5_1_5b_pruning_scope.json")
assert pruning["status"] == "completed" and pruning["run_id"] == RUN
assert pruning["model"] == scope["model"] == "Qwen/Qwen2.5-1.5B"
assert pruning["revision"] == scope["revision"] == input_check["model_revision"]
assert pruning["calibration_seed"] == 44
assert pruning["calibration_sha256"] == (
    "9d7d578c15df1ebb046b05114702ab696c292c8dabc39169125db75955faa778"
)
assert pruning["requested_eligible_sparsity"] == 0.50
assert pruning["selected_weights"] == 655_097_856
assert mask_path.is_file(), f"Saved mask missing: {mask_path}"
with mask_path.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == pruning["mask_sha256"], (
        "Saved mask hash differs from the pruning report."
    )
print("Seed-44 report and mask hash verified.", flush=True)

# Start from the original checkpoint so a previous seed's zeros cannot carry over.
helper_env.pop("model", None)
for variable in ("model", "blocks", "weight"):
    globals().pop(variable, None)
gc.collect()
torch.cuda.empty_cache()

print("Loading original dense Qwen2.5-1.5B...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    pruning["model"],
    revision=pruning["revision"],
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
).eval()

scope_layers = {entry["name"]: entry for entry in scope["layers"]}
layers = pruning["layers"]
assert len(layers) == len(scope_layers) == 196
assert {layer["name"] for layer in layers} == set(scope_layers)

selected_total = 0
with np.load(mask_path, allow_pickle=False) as masks, torch.inference_mode():
    assert set(masks.files) == set(scope_layers)
    for layer in layers:
        name = layer["name"]
        weight = model.get_submodule(name).weight
        rows, cols = weight.shape
        assert [rows, cols] == layer["shape"] == scope_layers[name]["shape"]

        dense_zeros = weight.numel() - torch.count_nonzero(weight).item()
        assert dense_zeros == scope_layers[name]["initial_zeros"], name

        packed = masks[name]
        assert packed.shape == (rows, (cols + 7) // 8)
        bits = np.unpackbits(packed, axis=1, count=cols, bitorder="little")
        row_counts = bits.sum(axis=1)
        assert np.all(row_counts == cols // 2), name
        layer_selected = int(row_counts.sum())
        assert layer_selected == layer["selected"], name

        mask = torch.from_numpy(bits).to(device=DEVICE, dtype=torch.bool)
        weight.masked_fill_(mask, 0)
        actual_zeros = weight.numel() - torch.count_nonzero(weight).item()
        assert actual_zeros == layer["actual_zeros"], name
        selected_total += layer_selected
        del mask

assert selected_total == pruning["selected_weights"]
del weight
model._compression_run_id = RUN
helper_env["model"] = model
assert helper_env["tokenizer"] is tokenizer
print(f"Recovered {RUN}: {selected_total:,} selected weights verified.", flush=True)

# Cell 24's evaluators read RUN, DEST, and run_info at call time.
run_info = {
    "model": pruning["model"],
    "revision": pruning["revision"],
    "method": RUN,
    "calibration_seed": 44,
    "calibration_sha256": pruning["calibration_sha256"],
    "pruning_mask_sha256": pruning["mask_sha256"],
}
tasks = {
    "arc_easy": ("arc_easy_test", 2376),
    "arc_challenge": ("arc_challenge_test", 1172),
    "hellaswag": ("hellaswag_validation_2000", 2000),
}

print("\nWikiText-2...", flush=True)
wiki = evaluate_wiki()
print(f"Perplexity: {wiki['perplexity']:.4f} "
      f"({wiki['perplexity_relative_change_percent']:+.2f}% vs dense)", flush=True)

for task, (dataset, count) in tasks.items():
    summary = evaluate_mc(task, dataset, count)
    print(
        f"{task}: raw {100 * summary['accuracy']:.2f}% "
        f"({summary['raw_change_percentage_points']:+.2f} pp), "
        f"character-normalized {100 * summary['accuracy_char_normalized']:.2f}% "
        f"({summary['normalized_change_percentage_points']:+.2f} pp)",
        flush=True,
    )

print("\nALL FOUR SEED-44 BENCHMARKS COMPLETE — 104/128")
paired_accuracy_analysis(BASE, RUN)
print(f"\nSaved in: {DEST}")


# %% Cell 30 — Final Wanda results across both model sizes

import json
from pathlib import Path

import pandas as pd

project = Path("/kaggle/working/wanda_qwen_final")
# eval_dir was set by Cell 24 to the verified mounted evaluation folder.
backup_root = Path(eval_dir).parent.parent
model_dirs = {
    "Qwen2.5-0.5B": backup_root / "results" / "qwen2_5_0_5b",
    "Qwen2.5-1.5B": project / "results" / "qwen2_5_1_5b",
}
benchmarks = {
    "WikiText-2": ("wikitext2_test", ("perplexity",)),
    "ARC-Easy": ("arc_easy_test", ("accuracy", "accuracy_char_normalized")),
    "ARC-Challenge": ("arc_challenge_test", ("accuracy", "accuracy_char_normalized")),
    "HellaSwag": ("hellaswag_validation_2000", ("accuracy", "accuracy_char_normalized")),
}
seeds = (42, 43, 44)
seed_hashes = {
    42: "3cd26f5c111319900449d36d7cdc5e0107b0642665dd3bd2c9c64ae93fc73254",
    43: "24b65876bab5097afa8708ec0fb47261d603c08a059dec3c8c89f5b0c57e3f9f",
    44: "9d7d578c15df1ebb046b05114702ab696c292c8dabc39169125db75955faa778",
}
expected_files = json.loads(
    (model_dirs["Qwen2.5-1.5B"] / "evaluation_input_check.json").read_text()
)["benchmark_files"]

def load_result(path):
    return json.loads(path.read_text(encoding="utf-8"))

rows = []
for model_name, base in model_dirs.items():
    for task, (dataset, metrics) in benchmarks.items():
        is_wiki = dataset == "wikitext2_test"
        dense_file = load_result(base / f"fp16_{dataset}.json")
        dense = dense_file.get("summary", dense_file)
        expected = expected_files[f"{dataset}.jsonl"]

        for level in (20, 30, 50):
            summaries = []
            for seed in seeds:
                run_dir = base / f"wanda_s{level}_seed{seed}"
                pruning = load_result(run_dir / "pruning_report.json")
                assert pruning["calibration_sha256"] == seed_hashes[seed], run_dir
                assert abs(pruning["requested_eligible_sparsity"] - level / 100) < 1e-9, run_dir

                saved = load_result(run_dir / f"{dataset}.json")
                assert saved["run_spec"]["dataset_sha256"] == expected["sha256"], run_dir
                summary = saved["summary"]
                if is_wiki:
                    assert summary["scored_tokens"] == dense["scored_tokens"] == 299_077
                else:
                    assert summary["examples"] == dense["examples"] == expected["rows"]
                summaries.append(summary)

            for metric in metrics:
                scale = 1 if is_wiki else 100
                baseline = scale * dense[metric]
                values = pd.Series([scale * s[metric] for s in summaries], dtype=float)
                mean = values.mean()
                rows.append({
                    "model": model_name,
                    "target_eligible_sparsity_pct": level,
                    "benchmark": task,
                    "metric": metric,
                    "dense": baseline,
                    "seed_42": values.iloc[0],
                    "seed_43": values.iloc[1],
                    "seed_44": values.iloc[2],
                    "seed_mean": mean,
                    "seed_sample_sd": values.std(ddof=1),
                    "mean_change_from_dense": mean - baseline,
                    "change_unit": "PPL" if is_wiki else "percentage points",
                    "perplexity_relative_change_pct": (
                        100 * (mean / baseline - 1) if is_wiki else None
                    ),
                })

table = pd.DataFrame(rows)
assert len(table) == 42  # 2 models × 3 sparsity levels × 7 metrics
out_dir = project / "results" / "summaries"
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / "wanda_both_models_three_seed_comparison.csv"
table.to_csv(out_path, index=False)

print("WANDA COMPARISON COMPLETE — 42 summary rows")
print("\nWikiText-2 perplexity across all sparsity levels")
cols = [
    "model", "target_eligible_sparsity_pct", "dense", "seed_mean",
    "seed_sample_sd", "perplexity_relative_change_pct",
]
print(table.loc[table["metric"] == "perplexity", cols].round(4).to_string(index=False))
print(f"\nSaved: {out_path}")


# %% Cell 31 — Qwen2.5-1.5B, row-wise magnitude pruning, 20%

import gc
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = Path("/kaggle/working/wanda_qwen_final")
MODEL_KEY = "qwen2_5_1_5b"
BASE = ROOT / "results" / MODEL_KEY
RUN = "magnitude_s20"
DEST = BASE / RUN
DEVICE = torch.device("cuda:0")
TARGET = 0.20

report_path = DEST / "pruning_report.json"
mask_path = ROOT / "data" / "pruning_masks" / f"{MODEL_KEY}_{RUN}.npz"
scope = read_json(ROOT / "configs" / f"{MODEL_KEY}_pruning_scope.json")
wanda = read_json(BASE / "wanda_s20_seed42" / "pruning_report.json")

assert scope["model"] == wanda["model"] == "Qwen/Qwen2.5-1.5B"
assert scope["revision"] == wanda["revision"]
assert wanda["requested_eligible_sparsity"] == TARGET
assert len(scope["layers"]) == len(wanda["layers"]) == 196
assert not report_path.exists(), f"A completed report already exists: {report_path}"

# Match Wanda's pruning budget in every layer and every output row.
wanda_layers = {entry["name"]: entry for entry in wanda["layers"]}
expected_total = 0
for entry in scope["layers"]:
    rows, cols = entry["shape"]
    reference = wanda_layers[entry["name"]]
    k = int(TARGET * cols)
    assert reference["shape"] == [rows, cols]
    assert reference["selected_per_row"] == k
    assert reference["selected"] == rows * k
    expected_total += rows * k
assert expected_total == wanda["selected_weights"] == 261_918_720

# Release the previous model and start this comparison from dense weights.
helper_env.pop("model", None)
for variable in ("model", "blocks", "weight"):
    globals().pop(variable, None)
gc.collect()
torch.cuda.empty_cache()

print("Loading original dense Qwen2.5-1.5B...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    scope["model"],
    revision=scope["revision"],
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
).eval()
helper_env["model"] = model

for entry in scope["layers"]:
    weight = model.get_submodule(entry["name"]).weight
    assert list(weight.shape) == entry["shape"]
    zeros = weight.numel() - torch.count_nonzero(weight).item()
    assert zeros == entry["initial_zeros"], f"Dense check failed: {entry['name']}"
del weight
print("Dense starting weights verified across 196 eligible layers.", flush=True)

DEST.mkdir(parents=True, exist_ok=True)
mask_path.parent.mkdir(parents=True, exist_ok=True)
model._compression_run_id = RUN + "_in_progress"
packed_masks = {}
layer_info = []
selected_total = 0
actual_zeros_total = 0

torch.cuda.synchronize(DEVICE)
torch.cuda.reset_peak_memory_stats(DEVICE)
started = time.perf_counter()

with torch.inference_mode():
    for index, entry in enumerate(scope["layers"], start=1):
        name = entry["name"]
        weight = model.get_submodule(name).weight
        rows, cols = weight.shape
        k = wanda_layers[name]["selected_per_row"]
        packed = np.empty((rows, (cols + 7) // 8), dtype=np.uint8)

        # Stable sorting resolves equal magnitudes by original column order.
        for begin in range(0, rows, 128):
            end = min(begin + 128, rows)
            chunk = weight[begin:end]
            indices = torch.argsort(chunk.abs(), dim=1, stable=True)[:, :k]
            mask = torch.zeros_like(chunk, dtype=torch.bool)
            mask.scatter_(1, indices, True)
            chunk.masked_fill_(mask, 0)
            packed[begin:end] = np.packbits(
                mask.cpu().numpy(), axis=1, bitorder="little"
            )

        selected = rows * k
        actual_zeros = weight.numel() - torch.count_nonzero(weight).item()
        assert selected <= actual_zeros <= selected + entry["initial_zeros"], name
        selected_total += selected
        actual_zeros_total += actual_zeros
        packed_masks[name] = packed
        layer_info.append({
            "name": name,
            "shape": [rows, cols],
            "selected_per_row": k,
            "selected": selected,
            "actual_zeros": actual_zeros,
        })

        if index % 49 == 0:
            print(f"  {index}/196 layers pruned", flush=True)

torch.cuda.synchronize(DEVICE)
elapsed = time.perf_counter() - started
peak_gib = torch.cuda.max_memory_allocated(DEVICE) / 2**30
eligible = scope["eligible_weights"]
assert selected_total == expected_total

temporary = mask_path.with_suffix(".npz.tmp")
with temporary.open("wb") as f:
    np.savez_compressed(f, **packed_masks)
with np.load(temporary, allow_pickle=False) as saved:
    assert set(saved.files) == set(packed_masks)
    for name, packed in packed_masks.items():
        assert np.array_equal(saved[name], packed), f"Saved mask mismatch: {name}"
temporary.replace(mask_path)
del packed_masks

with mask_path.open("rb") as f:
    mask_hash = hashlib.file_digest(f, "sha256").hexdigest()

report = {
    "status": "completed",
    "run_id": RUN,
    "model": scope["model"],
    "revision": scope["revision"],
    "method": "row-wise magnitude pruning",
    "calibration_seed": None,
    "calibration_sha256": None,
    "requested_eligible_sparsity": TARGET,
    "eligible_weights": eligible,
    "selected_weights": selected_total,
    "selected_mask_fraction": selected_total / eligible,
    "actual_eligible_sparsity": actual_zeros_total / eligible,
    "pruning_seconds_excluding_mask_save": elapsed,
    "peak_allocated_GiB": peak_gib,
    "mask_sha256": mask_hash,
    "mask_format": wanda["mask_format"],
    "layers": layer_info,
}
save_json(report_path, report)
model._compression_run_id = RUN

print("\nMAGNITUDE 1.5B — 20% READY FOR EVALUATION")
print(f"Selected weights: {selected_total:,}/{eligible:,}")
print(f"Actual eligible sparsity: {100 * actual_zeros_total / eligible:.6f}%")
print(f"Pruning and mask preparation: {elapsed:.2f} seconds")
print(f"Peak allocated GPU memory: {peak_gib:.3f} GiB")
print(f"Report: {report_path}")
print(f"Masks: {mask_path}")


# %% Cell 32 — Qwen2.5-1.5B, magnitude 20%, evaluations 105–108

import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path("/kaggle/working/wanda_qwen_final")
BASE = ROOT / "results" / "qwen2_5_1_5b"
RUN = "magnitude_s20"
DEST = BASE / RUN

# Cell 24's evaluators use RUN, DEST, run_info, and the current model.
assert getattr(model, "_compression_run_id", None) == RUN, (
    "Expected the magnitude-20% model loaded by Cell 31."
)
assert helper_env["model"] is model and helper_env["tokenizer"] is tokenizer
assert (WINDOW, STRIDE) == (2048, 1024)
model.eval()

pruning = read_json(DEST / "pruning_report.json")
assert pruning["status"] == "completed" and pruning["run_id"] == RUN
assert pruning["method"] == "row-wise magnitude pruning"
assert pruning["revision"] == input_check["model_revision"]
assert pruning["requested_eligible_sparsity"] == 0.20
assert pruning["selected_weights"] == 261_918_720
assert pruning["calibration_seed"] is None and pruning["calibration_sha256"] is None

mask_path = ROOT / "data" / "pruning_masks" / f"qwen2_5_1_5b_{RUN}.npz"
with mask_path.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == pruning["mask_sha256"]

run_info = {
    "model": pruning["model"],
    "revision": pruning["revision"],
    "method": RUN,
    "calibration_seed": None,
    "calibration_sha256": None,
    "pruning_mask_sha256": pruning["mask_sha256"],
}
tasks = {
    "arc_easy": ("arc_easy_test", 2376),
    "arc_challenge": ("arc_challenge_test", 1172),
    "hellaswag": ("hellaswag_validation_2000", 2000),
}

print(f"Verified {RUN}. Running WikiText-2...", flush=True)
wiki = evaluate_wiki()
print(f"WikiText-2 perplexity: {wiki['perplexity']:.4f} "
      f"({wiki['perplexity_relative_change_percent']:+.2f}% vs dense)",
      flush=True)

for task, (dataset, count) in tasks.items():
    result = evaluate_mc(task, dataset, count)
    print(
        f"{task} complete | raw {100 * result['accuracy']:.2f}% "
        f"({result['raw_change_percentage_points']:+.2f} pp vs dense) | "
        f"character-normalized {100 * result['accuracy_char_normalized']:.2f}% "
        f"({result['normalized_change_percentage_points']:+.2f} pp vs dense)",
        flush=True,
    )

print("\nALL FOUR MAGNITUDE-20% BENCHMARKS COMPLETE — 108/128")

# Paired question-level analysis of magnitude vs dense.
paired_accuracy_analysis(BASE, RUN)

# Descriptive comparison using the three-seed Wanda summary from Cell 30.
wanda_path = ROOT / "results" / "summaries" / "wanda_both_models_three_seed_comparison.csv"
wanda_table = pd.read_csv(wanda_path)
wanda20 = wanda_table.loc[
    (wanda_table["model"] == "Qwen2.5-1.5B")
    & (wanda_table["target_eligible_sparsity_pct"] == 20)
].set_index(["benchmark", "metric"])
assert len(wanda20) == 7 and wanda20.index.is_unique

benchmarks = [
    ("WikiText-2", "wikitext2_test", ("perplexity",)),
    ("ARC-Easy", "arc_easy_test", ("accuracy", "accuracy_char_normalized")),
    ("ARC-Challenge", "arc_challenge_test", ("accuracy", "accuracy_char_normalized")),
    ("HellaSwag", "hellaswag_validation_2000", ("accuracy", "accuracy_char_normalized")),
]

rows = []
for benchmark, dataset, metrics in benchmarks:
    magnitude = read_json(DEST / f"{dataset}.json")["summary"]
    for metric in metrics:
        reference = wanda20.loc[(benchmark, metric)]
        scale = 1 if metric == "perplexity" else 100
        magnitude_value = scale * magnitude[metric]
        wanda_value = float(reference["seed_mean"])
        rows.append({
            "benchmark": benchmark,
            "metric": metric,
            "dense": float(reference["dense"]),
            "magnitude20": magnitude_value,
            "wanda20_mean": wanda_value,
            "wanda_minus_magnitude": wanda_value - magnitude_value,
            "difference_unit": "PPL" if metric == "perplexity" else "percentage points",
        })

comparison = pd.DataFrame(rows)
summary_dir = BASE / "summaries"
summary_dir.mkdir(parents=True, exist_ok=True)
comparison_path = summary_dir / "magnitude_s20_vs_wanda_s20.csv"
comparison.to_csv(comparison_path, index=False)

print("\nQWEN2.5-1.5B — DENSE VS MAGNITUDE 20% VS WANDA 20%")
print(comparison.round(4).to_string(index=False))
print(f"\nSaved: {comparison_path}")


# %% Cell 33 — Qwen2.5-1.5B, row-wise magnitude pruning at 30%

import gc
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = Path("/kaggle/working/wanda_qwen_final")
MODEL_KEY = "qwen2_5_1_5b"
BASE = ROOT / "results" / MODEL_KEY
RUN = "magnitude_s30"
DEST = BASE / RUN
DEVICE = torch.device("cuda:0")
TARGET = 0.30

report_path = DEST / "pruning_report.json"
mask_path = ROOT / "data" / "pruning_masks" / f"{MODEL_KEY}_{RUN}.npz"
scope = read_json(ROOT / "configs" / f"{MODEL_KEY}_pruning_scope.json")
wanda = read_json(BASE / "wanda_s30_seed42" / "pruning_report.json")

assert scope["model"] == wanda["model"] == "Qwen/Qwen2.5-1.5B"
assert scope["revision"] == wanda["revision"]
assert wanda["requested_eligible_sparsity"] == TARGET
assert len(scope["layers"]) == len(wanda["layers"]) == 196
assert not report_path.exists(), f"A completed report already exists: {report_path}"

# Verify the target independently against the saved Wanda per-row counts.
wanda_layers = {layer["name"]: layer for layer in wanda["layers"]}
expected_total = 0
for entry in scope["layers"]:
    rows, cols = entry["shape"]
    k = int(TARGET * cols)
    ref = wanda_layers[entry["name"]]
    assert ref["shape"] == [rows, cols]
    assert ref["selected_per_row"] == k and ref["selected"] == rows * k
    expected_total += rows * k
assert expected_total == wanda["selected_weights"] == 392_577_024

# Release the 20% model and load the pinned dense checkpoint.
helper_env.pop("model", None)
for variable in ("model", "blocks", "weight", "chunk", "indices", "mask"):
    globals().pop(variable, None)
gc.collect()
torch.cuda.empty_cache()

print("Loading original dense Qwen2.5-1.5B...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    scope["model"],
    revision=scope["revision"],
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
).eval()
helper_env["model"] = model

for entry in scope["layers"]:
    weight = model.get_submodule(entry["name"]).weight
    assert list(weight.shape) == entry["shape"]
    zeros = weight.numel() - torch.count_nonzero(weight).item()
    assert zeros == entry["initial_zeros"], f"Dense check failed: {entry['name']}"
del weight
print("Dense starting weights verified across all 196 eligible layers.", flush=True)

DEST.mkdir(parents=True, exist_ok=True)
mask_path.parent.mkdir(parents=True, exist_ok=True)
model._compression_run_id = RUN + "_in_progress"

packed_masks = {}
layer_info = []
selected_total = 0
actual_zeros_total = 0

torch.cuda.synchronize(DEVICE)
torch.cuda.reset_peak_memory_stats(DEVICE)
started = time.perf_counter()

with torch.inference_mode():
    for index, entry in enumerate(scope["layers"], start=1):
        name = entry["name"]
        weight = model.get_submodule(name).weight
        rows, cols = weight.shape
        k = wanda_layers[name]["selected_per_row"]
        packed = np.empty((rows, (cols + 7) // 8), dtype=np.uint8)

        for begin in range(0, rows, 128):
            end = min(begin + 128, rows)
            chunk = weight[begin:end]
            indices = torch.argsort(chunk.abs(), dim=1, stable=True)[:, :k]
            mask = torch.zeros_like(chunk, dtype=torch.bool)
            mask.scatter_(1, indices, True)
            chunk.masked_fill_(mask, 0)
            packed[begin:end] = np.packbits(
                mask.cpu().numpy(), axis=1, bitorder="little"
            )

        selected = rows * k
        actual_zeros = weight.numel() - torch.count_nonzero(weight).item()
        assert selected <= actual_zeros <= selected + entry["initial_zeros"], name
        selected_total += selected
        actual_zeros_total += actual_zeros
        packed_masks[name] = packed
        layer_info.append({
            "name": name,
            "shape": [rows, cols],
            "selected_per_row": k,
            "selected": selected,
            "actual_zeros": actual_zeros,
        })
        if index % 49 == 0:
            print(f"  {index}/196 layers pruned", flush=True)

torch.cuda.synchronize(DEVICE)
elapsed = time.perf_counter() - started
peak_gib = torch.cuda.max_memory_allocated(DEVICE) / 2**30
eligible = scope["eligible_weights"]
assert selected_total == expected_total

temporary = mask_path.with_suffix(".npz.tmp")
with temporary.open("wb") as f:
    np.savez_compressed(f, **packed_masks)
with np.load(temporary, allow_pickle=False) as saved:
    assert set(saved.files) == set(packed_masks)
    for name, packed in packed_masks.items():
        assert np.array_equal(saved[name], packed), f"Saved mask mismatch: {name}"
temporary.replace(mask_path)
del packed_masks

with mask_path.open("rb") as f:
    mask_hash = hashlib.file_digest(f, "sha256").hexdigest()

report = {
    "status": "completed",
    "run_id": RUN,
    "model": scope["model"],
    "revision": scope["revision"],
    "method": "row-wise magnitude pruning",
    "calibration_seed": None,
    "calibration_sha256": None,
    "requested_eligible_sparsity": TARGET,
    "eligible_weights": eligible,
    "selected_weights": selected_total,
    "selected_mask_fraction": selected_total / eligible,
    "actual_eligible_sparsity": actual_zeros_total / eligible,
    "pruning_seconds_excluding_mask_save": elapsed,
    "peak_allocated_GiB": peak_gib,
    "mask_sha256": mask_hash,
    "mask_format": wanda["mask_format"],
    "layers": layer_info,
}
save_json(report_path, report)
model._compression_run_id = RUN

print("\nMAGNITUDE 1.5B — 30% READY FOR EVALUATION")
print(f"Selected weights: {selected_total:,}/{eligible:,}")
print(f"Actual eligible sparsity: {100 * actual_zeros_total / eligible:.6f}%")
print(f"Pruning and mask preparation: {elapsed:.2f} seconds")
print(f"Peak allocated GPU memory: {peak_gib:.3f} GiB")
print(f"Report: {report_path}")
print(f"Masks: {mask_path}")


# %% Cell 34 — Qwen2.5-1.5B, magnitude 30%, evaluations 109–112

import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path("/kaggle/working/wanda_qwen_final")
BASE = ROOT / "results" / "qwen2_5_1_5b"
RUN = "magnitude_s30"
DEST = BASE / RUN

# Cell 24's evaluators read RUN, DEST, and run_info at call time.
assert getattr(model, "_compression_run_id", None) == RUN, (
    "Expected the magnitude-30% model loaded by Cell 33."
)
assert helper_env["model"] is model and helper_env["tokenizer"] is tokenizer
assert (WINDOW, STRIDE) == (2048, 1024)
model.eval()

pruning = read_json(DEST / "pruning_report.json")
assert pruning["status"] == "completed" and pruning["run_id"] == RUN
assert pruning["method"] == "row-wise magnitude pruning"
assert pruning["revision"] == input_check["model_revision"]
assert pruning["requested_eligible_sparsity"] == 0.30
assert pruning["selected_weights"] == 392_577_024
assert pruning["calibration_seed"] is None and pruning["calibration_sha256"] is None

mask_path = ROOT / "data" / "pruning_masks" / f"qwen2_5_1_5b_{RUN}.npz"
with mask_path.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == pruning["mask_sha256"]

run_info = {
    "model": pruning["model"],
    "revision": pruning["revision"],
    "method": RUN,
    "calibration_seed": None,
    "calibration_sha256": None,
    "pruning_mask_sha256": pruning["mask_sha256"],
}

# Load the matched Wanda results before starting the GPU work.
wanda_path = ROOT / "results" / "summaries" / "wanda_both_models_three_seed_comparison.csv"
wanda_table = pd.read_csv(wanda_path)
wanda30 = wanda_table.loc[
    (wanda_table["model"] == "Qwen2.5-1.5B")
    & (wanda_table["target_eligible_sparsity_pct"] == 30)
].set_index(["benchmark", "metric"])
assert len(wanda30) == 7 and wanda30.index.is_unique

print(f"Verified {RUN}. Running WikiText-2...", flush=True)
wiki = evaluate_wiki()
print(
    f"WikiText-2 perplexity: {wiki['perplexity']:.4f} "
    f"({wiki['perplexity_relative_change_percent']:+.2f}% vs dense)",
    flush=True,
)

tasks = {
    "arc_easy": ("arc_easy_test", 2376),
    "arc_challenge": ("arc_challenge_test", 1172),
    "hellaswag": ("hellaswag_validation_2000", 2000),
}
for task, (dataset, count) in tasks.items():
    result = evaluate_mc(task, dataset, count)
    print(
        f"{task} complete | raw {100 * result['accuracy']:.2f}% "
        f"({result['raw_change_percentage_points']:+.2f} pp vs dense) | "
        f"character-normalized {100 * result['accuracy_char_normalized']:.2f}% "
        f"({result['normalized_change_percentage_points']:+.2f} pp vs dense)",
        flush=True,
    )

print("\nALL FOUR MAGNITUDE-30% BENCHMARKS COMPLETE — 112/128")

# Question-level paired intervals compare magnitude pruning against dense.
paired_accuracy_analysis(BASE, RUN)

# Descriptive comparison of magnitude vs the three-seed Wanda mean.
benchmarks = [
    ("WikiText-2", "wikitext2_test", ("perplexity",)),
    ("ARC-Easy", "arc_easy_test", ("accuracy", "accuracy_char_normalized")),
    ("ARC-Challenge", "arc_challenge_test", ("accuracy", "accuracy_char_normalized")),
    ("HellaSwag", "hellaswag_validation_2000", ("accuracy", "accuracy_char_normalized")),
]
rows = []
for benchmark, dataset, metrics in benchmarks:
    magnitude = read_json(DEST / f"{dataset}.json")["summary"]
    for metric in metrics:
        reference = wanda30.loc[(benchmark, metric)]
        scale = 1 if metric == "perplexity" else 100
        magnitude_value = scale * magnitude[metric]
        wanda_value = float(reference["seed_mean"])
        rows.append({
            "benchmark": benchmark,
            "metric": metric,
            "dense": float(reference["dense"]),
            "magnitude30": magnitude_value,
            "wanda30_mean": wanda_value,
            "wanda_minus_magnitude": wanda_value - magnitude_value,
            "difference_unit": "PPL" if metric == "perplexity" else "percentage points",
        })

comparison = pd.DataFrame(rows)
summary_dir = BASE / "summaries"
summary_dir.mkdir(parents=True, exist_ok=True)
comparison_path = summary_dir / "magnitude_s30_vs_wanda_s30.csv"
comparison.to_csv(comparison_path, index=False)

print("\nQWEN2.5-1.5B — DENSE VS MAGNITUDE 30% VS WANDA 30%")
print(comparison.round(4).to_string(index=False))
print(f"\nSaved: {comparison_path}")


# %% Cell 35 — Qwen2.5-1.5B, row-wise magnitude pruning at 50%

import gc
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = Path("/kaggle/working/wanda_qwen_final")
MODEL_KEY = "qwen2_5_1_5b"
BASE = ROOT / "results" / MODEL_KEY
RUN = "magnitude_s50"
DEST = BASE / RUN
DEVICE = torch.device("cuda:0")
TARGET = 0.50

report_path = DEST / "pruning_report.json"
mask_path = ROOT / "data" / "pruning_masks" / f"{MODEL_KEY}_{RUN}.npz"
scope = read_json(ROOT / "configs" / f"{MODEL_KEY}_pruning_scope.json")
wanda = read_json(BASE / "wanda_s50_seed42" / "pruning_report.json")

assert scope["model"] == wanda["model"] == "Qwen/Qwen2.5-1.5B"
assert scope["revision"] == wanda["revision"]
assert wanda["requested_eligible_sparsity"] == TARGET
assert len(scope["layers"]) == len(wanda["layers"]) == 196
assert not report_path.exists(), f"A completed report already exists: {report_path}"

wanda_layers = {entry["name"]: entry for entry in wanda["layers"]}
expected_total = 0
for entry in scope["layers"]:
    rows, cols = entry["shape"]
    ref = wanda_layers[entry["name"]]
    assert cols % 2 == 0 and ref["shape"] == [rows, cols]
    assert ref["selected_per_row"] == cols // 2
    assert ref["selected"] == rows * (cols // 2)
    expected_total += ref["selected"]
assert expected_total == wanda["selected_weights"] == 655_097_856

# Release the 30% model and start from the original dense checkpoint.
helper_env.pop("model", None)
for variable in ("model", "blocks", "weight", "chunk", "indices", "mask"):
    globals().pop(variable, None)
gc.collect()
torch.cuda.empty_cache()

print("Loading original dense Qwen2.5-1.5B...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    scope["model"],
    revision=scope["revision"],
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
).eval()
helper_env["model"] = model

for entry in scope["layers"]:
    weight = model.get_submodule(entry["name"]).weight
    assert list(weight.shape) == entry["shape"]
    zeros = weight.numel() - torch.count_nonzero(weight).item()
    assert zeros == entry["initial_zeros"], f"Dense check failed: {entry['name']}"
del weight
print("Dense starting weights verified across all 196 eligible layers.", flush=True)

DEST.mkdir(parents=True, exist_ok=True)
mask_path.parent.mkdir(parents=True, exist_ok=True)
model._compression_run_id = RUN + "_in_progress"
packed_masks = {}
layer_info = []
selected_total = 0
actual_zeros_total = 0

torch.cuda.synchronize(DEVICE)
torch.cuda.reset_peak_memory_stats(DEVICE)
started = time.perf_counter()

with torch.inference_mode():
    for index, entry in enumerate(scope["layers"], start=1):
        name = entry["name"]
        weight = model.get_submodule(name).weight
        rows, cols = weight.shape
        k = cols // 2
        packed = np.empty((rows, (cols + 7) // 8), dtype=np.uint8)

        for begin in range(0, rows, 128):
            end = min(begin + 128, rows)
            chunk = weight[begin:end]
            indices = torch.argsort(chunk.abs(), dim=1, stable=True)[:, :k]
            mask = torch.zeros_like(chunk, dtype=torch.bool)
            mask.scatter_(1, indices, True)
            chunk.masked_fill_(mask, 0)
            packed[begin:end] = np.packbits(
                mask.cpu().numpy(), axis=1, bitorder="little"
            )

        selected = rows * k
        actual_zeros = weight.numel() - torch.count_nonzero(weight).item()
        assert selected <= actual_zeros <= selected + entry["initial_zeros"], name
        selected_total += selected
        actual_zeros_total += actual_zeros
        packed_masks[name] = packed
        layer_info.append({
            "name": name,
            "shape": [rows, cols],
            "selected_per_row": k,
            "selected": selected,
            "actual_zeros": actual_zeros,
        })

        if index % 49 == 0:
            print(f"  {index}/196 layers pruned", flush=True)

torch.cuda.synchronize(DEVICE)
elapsed = time.perf_counter() - started
peak_gib = torch.cuda.max_memory_allocated(DEVICE) / 2**30
eligible = scope["eligible_weights"]
assert selected_total == expected_total

temporary = mask_path.with_suffix(".npz.tmp")
with temporary.open("wb") as f:
    np.savez_compressed(f, **packed_masks)
with np.load(temporary, allow_pickle=False) as saved:
    assert set(saved.files) == set(packed_masks)
    for name, packed in packed_masks.items():
        assert np.array_equal(saved[name], packed), f"Saved mask mismatch: {name}"
temporary.replace(mask_path)
del packed_masks

with mask_path.open("rb") as f:
    mask_hash = hashlib.file_digest(f, "sha256").hexdigest()

report = {
    "status": "completed",
    "run_id": RUN,
    "model": scope["model"],
    "revision": scope["revision"],
    "method": "row-wise magnitude pruning",
    "calibration_seed": None,
    "calibration_sha256": None,
    "requested_eligible_sparsity": TARGET,
    "eligible_weights": eligible,
    "selected_weights": selected_total,
    "selected_mask_fraction": selected_total / eligible,
    "actual_eligible_sparsity": actual_zeros_total / eligible,
    "pruning_seconds_excluding_mask_save": elapsed,
    "peak_allocated_GiB": peak_gib,
    "mask_sha256": mask_hash,
    "mask_format": wanda["mask_format"],
    "layers": layer_info,
}
save_json(report_path, report)
model._compression_run_id = RUN

print("\nMAGNITUDE 1.5B — 50% READY FOR EVALUATION")
print(f"Selected weights: {selected_total:,}/{eligible:,}")
print(f"Actual eligible sparsity: {100 * actual_zeros_total / eligible:.6f}%")
print(f"Pruning and mask preparation: {elapsed:.2f} seconds")
print(f"Peak allocated GPU memory: {peak_gib:.3f} GiB")
print(f"Report: {report_path}")
print(f"Masks: {mask_path}")


# %% Cell 36 — Qwen2.5-1.5B, magnitude 50%, evaluations 113–116

import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path("/kaggle/working/wanda_qwen_final")
BASE = ROOT / "results" / "qwen2_5_1_5b"
RUN = "magnitude_s50"
DEST = BASE / RUN

# Cell 24's scorers use the loaded model and these run-specific globals.
assert getattr(model, "_compression_run_id", None) == RUN, (
    "Expected the magnitude-50% model loaded by Cell 35."
)
assert helper_env["model"] is model and helper_env["tokenizer"] is tokenizer
assert (WINDOW, STRIDE) == (2048, 1024)
model.eval()

pruning = read_json(DEST / "pruning_report.json")
assert pruning["status"] == "completed" and pruning["run_id"] == RUN
assert pruning["method"] == "row-wise magnitude pruning"
assert pruning["revision"] == input_check["model_revision"]
assert pruning["requested_eligible_sparsity"] == 0.50
assert pruning["selected_weights"] == 655_097_856
assert pruning["actual_eligible_sparsity"] == 0.50
assert pruning["calibration_seed"] is None and pruning["calibration_sha256"] is None

mask_path = ROOT / "data" / "pruning_masks" / f"qwen2_5_1_5b_{RUN}.npz"
with mask_path.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == pruning["mask_sha256"]

run_info = {
    "model": pruning["model"],
    "revision": pruning["revision"],
    "method": RUN,
    "calibration_seed": None,
    "calibration_sha256": None,
    "pruning_mask_sha256": pruning["mask_sha256"],
}

# Verify the Wanda comparison table before starting the benchmarks.
wanda_path = ROOT / "results" / "summaries" / "wanda_both_models_three_seed_comparison.csv"
wanda_table = pd.read_csv(wanda_path)
wanda_reference = wanda_table.loc[
    wanda_table["model"] == "Qwen2.5-1.5B"
].set_index(["target_eligible_sparsity_pct", "benchmark", "metric"])
assert len(wanda_reference) == 21 and wanda_reference.index.is_unique

print(f"Verified {RUN}. Running WikiText-2...", flush=True)
wiki = evaluate_wiki()
print(
    f"WikiText-2 perplexity: {wiki['perplexity']:.4f} "
    f"({wiki['perplexity_relative_change_percent']:+.2f}% vs dense)",
    flush=True,
)

tasks = {
    "arc_easy": ("arc_easy_test", 2376),
    "arc_challenge": ("arc_challenge_test", 1172),
    "hellaswag": ("hellaswag_validation_2000", 2000),
}
for task, (dataset, count) in tasks.items():
    result = evaluate_mc(task, dataset, count)
    print(
        f"{task} complete | raw {100 * result['accuracy']:.2f}% "
        f"({result['raw_change_percentage_points']:+.2f} pp vs dense) | "
        f"character-normalized {100 * result['accuracy_char_normalized']:.2f}% "
        f"({result['normalized_change_percentage_points']:+.2f} pp vs dense)",
        flush=True,
    )

print("\nALL FOUR MAGNITUDE-50% BENCHMARKS COMPLETE — 116/128")

# Paired question-level intervals for magnitude 50% against dense.
paired_accuracy_analysis(BASE, RUN)

# Descriptive comparison of magnitude vs the three-seed Wanda mean.
benchmarks = [
    ("WikiText-2", "wikitext2_test", ("perplexity",)),
    ("ARC-Easy", "arc_easy_test", ("accuracy", "accuracy_char_normalized")),
    ("ARC-Challenge", "arc_challenge_test", ("accuracy", "accuracy_char_normalized")),
    ("HellaSwag", "hellaswag_validation_2000", ("accuracy", "accuracy_char_normalized")),
]
rows = []
for level in (20, 30, 50):
    run_name = f"magnitude_s{level}"
    for benchmark, dataset, metrics in benchmarks:
        saved = read_json(BASE / run_name / f"{dataset}.json")
        assert saved["run_spec"]["method"] == run_name
        for metric in metrics:
            reference = wanda_reference.loc[(level, benchmark, metric)]
            scale = 1 if metric == "perplexity" else 100
            magnitude_value = scale * saved["summary"][metric]
            wanda_value = float(reference["seed_mean"])
            rows.append({
                "target_eligible_sparsity_pct": level,
                "benchmark": benchmark,
                "metric": metric,
                "dense": float(reference["dense"]),
                "magnitude": magnitude_value,
                "wanda_mean": wanda_value,
                "wanda_seed_sample_sd": float(reference["seed_sample_sd"]),
                "wanda_minus_magnitude": wanda_value - magnitude_value,
                "difference_unit": "PPL" if metric == "perplexity" else "percentage points",
            })

comparison = pd.DataFrame(rows)
summary_dir = BASE / "summaries"
summary_dir.mkdir(parents=True, exist_ok=True)
comparison_path = summary_dir / "magnitude_vs_wanda_all_sparsities.csv"
comparison.to_csv(comparison_path, index=False)

print("\nQWEN2.5-1.5B — DENSE VS MAGNITUDE 50% VS WANDA 50%")
display_cols = [
    "benchmark", "metric", "dense", "magnitude",
    "wanda_mean", "wanda_minus_magnitude", "difference_unit",
]
print(comparison.loc[
    comparison["target_eligible_sparsity_pct"] == 50, display_cols
].round(4).to_string(index=False))
print(f"\nSaved all 21 comparison rows: {comparison_path}")


# %% Cell 37 — Inspect the saved 0.5B GPTQ implementation and calibration settings

import ast
import json
import shutil
from pathlib import Path

backup = Path(eval_dir).parent.parent
scripts_dir = backup / "scripts"
report_path = (
    backup / "results" / "qwen2_5_0_5b"
    / "gptq_w4_seed42" / "quantization_report.json"
)
assert report_path.is_file(), f"Missing 0.5B GPTQ report: {report_path}"
report = json.loads(report_path.read_text(encoding="utf-8"))

def compact(value):
    """Keep scalar settings visible without printing per-layer arrays."""
    if isinstance(value, dict):
        if len(value) > 40:
            return f"<dictionary with {len(value)} entries>"
        return {key: compact(item) for key, item in value.items()}
    if isinstance(value, list):
        if len(value) <= 12 and all(
            isinstance(item, (str, int, float, bool, type(None))) for item in value
        ):
            return value
        return f"<list with {len(value)} entries>"
    return value

print("0.5B GPTQ SEED-42 REPORT")
print(json.dumps(compact(report), indent=2))

# Search file contents as well as names so a generically named helper is visible.
candidates = []
for path in sorted(scripts_dir.rglob("*.py")):
    source = path.read_text(encoding="utf-8")
    if "gptq" in path.name.lower() or "gptq" in source.lower():
        candidates.append((path, source))

print("\nGPTQ-RELATED SCRIPTS")
for path, source in candidates:
    print(f"  {path.relative_to(backup)} ({len(source.splitlines())} lines)")

# Show the seed-42 quantization driver and shared GPTQ helpers.
# Other seeds, evaluation scripts, and the one-layer pilot are listed above.
shown = 0
for path, source in candidates:
    name = path.name.lower()
    if any(word in name for word in ("seed43", "seed44", "evaluation", "pilot")):
        continue
    try:
        tree = ast.parse(source)
    except SyntaxError:
        print(f"\nCould not parse {path.name} as a standalone Python script.")
        continue

    functions = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    relevant = [
        node for node in functions
        if any(word in node.name.lower() for word in (
            "gptq", "quant", "hessian", "pack", "unpack", "dequant",
            "calibrat", "capture", "replay",
        ))
    ]
    if "gptq" not in name and not relevant:
        continue

    shown += 1
    print(f"\n--- {path.relative_to(backup)} ---")
    print("Defined functions/classes:", ", ".join(n.name for n in functions))
    # For the seed-42 driver, include top-level settings and execution order.
    if "seed42" in name and "gptq" in name:
        print(source)
    else:
        for node in relevant:
            print(ast.get_source_segment(source, node))
            print()

if not shown:
    print("\nNo standalone GPTQ implementation identified by this scan.")
    print("Available script names:", sorted(p.name for p in scripts_dir.rglob("*.py")))

free_gib = shutil.disk_usage("/kaggle/working").free / 2**30
print(f"\nFree working storage: {free_gib:.2f} GiB")
print("Inspection complete. Project count: 116/128.")


# %% Cell 38 — Qwen2.5-1.5B, GPTQ 4-bit, C4 seed 42

import gc
import hashlib
from pathlib import Path

import torch

ROOT = Path("/kaggle/working/wanda_qwen_final")
BASE = ROOT / "results" / "qwen2_5_1_5b"
RUN = "gptq_w4_seed42"
DEST = BASE / RUN
PACK_DIR = ROOT / "data" / "quantized" / "qwen2_5_1_5b" / RUN

backup_root = Path(eval_dir).parent.parent
source_path = backup_root / "scripts" / "gptq_w4_seed42_cell.py"
adapter_path = backup_root / "scripts" / "qwen_block_adapter.py"
old_report = read_json(
    backup_root / "results" / "qwen2_5_0_5b" / RUN / "quantization_report.json"
)
scope = read_json(ROOT / "configs" / "qwen2_5_1_5b_pruning_scope.json")
cal_path = Path(eval_dir).parent / "calibration" / "c4_seed_42.json"

def sha256_path(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

assert torch.cuda.is_available(), "Enable the T4 GPU before running this cell."
assert not (DEST / "quantization_report.json").exists(), (
    f"Seed 42 already has a completed report in {DEST}. "
    "Use its packed checkpoint for evaluation."
)
assert old_report["status"] == "completed"
assert sha256_path(source_path) == old_report["implementation_sha256"]
assert sha256_path(adapter_path) == old_report["adapter_sha256"]
assert sha256_path(cal_path) == old_report["calibration_sha256"]
assert scope["model"] == "Qwen/Qwen2.5-1.5B"
assert scope["revision"] == "8faed761d45a263340a0528343f099c05c9a4323"
assert scope["eligible_weights"] == 1_310_195_712
assert len(scope["layers"]) == 196
print("Original GPTQ implementation, adapter, and seed-42 calibration verified.")

# Adapt only the model identity, paths, model-size checks, and source recording.
# Exact-match checks stop the cell if the saved driver differs from the inspected one.
source = source_path.read_text(encoding="utf-8")
driver_path = ROOT / "scripts" / "qwen2_5_1_5b_gptq_w4_seed42.py"
driver_path.parent.mkdir(parents=True, exist_ok=True)

edits = [
    ('# FULL GPTQ — Qwen2.5-0.5B', '# FULL GPTQ — Qwen2.5-1.5B'),
    ('"results/qwen2_5_0_5b"', '"results/qwen2_5_1_5b"'),
    ('"data/quantized" / RUN_ID', '"data/quantized/qwen2_5_1_5b" / RUN_ID'),
    ('"configs/qwen2_5_0_5b_revision.json"', '"configs/qwen2_5_1_5b_revision.json"'),
    ('"Qwen/Qwen2.5-0.5B"', '"Qwen/Qwen2.5-1.5B"'),
    ('060db6499f32faf8b98477b0a26969ef7d8b9987', scope["revision"]),
    ('ROOT / "data/calibration/c4_seed_42.json"', f'Path({str(cal_path)!r})'),
    ('ROOT / "scripts/qwen_block_adapter.py"', f'Path({str(adapter_path)!r})'),
    ('get_ipython().history_manager.input_hist_raw[-1]',
     'Path(__file__).read_text(encoding="utf-8")'),
    ('(ROOT / "scripts" / f"{RUN_ID}_cell.py").write_text(cell_source, encoding="utf-8")',
     '# The model-specific driver was saved before execution.'),
    ('opts = dict(revision=record["revision"], cache_dir=str(ROOT / "model_cache"))',
     'opts = dict(revision=record["revision"])'),
    ('== 494032768', '== 1543714304'),
    ('len(blocks) == 24 and total_weights == 357826560',
     'len(blocks) == 28 and total_weights == 1310195712'),
    ('"quantized_projections": 168', '"quantized_projections": 196'),
]
for old, new in edits:
    assert source.count(old) == 1, f"Expected exactly one match for: {old}"
    source = source.replace(old, new, 1)

# Compile before releasing the current model. Preserve an existing driver's
# identity so an interrupted run can safely reuse its completed blocks.
compiled = compile(source, str(driver_path), "exec")
if driver_path.exists():
    assert driver_path.read_text(encoding="utf-8") == source, (
        "Existing 1.5B driver differs. Check it before reusing its checkpoints."
    )
else:
    driver_path.write_text(source, encoding="utf-8")

# The driver's own model loader starts from the pinned dense checkpoint.
# Release GPU references held by the previous evaluator and pruning cells.
helper_env.pop("model", None)
for name in (
    "model", "blocks", "block", "layer", "module", "weight",
    "chunk", "indices", "mask", "restored", "gptq_env",
):
    globals().pop(name, None)
gc.collect()
torch.cuda.empty_cache()

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Starting {RUN} on the original dense Qwen2.5-1.5B...", flush=True)

# Isolate the driver's variables from the notebook's benchmark helpers.
gptq_env = {"__name__": "__main__", "__file__": str(driver_path)}
exec(compiled, gptq_env)

# Bind the existing scorer to the quantized-weight model for the next cell.
model = gptq_env["model"]
tokenizer = gptq_env["tokenizer"]
helper_env["model"] = model
helper_env["tokenizer"] = tokenizer

quant_report = read_json(DEST / "quantization_report.json")
assert getattr(model, "_compression_run_id", None) == RUN
assert quant_report["status"] == "completed"
assert quant_report["model"]["revision"] == scope["revision"]
assert quant_report["quantized_projections"] == 196
assert quant_report["quantized_weights"] == 1_310_195_712
assert len(quant_report["blocks"]) == 28

print("\n1.5B GPTQ 4-BIT, SEED 42 — READY FOR EVALUATION")
print(f"Verified blocks: {len(quant_report['blocks'])}/28")
print(f"Quantized weights: {quant_report['quantized_weights']:,}")
print(f"Packed block files: {quant_report['packed_block_files_bytes'] / 2**30:.3f} GiB")
print(f"Peak allocated GPU memory: "
      f"{quant_report['this_execution_peak_allocated_GiB']:.3f} GiB")
print(f"Report: {DEST / 'quantization_report.json'}")


# %% Cell 39 — Evaluate Qwen2.5-1.5B GPTQ 4-bit, seed 42

import hashlib
import json
from pathlib import Path

ROOT = Path("/kaggle/working/wanda_qwen_final")
BASE = ROOT / "results" / "qwen2_5_1_5b"
RUN = "gptq_w4_seed42"
DEST = BASE / RUN
pack_dir = ROOT / "data" / "quantized" / "qwen2_5_1_5b" / RUN
report_path = DEST / "quantization_report.json"

report = json.loads(report_path.read_text(encoding="utf-8"))
assert report["status"] == "completed" and report["run_id"] == RUN
assert report["model"]["model_id"] == "Qwen/Qwen2.5-1.5B"
assert report["model"]["revision"] == "8faed761d45a263340a0528343f099c05c9a4323"
assert report["seed"] == 42 and report["bits"] == 4
assert report["calibration_sha256"] == (
    "3cd26f5c111319900449d36d7cdc5e0107b0642665dd3bd2c9c64ae93fc73254"
)
assert report["quantized_projections"] == 196
assert report["quantized_weights"] == 1_310_195_712

model = gptq_env["model"]
tokenizer = gptq_env["tokenizer"]
assert getattr(model, "_compression_run_id", None) == RUN
model.eval()

blocks = report["blocks"]
assert len(blocks) == 28 and len({b["path"] for b in blocks}) == 28
for block in blocks:
    path = pack_dir / block["path"]
    with path.open("rb") as stream:
        actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    assert actual_hash == block["sha256"], f"Packed block hash mismatch: {path.name}"

data_dir = Path(
    "/kaggle/input/datasets/omaritani10/"
    "qwen05b-quality-complete-64evals/data/evaluation"
)
tasks = {
    "arc_easy": ("arc_easy_test", 2376),
    "arc_challenge": ("arc_challenge_test", 1172),
    "hellaswag": ("hellaswag_validation_2000", 2000),
}

# Check the multiple-choice inputs before spending GPU time on WikiText-2.
for dataset_key, count in tasks.values():
    data = (data_dir / f"{dataset_key}.jsonl").read_bytes()
    dense = json.loads((BASE / f"fp16_{dataset_key}.json").read_text())
    assert hashlib.sha256(data).hexdigest() == dense["run_spec"]["dataset_sha256"]
    assert len(data.splitlines()) == count

run_info = {
    "model": report["model"]["model_id"],
    "revision": report["model"]["revision"],
    "configuration": RUN,
    "method": "GPTQ",
    "calibration_seed": report["seed"],
    "calibration_sha256": report["calibration_sha256"],
    "bits": report["bits"],
    "group_size": report["group_size"],
    "evaluation_weight_dtype": report["evaluation_weight_dtype"],
    "quantization_report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
}

# The scoring helpers may have been loaded into their own notebook namespace.
bindings = {
    "model": model, "tokenizer": tokenizer, "RUN": RUN, "BASE": BASE,
    "DEST": DEST, "data_dir": data_dir, "run_info": run_info,
}
helper_env.update(bindings)

import inspect
for scorer in (evaluate_wiki, evaluate_mc):
    inspect.unwrap(scorer).__globals__.update(bindings)

print(f"Verified {RUN}, all 28 packed blocks, and benchmark inputs.", flush=True)
print("Running WikiText-2...", flush=True)
wiki = evaluate_wiki()
print(json.dumps(wiki, indent=2), flush=True)

for task, (dataset_key, count) in tasks.items():
    result = evaluate_mc(task, dataset_key, count)
    print(f"\n{task} complete", flush=True)
    print(json.dumps(result, indent=2), flush=True)

for dataset_key in ["wikitext2_test", *(key for key, _ in tasks.values())]:
    result_path = DEST / f"{dataset_key}.json"
    assert result_path.is_file(), f"Missing evaluation file: {result_path}"
    json.loads(result_path.read_text(encoding="utf-8"))

print("\nGPTQ 1.5B 4-BIT, SEED 42 — ALL FOUR BENCHMARKS COMPLETE")
print("Project progress: 120/128 evaluations")
print("Results saved in:", DEST)


# %% Repair the adapter path expected by Cell 40
import hashlib
import json
from pathlib import Path

root = Path("/kaggle/working/wanda_qwen_final")
report_file = root / "results/qwen2_5_1_5b/gptq_w4_seed42/quantization_report.json"
expected_hash = json.loads(report_file.read_text())["adapter_sha256"]
target = root / "scripts/qwen_block_adapter.py"

def find_verified_adapter():
    # Start with the exact path used by the successful seed-42 driver.
    previous_path = globals().get("gptq_env", {}).get("adapter_path")
    candidates = [Path(previous_path)] if previous_path else []
    candidates.append(target)

    for folder in (root, Path("/kaggle/input")):
        for path in candidates:
            if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash:
                return path
        candidates = folder.rglob("*block_adapter*.py")

    for path in candidates:
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash:
            return path

    raise FileNotFoundError("Could not find an adapter matching the seed-42 report.")

source = find_verified_adapter()
target.parent.mkdir(parents=True, exist_ok=True)

if not target.exists():
    with target.open("xb") as out:
        out.write(source.read_bytes())

assert hashlib.sha256(target.read_bytes()).hexdigest() == expected_hash
print("Adapter verified against the successful seed-42 run.")
print("Source:", source)
print("Ready to rerun Cell 40.")


# %% Cell 40 — Qwen2.5-1.5B GPTQ 4-bit quantization, seed 43

import gc
import hashlib
import json
import re
from pathlib import Path

import torch

ROOT = Path("/kaggle/working/wanda_qwen_final")
BASE = ROOT / "results/qwen2_5_1_5b"
shared = Path("/kaggle/input/datasets/omaritani10/qwen05b-quality-complete-64evals")
old_run = "gptq_w4_seed42"
RUN = "gptq_w4_seed43"
DEST = BASE / RUN
report_path = DEST / "quantization_report.json"

def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

previous = json.loads((BASE / old_run / "quantization_report.json").read_text())
old_driver = ROOT / "scripts" / f"qwen2_5_1_5b_{old_run}.py"
driver_path = ROOT / "scripts" / f"qwen2_5_1_5b_{RUN}.py"
source = old_driver.read_text(encoding="utf-8")
assert hashlib.sha256(source.encode()).hexdigest() == previous["implementation_sha256"]
assert previous["model"]["revision"] == "8faed761d45a263340a0528343f099c05c9a4323"
assert previous["seed"] == 42 and previous["bits"] == 4
assert file_sha256(ROOT / "scripts/qwen_block_adapter.py") == previous["adapter_sha256"]

seed43_hash = "24b65876bab5097afa8708ec0fb47261d603c08a059dec3c8c89f5b0c57e3f9f"
calibration = next(
    (p for p in (
        ROOT / "data/calibration/c4_seed_43.json",
        shared / "data/calibration/c4_seed_43.json",
    ) if p.is_file() and file_sha256(p) == seed43_hash),
    None,
)
assert calibration is not None, "Could not locate the verified seed-43 C4 file."
if report_path.exists():
    raise RuntimeError(f"Seed 43 already has a quantization report: {report_path}")

# Adapt the verified driver. Its dense model loader and GPTQ operations stay the same.
assert old_run in source and previous["calibration_sha256"] in source
source = source.replace(old_run, RUN)
source = source.replace(previous["calibration_sha256"], seed43_hash)
source, n_paths = re.subn(
    r"(?m)^cal_path\s*=.*$", lambda _: f"cal_path = Path({str(calibration)!r})", source
)
source, n_seeds = re.subn(r'("seed"\s*:\s*)42\b', r"\g<1>43", source)
assert n_paths == 1 and n_seeds == 1, "Unexpected calibration settings in the saved driver."
source = source.replace("GPTQ SEED 42 READY", "GPTQ SEED 43 READY")
compiled_driver = compile(source, str(driver_path), "exec")

if driver_path.exists():
    assert driver_path.read_text(encoding="utf-8") == source, "Seed-43 driver differs."
else:
    driver_path.write_text(source, encoding="utf-8")

# Free references held by the previous quantization and evaluation cells.
for namespace in (gptq_env, helper_env, bindings):
    namespace.pop("model", None)
globals().pop("model", None)
gc.collect()
torch.cuda.empty_cache()

print("Seed-42 implementation and seed-43 calibration verified.", flush=True)
print("Starting 1.5B GPTQ 4-bit, seed 43...", flush=True)
gptq_env = {"__name__": "__main__", "__file__": str(driver_path)}
exec(compiled_driver, gptq_env)

report = json.loads(report_path.read_text(encoding="utf-8"))
assert report["status"] == "completed" and report["run_id"] == RUN
assert report["seed"] == 43 and report["calibration_sha256"] == seed43_hash
assert report["model"] == previous["model"]
assert report["quantized_projections"] == 196
assert report["quantized_weights"] == 1_310_195_712
assert len(report["blocks"]) == 28

model = gptq_env["model"]
tokenizer = gptq_env["tokenizer"]
assert model._compression_run_id == RUN
helper_env.update(model=model, tokenizer=tokenizer)

print("\n1.5B GPTQ 4-BIT, SEED 43 — READY FOR EVALUATION")
print("Report:", report_path)


# %% Cell 41 — Evaluate Qwen2.5-1.5B GPTQ 4-bit, seed 43

import hashlib
import inspect
import json
from pathlib import Path

ROOT = Path("/kaggle/working/wanda_qwen_final")
BASE = ROOT / "results/qwen2_5_1_5b"
RUN = "gptq_w4_seed43"
DEST = BASE / RUN
pack_dir = ROOT / "data/quantized/qwen2_5_1_5b" / RUN
report_path = DEST / "quantization_report.json"

def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

report = json.loads(report_path.read_text())
assert report["status"] == "completed" and report["run_id"] == RUN
assert report["model"]["model_id"] == "Qwen/Qwen2.5-1.5B"
assert report["model"]["revision"] == "8faed761d45a263340a0528343f099c05c9a4323"
assert report["seed"] == 43 and report["bits"] == 4 and report["group_size"] == 128
assert report["calibration_sha256"] == (
    "24b65876bab5097afa8708ec0fb47261d603c08a059dec3c8c89f5b0c57e3f9f"
)
assert report["quantized_projections"] == 196
assert report["quantized_weights"] == 1_310_195_712

model = gptq_env["model"]
tokenizer = gptq_env["tokenizer"]
assert getattr(model, "_compression_run_id", None) == RUN, "Expected the Cell 40 model."
model.eval()

blocks = report["blocks"]
assert len(blocks) == 28 and len({b["path"] for b in blocks}) == 28
for block in blocks:
    path = pack_dir / block["path"]
    assert sha256_file(path) == block["sha256"], f"Packed block mismatch: {path.name}"

data_dir = Path(
    "/kaggle/input/datasets/omaritani10/"
    "qwen05b-quality-complete-64evals/data/evaluation"
)
tasks = {
    "arc_easy": ("arc_easy_test", 2376),
    "arc_challenge": ("arc_challenge_test", 1172),
    "hellaswag": ("hellaswag_validation_2000", 2000),
}
for dataset_key, count in tasks.values():
    data = (data_dir / f"{dataset_key}.jsonl").read_bytes()
    dense = json.loads((BASE / f"fp16_{dataset_key}.json").read_text())
    assert hashlib.sha256(data).hexdigest() == dense["run_spec"]["dataset_sha256"]
    assert len(data.splitlines()) == count

run_info = {
    "model": report["model"]["model_id"],
    "revision": report["model"]["revision"],
    "configuration": RUN,
    "method": "GPTQ",
    "calibration_seed": report["seed"],
    "calibration_sha256": report["calibration_sha256"],
    "bits": report["bits"],
    "group_size": report["group_size"],
    "evaluation_weight_dtype": report["evaluation_weight_dtype"],
    "quantization_report_sha256": sha256_file(report_path),
}

# Bind the existing scorers to the seed-43 model and results folder.
bindings = {
    "model": model, "tokenizer": tokenizer, "RUN": RUN, "BASE": BASE,
    "DEST": DEST, "data_dir": data_dir, "run_info": run_info,
}
helper_env.update(bindings)
for scorer in (evaluate_wiki, evaluate_mc):
    inspect.unwrap(scorer).__globals__.update(bindings)

print(f"Verified {RUN}, all 28 packed blocks, and benchmark inputs.", flush=True)
print("Running WikiText-2...", flush=True)
wiki = evaluate_wiki()
assert wiki["configuration"] == RUN and wiki["scored_tokens"] == 299_077
print(json.dumps(wiki, indent=2), flush=True)

for task, (dataset_key, count) in tasks.items():
    result = evaluate_mc(task, dataset_key, count)
    assert result["examples"] == count
    print(f"\n{task} complete", flush=True)
    print(json.dumps(result, indent=2), flush=True)

for dataset_key in ["wikitext2_test", *(key for key, _ in tasks.values())]:
    path = DEST / f"{dataset_key}.json"
    assert path.is_file(), f"Missing evaluation file: {path.name}"
    json.loads(path.read_text())

print("\nGPTQ 1.5B 4-BIT, SEED 43 — ALL FOUR BENCHMARKS COMPLETE")
print("Project progress: 124/128 evaluations")
print("Results saved in:", DEST)


# %% Cell 42 — Qwen2.5-1.5B GPTQ 4-bit, seed 44

import gc
import hashlib
import json
import re
from pathlib import Path

import torch

ROOT = Path("/kaggle/working/wanda_qwen_final")
BASE = ROOT / "results/qwen2_5_1_5b"
shared = Path("/kaggle/input/datasets/omaritani10/qwen05b-quality-complete-64evals")
old_run = "gptq_w4_seed43"
RUN = "gptq_w4_seed44"
DEST = BASE / RUN
report_path = DEST / "quantization_report.json"

def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

previous = json.loads((BASE / old_run / "quantization_report.json").read_text())
old_driver = ROOT / "scripts" / f"qwen2_5_1_5b_{old_run}.py"
driver_path = ROOT / "scripts" / f"qwen2_5_1_5b_{RUN}.py"
source = old_driver.read_text(encoding="utf-8")

assert hashlib.sha256(source.encode()).hexdigest() == previous["implementation_sha256"]
assert previous["model"]["revision"] == "8faed761d45a263340a0528343f099c05c9a4323"
assert previous["run_id"] == old_run and previous["seed"] == 43
assert previous["bits"] == 4 and previous["group_size"] == 128

if report_path.exists():
    raise RuntimeError(f"Seed 44 already has a report. It is available at {report_path}")

seed44_hash = "9d7d578c15df1ebb046b05114702ab696c292c8dabc39169125db75955faa778"
calibration = next(
    (path for path in (
        ROOT / "data/calibration/c4_seed_44.json",
        shared / "data/calibration/c4_seed_44.json",
    ) if path.is_file() and sha256_file(path) == seed44_hash),
    None,
)
assert calibration is not None, "Could not locate the verified seed-44 C4 file."

# Reuse the adapter that the successful seed-43 driver actually loaded.
adapter_file = Path(gptq_env["adapter_path"])
assert sha256_file(adapter_file) == previous["adapter_sha256"]

assert old_run in source and previous["calibration_sha256"] in source
source = source.replace(old_run, RUN)
source = source.replace(previous["calibration_sha256"], seed44_hash)
source, path_count = re.subn(
    r"(?m)^cal_path\s*=.*$", lambda _: f"cal_path = Path({str(calibration)!r})", source
)
source, seed_count = re.subn(r'("seed"\s*:\s*)43\b', r"\g<1>44", source)
assert path_count == 1 and seed_count == 1, "Unexpected seed-43 driver layout."
source = source.replace("GPTQ SEED 43 READY", "GPTQ SEED 44 READY")
compiled_driver = compile(source, str(driver_path), "exec")

if driver_path.exists():
    assert driver_path.read_text(encoding="utf-8") == source, "Seed-44 driver differs."
else:
    driver_path.write_text(source, encoding="utf-8")

# Release the evaluated seed-43 model before loading fresh dense weights.
for namespace in (gptq_env, helper_env, bindings):
    namespace.pop("model", None)
globals().pop("model", None)
gc.collect()
torch.cuda.empty_cache()

print("Seed-43 implementation, adapter, and seed-44 calibration verified.", flush=True)
print("Starting GPTQ 4-bit, seed 44, from dense Qwen2.5-1.5B...", flush=True)
gptq_env = {"__name__": "__main__", "__file__": str(driver_path)}
exec(compiled_driver, gptq_env)

report = json.loads(report_path.read_text())
assert report["status"] == "completed" and report["run_id"] == RUN
assert report["seed"] == 44 and report["calibration_sha256"] == seed44_hash
assert report["model"] == previous["model"]
for key in ("bits", "group_size", "block_size", "damping_fraction", "activation_order"):
    assert report[key] == previous[key], f"GPTQ setting differs: {key}"
assert report["quantized_projections"] == 196
assert report["quantized_weights"] == 1_310_195_712
assert len(report["blocks"]) == 28

model = gptq_env["model"]
tokenizer = gptq_env["tokenizer"]
assert model._compression_run_id == RUN
helper_env.update(model=model, tokenizer=tokenizer)

print("\n1.5B GPTQ 4-BIT, SEED 44 — READY FOR EVALUATION")
print("Project progress: 124/128. Four seed-44 benchmarks remain.")
print("Report:", report_path)


# %% Cell 43 — Final four benchmarks: Qwen2.5-1.5B GPTQ 4-bit, seed 44

import hashlib
import inspect
import json
from pathlib import Path

ROOT = Path("/kaggle/working/wanda_qwen_final")
BASE = ROOT / "results/qwen2_5_1_5b"
RUN = "gptq_w4_seed44"
DEST = BASE / RUN
pack_dir = ROOT / "data/quantized/qwen2_5_1_5b" / RUN
report_path = DEST / "quantization_report.json"

def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

report = json.loads(report_path.read_text())
assert report["status"] == "completed" and report["run_id"] == RUN
assert report["model"]["model_id"] == "Qwen/Qwen2.5-1.5B"
assert report["model"]["revision"] == "8faed761d45a263340a0528343f099c05c9a4323"
assert report["seed"] == 44 and report["bits"] == 4 and report["group_size"] == 128
assert report["calibration_sha256"] == (
    "9d7d578c15df1ebb046b05114702ab696c292c8dabc39169125db75955faa778"
)
assert report["quantized_projections"] == 196
assert report["quantized_weights"] == 1_310_195_712

model = gptq_env["model"]
tokenizer = gptq_env["tokenizer"]
assert getattr(model, "_compression_run_id", None) == RUN, "Expected the Cell 42 model."
model.eval()

blocks = report["blocks"]
assert len(blocks) == 28 and len({b["path"] for b in blocks}) == 28
for block in blocks:
    path = pack_dir / block["path"]
    assert sha256_file(path) == block["sha256"], f"Packed block mismatch: {path.name}"

data_dir = Path(
    "/kaggle/input/datasets/omaritani10/"
    "qwen05b-quality-complete-64evals/data/evaluation"
)
tasks = {
    "arc_easy": ("arc_easy_test", 2376),
    "arc_challenge": ("arc_challenge_test", 1172),
    "hellaswag": ("hellaswag_validation_2000", 2000),
}
for dataset_key, count in tasks.values():
    data = (data_dir / f"{dataset_key}.jsonl").read_bytes()
    dense = json.loads((BASE / f"fp16_{dataset_key}.json").read_text())
    assert hashlib.sha256(data).hexdigest() == dense["run_spec"]["dataset_sha256"]
    assert len(data.splitlines()) == count

run_info = {
    "model": report["model"]["model_id"],
    "revision": report["model"]["revision"],
    "configuration": RUN,
    "method": "GPTQ",
    "calibration_seed": report["seed"],
    "calibration_sha256": report["calibration_sha256"],
    "bits": report["bits"],
    "group_size": report["group_size"],
    "evaluation_weight_dtype": report["evaluation_weight_dtype"],
    "quantization_report_sha256": sha256_file(report_path),
}

# Use the same scoring functions as seeds 42 and 43 with the seed-44 model.
bindings = {
    "model": model, "tokenizer": tokenizer, "RUN": RUN, "BASE": BASE,
    "DEST": DEST, "data_dir": data_dir, "run_info": run_info,
}
helper_env.update(bindings)
for scorer in (evaluate_wiki, evaluate_mc):
    inspect.unwrap(scorer).__globals__.update(bindings)

print(f"Verified {RUN}, all 28 packed blocks, and benchmark inputs.", flush=True)
print("Running WikiText-2...", flush=True)
wiki = evaluate_wiki()
assert wiki["configuration"] == RUN and wiki["scored_tokens"] == 299_077
print(json.dumps(wiki, indent=2), flush=True)

for task, (dataset_key, count) in tasks.items():
    result = evaluate_mc(task, dataset_key, count)
    assert result["examples"] == count
    print(f"\n{task} complete", flush=True)
    print(json.dumps(result, indent=2), flush=True)

dataset_keys = ["wikitext2_test", *(key for key, _ in tasks.values())]
for dataset_key in dataset_keys:
    path = DEST / f"{dataset_key}.json"
    assert path.is_file(), f"Missing evaluation file: {path.name}"
    json.loads(path.read_text())

print("\nGPTQ 1.5B 4-BIT, SEED 44 — ALL FOUR BENCHMARKS COMPLETE")
print("Project progress: 128/128 evaluations")
print("Results saved in:", DEST)


# %% Cell 44 — Verify 128 evaluations, summarize GPTQ, and back up the working project

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import zipfile

import pandas as pd
from IPython.display import FileLink, display

root = Path("/kaggle/working/wanda_qwen_final")
shared = Path("/kaggle/input/datasets/omaritani10/qwen05b-quality-complete-64evals")
model_dirs = {
    "Qwen2.5-0.5B": shared / "results/qwen2_5_0_5b",
    "Qwen2.5-1.5B": root / "results/qwen2_5_1_5b",
}
tasks = {
    "WikiText-2": ("wikitext2_test", 299077),
    "ARC-Easy": ("arc_easy_test", 2376),
    "ARC-Challenge": ("arc_challenge_test", 1172),
    "HellaSwag": ("hellaswag_validation_2000", 2000),
}
seeds = (42, 43, 44)
configs = (
    ["fp16"]
    + [f"wanda_s{s}_seed{k}" for s in (20, 30, 50) for k in seeds]
    + [f"magnitude_s{s}" for s in (20, 30, 50)]
    + [f"gptq_w4_seed{k}" for k in seeds]
)

def find_metrics(obj, required):
    # The two notebooks may wrap their aggregate metrics under different keys.
    if isinstance(obj, dict):
        if required.issubset(obj):
            return obj
        for value in obj.values():
            if isinstance(value, dict):
                found = find_metrics(value, required)
                if found is not None:
                    return found
    return None

scores = {}
for model_name, base in model_dirs.items():
    for config in configs:
        for task, (key, expected_count) in tasks.items():
            path = (
                base / f"fp16_{key}.json" if config == "fp16"
                else base / config / f"{key}.json"
            )
            data = json.loads(path.read_text(encoding="utf-8"))
            if task == "WikiText-2":
                metrics = find_metrics(data, {"scored_tokens", "perplexity"})
                assert metrics is not None, f"Missing perplexity metrics: {path}"
                assert metrics["scored_tokens"] == expected_count, path
                assert 0 < metrics["perplexity"] < float("inf"), path
            else:
                metrics = find_metrics(
                    data, {"examples", "accuracy", "accuracy_char_normalized"}
                )
                assert metrics is not None, f"Missing accuracy metrics: {path}"
                assert metrics["examples"] == expected_count, path
                for name in ("accuracy", "accuracy_char_normalized"):
                    assert 0 <= metrics[name] <= 1, path
            scores[model_name, config, task] = metrics
    print(f"{model_name}: 64/64 evaluation files verified", flush=True)

assert len(scores) == 128

rows = []
for model_name in model_dirs:
    for task in tasks:
        names = (
            ["perplexity"] if task == "WikiText-2"
            else ["accuracy", "accuracy_char_normalized"]
        )
        for name in names:
            scale = 1 if name == "perplexity" else 100
            dense = scores[model_name, "fp16", task][name] * scale
            values = pd.Series({
                f"seed_{k}": scores[model_name, f"gptq_w4_seed{k}", task][name] * scale
                for k in seeds
            })
            mean = values.mean()
            rows.append({
                "model": model_name, "task": task, "metric": name,
                "dense": dense, **values.to_dict(), "seed_mean": mean,
                "seed_sample_sd": values.std(ddof=1),
                "mean_change_from_dense": mean - dense,
                "change_unit": "PPL" if name == "perplexity" else "percentage points",
                "ppl_relative_change_pct": (
                    100 * (mean / dense - 1) if name == "perplexity" else None
                ),
            })

summary = pd.DataFrame(rows)
summary_dir = root / "results/summaries"
summary_dir.mkdir(parents=True, exist_ok=True)
csv_path = summary_dir / "gptq_w4_both_models_three_seed_summary.csv"
summary.to_csv(csv_path, index=False)
display(summary.round(4))
print("Summary saved:", csv_path, flush=True)

# The archive lives outside the project so it cannot include itself.
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
archive = root.parent / f"qwen15b_complete_128of128_{stamp}.zip"
partial = archive.with_suffix(".partial")
files = sorted(
    p for p in root.rglob("*")
    if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
)

def digest(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()

print(f"Backing up {len(files)} working-project files...", flush=True)
with zipfile.ZipFile(partial, "x", allowZip64=True) as z:
    for path in files:
        # Packed tensors and masks can be large. Store these directly.
        compression = (
            zipfile.ZIP_STORED if path.suffix in {".pt", ".npz", ".zip"}
            else zipfile.ZIP_DEFLATED
        )
        z.write(path, path.relative_to(root).as_posix(), compress_type=compression)

print("Checking the archived files against the originals...", flush=True)
with zipfile.ZipFile(partial) as z:
    assert len(z.namelist()) == len(files)
    for path in files:
        name = path.relative_to(root).as_posix()
        with path.open("rb") as original, z.open(name) as archived:
            assert digest(original) == digest(archived), f"Backup mismatch: {name}"

partial.rename(archive)
print(f"\nBACKUP VERIFIED — {len(files)} files | {archive.stat().st_size / 2**30:.2f} GiB")
print("128/128 evaluation files verified across both model locations.")
print("Archive:", archive)

os.chdir(archive.parent)
display(FileLink(archive.name))


# %% Check — Count the saved Qwen2.5-1.5B evaluation files

from pathlib import Path
import zipfile

working = Path("/kaggle/working")
inputs = Path("/kaggle/input")
model_key = "qwen2_5_1_5b"
tasks = (
    "wikitext2_test", "arc_easy_test",
    "arc_challenge_test", "hellaswag_validation_2000",
)
configs = (
    ["fp16"]
    + [f"wanda_s{s}_seed{k}" for s in (20, 30, 50) for k in (42, 43, 44)]
    + [f"magnitude_s{s}" for s in (20, 30, 50)]
    + [f"gptq_w4_seed{k}" for k in (42, 43, 44)]
)

def expected_files(config):
    return [
        f"fp16_{task}.json" if config == "fp16" else f"{config}/{task}.json"
        for task in tasks
    ]

def show_counts(present):
    counts = {c: sum(present(p) for p in expected_files(c)) for c in configs}
    print(f"  1.5B evaluation files present: {sum(counts.values())}/64")
    for config, count in counts.items():
        print(f"    {config}: {count}/4")

for root in (working, inputs):
    print(f"\nChecking {root}")
    if not root.exists():
        print("  Unavailable")
        continue

    folders = sorted(p for p in root.rglob(model_key)
                     if p.is_dir() and p.parent.name == "results")
    archives = sorted(p for p in root.rglob("*")
                      if p.is_file() and p.suffix.lower() in {".zip", ".partial"})

    for folder in folders:
        print(f"\nResults folder: {folder}")
        show_counts(lambda rel: (folder / rel).is_file())

    for path in archives:
        print(f"\nArchive: {path.name} ({path.stat().st_size / 2**30:.2f} GiB)")
        try:
            with zipfile.ZipFile(path) as z:
                # Read the archive index without extracting the 4 GB of data.
                marker = f"results/{model_key}/"
                members = {
                    name.split(marker, 1)[1]
                    for name in z.namelist() if marker in name
                }
                if members:
                    show_counts(members.__contains__)
                else:
                    print("  No 1.5B evaluation files listed")
        except zipfile.BadZipFile:
            print("  Archive index unreadable; check extracted result folders above.")

    if not folders and not archives:
        print("  No matching results folder or archive found.")


# %% Repair pilot — Step 1: locate and verify the inputs for rebuilding GPTQ seed 42

from pathlib import Path
import hashlib

inputs = Path("/kaggle/input")
dataset = next(
    (p for p in inputs.rglob("qwen05b-quality-complete-64evals") if p.is_dir()),
    None,
)

if dataset is None:
    print("Attach the existing Kaggle dataset: qwen05b-quality-complete-64evals")
    print("Then rerun this cell. No new upload is needed.")
else:
    expected = {
        "C4 seed-42 calibration": (
            "c4_seed_42.json",
            "3cd26f5c111319900449d36d7cdc5e0107b0642665dd3bd2c9c64ae93fc73254",
        ),
        "Qwen block adapter": (
            "qwen_block_adapter.py",
            "e793ff58c28dc9a0bdf3a2d6ee35d16e34c01c623828d415a3852f2e64cc3845",
        ),
        "Original GPTQ seed-42 implementation": (
            "*.py",
            "342817c4f9976165ada810508fcabcfd2b94088835f3f8038672e213b0899fbb",
        ),
    }

    repair_inputs = {}
    for label, (pattern, expected_hash) in expected.items():
        for path in dataset.rglob(pattern):
            if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash:
                repair_inputs[label] = path
                break
        print(f"{label}: {repair_inputs.get(label, 'MISSING')}")

    print(f"\nVerified {len(repair_inputs)}/3 recovery inputs.")


# %% Repair pilot — Step 2: rebuild Qwen2.5-1.5B GPTQ 4-bit, seed 42

from pathlib import Path
import hashlib
import torch

assert torch.cuda.is_available(), "Enable the Kaggle GPU, then rerun this cell."

root = Path("/kaggle/working/qwen15b_repair_pilot")
scripts = root / "scripts"
scripts.mkdir(parents=True, exist_ok=True)

source_path = repair_inputs["Original GPTQ seed-42 implementation"]
adapter_path = repair_inputs["Qwen block adapter"]
cal_path = repair_inputs["C4 seed-42 calibration"]

def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

assert file_hash(source_path) == "342817c4f9976165ada810508fcabcfd2b94088835f3f8038672e213b0899fbb"
assert file_hash(adapter_path) == "e793ff58c28dc9a0bdf3a2d6ee35d16e34c01c623828d415a3852f2e64cc3845"
assert file_hash(cal_path) == "3cd26f5c111319900449d36d7cdc5e0107b0642665dd3bd2c9c64ae93fc73254"

# Use the verified quantization code, updating the model, paths and scope checks.
source = source_path.read_text(encoding="utf-8")
model_id = "Qwen/Qwen2.5-1.5B"
revision = "8faed761d45a263340a0528343f099c05c9a4323"

edits = [
    ('ROOT = Path("/kaggle/working/wanda_qwen_final")',
     f"ROOT = Path({str(root)!r})"),
    ('RUN = ROOT / "results/qwen2_5_0_5b" / RUN_ID',
     'RUN = ROOT / "results/qwen2_5_1_5b" / RUN_ID'),
    ('record = read_json(ROOT / "configs/qwen2_5_0_5b_revision.json")',
     f'record = {{"model_id": "{model_id}", "revision": "{revision}"}}'),
    ('"model_id": "Qwen/Qwen2.5-0.5B",\n',
     f'"model_id": "{model_id}",\n'),
    ('"revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",',
     f'"revision": "{revision}",'),
    ('cal_path = ROOT / "data/calibration/c4_seed_42.json"',
     f"cal_path = Path({str(cal_path)!r})"),
    ('adapter_path = ROOT / "scripts/qwen_block_adapter.py"',
     f"adapter_path = Path({str(adapter_path)!r})"),
    ('cell_source = get_ipython().history_manager.input_hist_raw[-1]',
     'cell_source = Path(__file__).read_text(encoding="utf-8")'),
    ('cache_dir=str(ROOT / "model_cache")',
     'cache_dir="/kaggle/working/qwen_model_cache"'),
    ('== 494032768', '== 1543714304'),
    ('len(blocks) == 24 and total_weights == 357826560',
     'len(blocks) == 28 and total_weights == 1310195712'),
    ('"quantized_projections": 168', '"quantized_projections": 196'),
]
for old, new in edits:
    assert source.count(old) == 1, f"Unexpected driver layout at: {old}"
    source = source.replace(old, new, 1)

driver_path = scripts / "qwen2_5_1_5b_gptq_w4_seed42_rebuild.py"
compiled = compile(source, str(driver_path), "exec")
if driver_path.exists():
    assert driver_path.read_text(encoding="utf-8") == source
else:
    driver_path.write_text(source, encoding="utf-8")

print("GPU:", torch.cuda.get_device_name(0), flush=True)
print("Rebuilding Qwen2.5-1.5B GPTQ 4-bit, seed 42...", flush=True)
repair_env = {"__name__": "__main__", "__file__": str(driver_path)}
exec(compiled, repair_env)

model = repair_env["model"]
tokenizer = repair_env["tokenizer"]
report = repair_env["report"]
packed_dir = repair_env["PACK"]

assert model._compression_run_id == "gptq_w4_seed42"
assert report["model"] == {"model_id": model_id, "revision": revision}
assert report["quantized_projections"] == 196
assert report["quantized_weights"] == 1_310_195_712
assert len(report["blocks"]) == 28

print("\nSEED-42 REBUILD COMPLETE")
print("Verified blocks:", len(report["blocks"]))
print("Packed blocks:", packed_dir)
print("Exact packed size in bytes:", report["packed_block_files_bytes"])
print("Report:", repair_env["RUN"] / "quantization_report.json")


# %% Repair pilot — Step 3: verify the rebuilt GPTQ seed-42 baseline

import hashlib
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

root = Path("/kaggle/working/qwen15b_repair_pilot")
result_dir = root / "results/qwen2_5_1_5b/gptq_w4_seed42"
model = repair_env["model"]
tokenizer = repair_env["tokenizer"]
assert getattr(model, "_compression_run_id", None) == "gptq_w4_seed42"

# Locate WikiText-2 in the same attached dataset as the verified C4 file.
shared = repair_inputs["C4 seed-42 calibration"].parents[2]
wiki_path = shared / "data/evaluation/wikitext2_test.jsonl"
raw = wiki_path.read_bytes()
dataset_hash = hashlib.sha256(raw).hexdigest()
assert dataset_hash == "a26bd387e6f1d19e45ddbd7fe6fd5aef3f97f457863f0973e3327e68ac6daee8"

rows = [json.loads(line) for line in raw.splitlines()]
assert len(rows) == 4358
text = "\n\n".join(row["text"] for row in rows)
wiki_ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
assert wiki_ids.shape == (1, 299078), f"Unexpected token count: {wiki_ids.shape}"

@torch.inference_mode()
def score_repair_wikitext(model, ids):
    model.eval()
    device = next(model.parameters()).device
    window, stride = 2048, 1024
    num_tokens = ids.shape[1]
    previous_end = 0
    scored = 0
    nll_sum = 0.0
    windows = 0
    started = time.perf_counter()

    for begin in range(0, num_tokens, stride):
        end = min(begin + window, num_tokens)
        batch = ids[:, begin:end].to(device)

        # Each target is scored once. The overlap supplies preceding context.
        first_target = max(1, previous_end - begin)
        logits = model(input_ids=batch, use_cache=False).logits
        predictions = logits[0, first_target - 1:-1].float()
        targets = batch[0, first_target:]
        nll_sum += F.cross_entropy(predictions, targets, reduction="sum").item()
        scored += targets.numel()
        windows += 1
        previous_end = end
        del logits, predictions, targets, batch

        if windows % 50 == 0 or end == num_tokens:
            print(f"  {scored:,}/{num_tokens - 1:,} targets scored", flush=True)
        if end == num_tokens:
            break

    assert scored == num_tokens - 1 and windows == 292
    mean_nll = nll_sum / scored
    return {
        "window": window, "stride": stride, "windows": windows,
        "input_tokens": num_tokens, "scored_tokens": scored,
        "mean_nll": mean_nll, "perplexity": math.exp(mean_nll),
        "evaluation_seconds": time.perf_counter() - started,
    }

print("Checking the rebuilt model before repair...", flush=True)
baseline = score_repair_wikitext(model, wiki_ids)

reference_ppl = 9.886326637192731
# Pilot reproducibility tolerance: one thousandth of a perplexity point.
tolerance = 0.001
difference = abs(baseline["perplexity"] - reference_ppl)
packed_bytes = repair_env["report"]["packed_block_files_bytes"]
baseline.update({
    "configuration": "gptq_w4_seed42_before_repair",
    "dataset_sha256": dataset_hash,
    "original_perplexity": reference_ppl,
    "absolute_perplexity_difference": difference,
    "absolute_tolerance": tolerance,
    "baseline_check_passed": difference <= tolerance,
    "packed_block_bytes": packed_bytes,
    "repair_budget_bytes": packed_bytes // 100,
})

out = result_dir / "repair_baseline_check.json"
out.write_text(json.dumps(baseline, indent=2), encoding="utf-8")
print(json.dumps(baseline, indent=2))
print("Saved:", out)
assert baseline["baseline_check_passed"], "Baseline differs. Inspect before applying repairs."
print("\nREPAIR BASELINE VERIFIED")


# %% Repair pilot — Step 4: select FP16 repair rows using C4 only

from pathlib import Path
import hashlib
import json

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

pilot = Path("/kaggle/working/qwen15b_repair_pilot")
out_dir = pilot / "results/qwen2_5_1_5b/gptq_w4_seed42"
base_check = json.loads((out_dir / "repair_baseline_check.json").read_text())
assert base_check["baseline_check_passed"]

qmodel = repair_env["model"]
assert qmodel._compression_run_id == "gptq_w4_seed42"
qmodel.eval()
device = next(qmodel.parameters()).device
report = repair_env["report"]
budget = base_check["repair_budget_bytes"]

cal_path = repair_inputs["C4 seed-42 calibration"]
cal_bytes = cal_path.read_bytes()
assert hashlib.sha256(cal_bytes).hexdigest() == report["calibration_sha256"]
samples = json.loads(cal_bytes)
assert len(samples) == 128
assert all(len(s["input_ids"]) == 2048 for s in samples)

# The model weights were cached during the successful rebuild.
print("Loading the original FP16 weights on CPU for comparison...", flush=True)
dense_ref = AutoModelForCausalLM.from_pretrained(
    report["model"]["model_id"],
    revision=report["model"]["revision"],
    cache_dir="/kaggle/working/qwen_model_cache",
    local_files_only=True,
    dtype=torch.float16,
    device_map={"": "cpu"},
).eval()
dense_ref.requires_grad_(False)

# Use one canonical list of layers for all strategies and patch files.
module_names = [
    f"model.layers.{block}.{suffix}"
    for block in range(28)
    for suffix in repair_env["names"]
]
assert len(module_names) == len(set(module_names)) == 196

@torch.inference_mode()
def collect_row_scores():
    weight_scores = []
    activation_sums = []
    handles = []
    token_counts = [0] * len(module_names)
    widths = []

    def make_hook(layer_id, delta):
        def measure(module, args):
            x = args[0].reshape(-1, delta.shape[1]).float()
            # Both weights see the same input from the unrepaired GPTQ model.
            # This isolates the local output error attributable to this row.
            error = F.linear(x, delta)
            activation_sums[layer_id].add_(error.square_().sum(dim=0))
            token_counts[layer_id] += x.shape[0]
        return measure

    try:
        for layer_id, name in enumerate(module_names):
            qlayer = qmodel.get_submodule(name)
            original = dense_ref.get_submodule(name).weight
            delta = original.to(device=device, dtype=torch.float32)
            delta.sub_(qlayer.weight.detach())
            widths.append(delta.shape[1])
            weight_scores.append(delta.square().sum(dim=1).cpu().numpy())
            activation_sums.append(torch.zeros(delta.shape[0], device=device))
            handles.append(qlayer.register_forward_pre_hook(make_hook(layer_id, delta)))

        print("Measuring row errors on 262,144 C4 tokens...", flush=True)
        for i, sample in enumerate(samples, start=1):
            ids = torch.tensor([sample["input_ids"]], device=device)
            qmodel.model(input_ids=ids, use_cache=False)
            if i % 16 == 0:
                torch.cuda.synchronize()
                print(f"  {i}/128 sequences", flush=True)

        assert all(n == 262144 for n in token_counts)
        activation_scores = [
            (total / n).cpu().numpy()
            for total, n in zip(activation_sums, token_counts)
        ]
        return widths, weight_scores, activation_scores
    finally:
        for handle in handles:
            handle.remove()

widths, weight_scores, activation_scores = collect_row_scores()
torch.cuda.empty_cache()

# Budget for the actual binary patch format to be used in the next step:
# 8-byte magic + 32-byte base fingerprint + 4-byte record count.
# Each record: uint16 layer ID + uint32 row ID + the FP16 row values.
header_bytes = 44
record_bytes = np.array([6 + 2 * width for width in widths], dtype=np.int64)
row_counts = np.array([len(v) for v in weight_scores])
layer_ids = np.repeat(np.arange(len(module_names)), row_counts)
row_ids = np.concatenate([np.arange(n) for n in row_counts])
costs = record_bytes[layer_ids]

def select_ranked(scores):
    values = np.concatenate(scores).astype(np.float64)
    assert np.isfinite(values).all() and (values >= 0).all()
    # Stable ties use the canonical layer and row order.
    order = np.argsort(-(values / costs), kind="stable")
    remaining = budget - header_bytes
    selected = [[] for _ in module_names]
    min_cost = int(record_bytes.min())
    for idx in order:
        cost = int(costs[idx])
        if cost <= remaining:
            selected[layer_ids[idx]].append(int(row_ids[idx]))
            remaining -= cost
        if remaining < min_cost:
            break
    return [sorted(rows) for rows in selected]

plans = {
    "weight_error": select_ranked(weight_scores),
    "activation_error": select_ranked(activation_scores),
}

for seed in (101, 102, 103):
    rng = np.random.default_rng(seed)
    plans[f"random_{seed}"] = [
        sorted(rng.choice(n, size=len(chosen), replace=False).tolist())
        for n, chosen in zip(row_counts, plans["activation_error"])
    ]

sizes = {}
for method, selection in plans.items():
    size = header_bytes + sum(
        len(rows) * int(cost) for rows, cost in zip(selection, record_bytes)
    )
    assert size <= budget
    sizes[method] = size
    count = sum(map(len, selection))
    print(f"{method:18s} {count:,} rows | {size:,}/{budget:,} bytes")

assert all(sizes[f"random_{s}"] == sizes["activation_error"] for s in (101, 102, 103))

plan_path = out_dir / "repair_row_selections.json"
plan = {
    "base_run": "gptq_w4_seed42",
    "model": report["model"],
    "calibration_sha256": report["calibration_sha256"],
    "calibration_tokens": 262144,
    "budget_bytes": budget,
    "header_bytes": header_bytes,
    "layer_names": module_names,
    "row_widths": widths,
    "planned_patch_bytes": sizes,
    "selected_rows": plans,
}
plan_path.write_text(json.dumps(plan, separators=(",", ":")), encoding="utf-8")
print("\nREPAIR ROW SELECTION COMPLETE")
print("Saved:", plan_path)


# %% Repair pilot — Step 5: apply and evaluate the five fixed-budget repairs

import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from IPython.display import FileLink, display

run_dir = Path(
    "/kaggle/working/qwen15b_repair_pilot/results/"
    "qwen2_5_1_5b/gptq_w4_seed42"
)
trial_dir = run_dir / "repair_trials"
trial_dir.mkdir(exist_ok=True)

plan = json.loads((run_dir / "repair_row_selections.json").read_text())
base = json.loads((run_dir / "repair_baseline_check.json").read_text())
report = repair_env["report"]
qmodel = repair_env["model"]
assert base["baseline_check_passed"] and qmodel._compression_run_id == plan["base_run"]
assert report["model"] == plan["model"]
assert report["calibration_sha256"] == plan["calibration_sha256"]
assert tuple(wiki_ids.shape) == (1, 299078)

# The original dense 1.5B evaluation used the same 299,077 scored tokens.
dense_nll = 2.1130760961557904
base_nll = base["mean_nll"]
assert base_nll > dense_nll

# Bind every patch to the ordered SHA-256 hashes of the 28 packed blocks.
blocks = sorted(report["blocks"], key=lambda b: b["index"])
assert [b["index"] for b in blocks] == list(range(28))
base_id = hashlib.sha256(
    b"".join(bytes.fromhex(b["sha256"]) for b in blocks)
).digest()

names = plan["layer_names"]
widths = plan["row_widths"]
layers = [qmodel.get_submodule(name) for name in names]
magic = b"QROWFP16"
header = struct.Struct("<8s32sI")
record_header = struct.Struct("<HI")
assert header.size == plan["header_bytes"] == 44
assert all(layer.weight.shape[1] == w for layer, w in zip(layers, widths))

def write_patch(method):
    selection = plan["selected_rows"][method]
    path = trial_dir / f"{method}.bin"
    tmp = path.with_suffix(".bin.tmp")
    with tmp.open("wb") as out:
        out.write(header.pack(magic, base_id, sum(map(len, selection))))
        for lid, rows in enumerate(selection):
            if not rows:
                continue
            assert rows == sorted(set(rows))
            assert 0 <= rows[0] <= rows[-1] < layers[lid].out_features
            weight = dense_ref.get_submodule(names[lid]).weight
            values = weight.detach()[rows].cpu().numpy().astype("<f2", copy=False)
            for row, vector in zip(rows, values):
                out.write(record_header.pack(lid, row))
                out.write(vector.tobytes())
    assert tmp.stat().st_size == plan["planned_patch_bytes"][method]
    assert tmp.stat().st_size <= plan["budget_bytes"]
    tmp.replace(path)
    return path

def read_patch(path, selection):
    # Check every record against the frozen selection before touching the model.
    patches = []
    with path.open("rb") as src:
        tag, fingerprint, count = header.unpack(src.read(header.size))
        assert tag == magic and fingerprint == base_id
        assert count == sum(map(len, selection))
        for lid, rows in enumerate(selection):
            if not rows:
                continue
            values = np.empty((len(rows), widths[lid]), dtype="<f2")
            for i, row in enumerate(rows):
                assert record_header.unpack(src.read(record_header.size)) == (lid, row)
                values[i] = np.frombuffer(src.read(2 * widths[lid]), dtype="<f2")
            assert np.isfinite(values).all()
            patches.append((lid, rows, torch.from_numpy(values)))
        assert src.read(1) == b""
    return patches

@torch.inference_mode()
def evaluate_patch(patches):
    originals = []
    try:
        for lid, rows, values in patches:
            weight = layers[lid].weight
            idx = torch.tensor(rows, device=weight.device, dtype=torch.long)
            originals.append((weight, idx, weight.index_select(0, idx)))
            weight.index_copy_(0, idx, values.to(weight.device))
        return score_repair_wikitext(qmodel, wiki_ids)
    finally:
        for weight, idx, original in originals:
            weight.index_copy_(0, idx, original)
            assert torch.equal(weight.index_select(0, idx), original)

methods = ["weight_error", "activation_error", "random_101", "random_102", "random_103"]
records = []
for method in methods:
    selection = plan["selected_rows"][method]
    patch = write_patch(method)
    patch_sha = hashlib.sha256(patch.read_bytes()).hexdigest()
    result_file = trial_dir / f"{method}_wikitext2.json"

    if result_file.exists():
        result = json.loads(result_file.read_text())
        assert result["patch_sha256"] == patch_sha
        assert result["dataset_sha256"] == base["dataset_sha256"]
        assert result["baseline_mean_nll"] == base_nll
        assert result["scored_tokens"] == 299077
        print(f"Using saved result for {method}.", flush=True)
    else:
        print(f"\nEvaluating {method} | {patch.stat().st_size:,} bytes", flush=True)
        metrics = evaluate_patch(read_patch(patch, selection))
        assert metrics["scored_tokens"] == 299077
        result = {
            "method": method,
            "calibration_seed": 42,
            "rows_restored": sum(map(len, selection)),
            "patch_bytes": patch.stat().st_size,
            "patch_sha256": patch_sha,
            "dataset_sha256": base["dataset_sha256"],
            "baseline_mean_nll": base_nll,
            "dense_mean_nll": dense_nll,
            **metrics,
            "ppl_change_vs_unrepaired": metrics["perplexity"] - base["perplexity"],
            "lost_nll_recovered_pct": (
                100 * (base_nll - metrics["mean_nll"]) / (base_nll - dense_nll)
            ),
        }
        tmp = result_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
        tmp.replace(result_file)

    records.append(result)
    print(f"{method}: PPL {result['perplexity']:.5f} | "
          f"lost NLL recovered {result['lost_nll_recovered_pct']:+.2f}%",
          flush=True)

table = pd.DataFrame(records)
csv_path = trial_dir / "qwen15b_seed42_repair_results.csv"
table.to_csv(csv_path, index=False)
display(table[[
    "method", "rows_restored", "patch_bytes", "perplexity",
    "ppl_change_vs_unrepaired", "lost_nll_recovered_pct"
]].round(5))

print("\nREPAIR PILOT COMPLETE")
print(f"Unrepaired GPTQ perplexity: {base['perplexity']:.5f}")
print(f"Mean random-control perplexity: "
      f"{table.loc[table.method.str.startswith('random_'), 'perplexity'].mean():.5f}")

from IPython.utils.path import get_ipython_dir  # No notebook restart required.
old_cwd = Path.cwd()
try:
    os.chdir("/kaggle/working")
    display(FileLink(str(csv_path.relative_to("/kaggle/working"))))
finally:
    os.chdir(old_cwd)


# %% Repair replication — Fresh-session rebuild of Qwen2.5-1.5B GPTQ, seed 43

from pathlib import Path
import hashlib
import json
import torch

assert torch.cuda.is_available(), "Enable the GPU in Kaggle, then rerun this cell."

pilot = Path("/kaggle/working/qwen15b_repair_pilot")
scripts = pilot / "scripts"
scripts.mkdir(parents=True, exist_ok=True)
run_id = "gptq_w4_seed43"
run_dir = pilot / "results/qwen2_5_1_5b" / run_id

dataset = next(
    (p for p in Path("/kaggle/input").rglob("qwen05b-quality-complete-64evals")
     if p.is_dir()),
    None,
)
assert dataset is not None, "Attach qwen05b-quality-complete-64evals and rerun."

source_path = dataset / "scripts/gptq_w4_seed42_cell.py"
adapter_path = dataset / "scripts/qwen_block_adapter.py"
cal_path = dataset / "data/calibration/c4_seed_43.json"
wiki_path = dataset / "data/evaluation/wikitext2_test.jsonl"

def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

seed42_hash = "3cd26f5c111319900449d36d7cdc5e0107b0642665dd3bd2c9c64ae93fc73254"
seed43_hash = "24b65876bab5097afa8708ec0fb47261d603c08a059dec3c8c89f5b0c57e3f9f"
expected_files = {
    source_path: "342817c4f9976165ada810508fcabcfd2b94088835f3f8038672e213b0899fbb",
    adapter_path: "e793ff58c28dc9a0bdf3a2d6ee35d16e34c01c623828d415a3852f2e64cc3845",
    cal_path: seed43_hash,
    wiki_path: "a26bd387e6f1d19e45ddbd7fe6fd5aef3f97f457863f0973e3327e68ac6daee8",
}
for path, expected in expected_files.items():
    assert path.is_file(), f"Missing input: {path}"
    assert file_hash(path) == expected, f"File hash mismatch: {path.name}"
print("GPTQ implementation, adapter, seed-43 C4, and WikiText-2 verified.", flush=True)

model_id = "Qwen/Qwen2.5-1.5B"
revision = "8faed761d45a263340a0528343f099c05c9a4323"
source = source_path.read_text(encoding="utf-8")

# Adapt the verified driver to the pinned 1.5B checkpoint and calibration seed 43.
edits = [
    ('ROOT = Path("/kaggle/working/wanda_qwen_final")',
     f"ROOT = Path({str(pilot)!r})"),
    ('RUN_ID = "gptq_w4_seed42"', f'RUN_ID = "{run_id}"'),
    ('RUN = ROOT / "results/qwen2_5_0_5b" / RUN_ID',
     'RUN = ROOT / "results/qwen2_5_1_5b" / RUN_ID'),
    ('record = read_json(ROOT / "configs/qwen2_5_0_5b_revision.json")',
     f'record = {{"model_id": "{model_id}", "revision": "{revision}"}}'),
    ('"model_id": "Qwen/Qwen2.5-0.5B",\n',
     f'"model_id": "{model_id}",\n'),
    ('"revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",',
     f'"revision": "{revision}",'),
    ('cal_path = ROOT / "data/calibration/c4_seed_42.json"',
     f"cal_path = Path({str(cal_path)!r})"),
    (seed42_hash, seed43_hash),
    ('"seed": 42', '"seed": 43'),
    ('adapter_path = ROOT / "scripts/qwen_block_adapter.py"',
     f"adapter_path = Path({str(adapter_path)!r})"),
    ('cell_source = get_ipython().history_manager.input_hist_raw[-1]',
     'cell_source = Path(__file__).read_text(encoding="utf-8")'),
    ('cache_dir=str(ROOT / "model_cache")',
     'cache_dir="/kaggle/working/qwen_model_cache"'),
    ('== 494032768', '== 1543714304'),
    ('len(blocks) == 24 and total_weights == 357826560',
     'len(blocks) == 28 and total_weights == 1310195712'),
    ('"quantized_projections": 168', '"quantized_projections": 196'),
    ('GPTQ SEED 42 READY', 'GPTQ SEED 43 READY'),
]
for old, new in edits:
    assert source.count(old) == 1, f"Unexpected driver layout at: {old}"
    source = source.replace(old, new, 1)

driver_path = scripts / "qwen2_5_1_5b_gptq_w4_seed43_rebuild.py"
compiled = compile(source, str(driver_path), "exec")

if (run_dir / "quantization_report.json").exists():
    print("A completed seed-43 report already exists in this session.")
    print("Report:", run_dir / "quantization_report.json")
    print("Use the existing packed blocks for the baseline check.")
else:
    if driver_path.exists():
        assert driver_path.read_text(encoding="utf-8") == source
    else:
        driver_path.write_text(source, encoding="utf-8")

    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Starting seed-43 GPTQ rebuild...", flush=True)
    repair_env = {"__name__": "__main__", "__file__": str(driver_path)}
    exec(compiled, repair_env)

    model = repair_env["model"]
    tokenizer = repair_env["tokenizer"]
    report = repair_env["report"]
    assert model._compression_run_id == run_id
    assert report["model"] == {"model_id": model_id, "revision": revision}
    assert report["status"] == "completed" and report["seed"] == 43
    assert report["calibration_sha256"] == seed43_hash
    assert report["bits"] == 4 and report["group_size"] == 128
    assert report["quantized_weights"] == 1_310_195_712
    assert len(report["blocks"]) == 28

    print("\nSEED-43 REBUILD COMPLETE")
    print("Verified blocks:", len(report["blocks"]))
    print("Packed bytes:", report["packed_block_files_bytes"])
    print("1% repair budget in bytes:", report["packed_block_files_bytes"] // 100)
    print("Report:", run_dir / "quantization_report.json")


# %% Repair replication — Step 2: verify the unrepaired seed-43 baseline

from pathlib import Path
import hashlib
import json
import math
import time

import torch
import torch.nn.functional as F

model = repair_env["model"]
tokenizer = repair_env["tokenizer"]
report = repair_env["report"]
assert model._compression_run_id == "gptq_w4_seed43"
assert report["seed"] == 43 and report["quantized_weights"] == 1_310_195_712

wiki_path = dataset / "data/evaluation/wikitext2_test.jsonl"
raw = wiki_path.read_bytes()
dataset_hash = hashlib.sha256(raw).hexdigest()
assert dataset_hash == "a26bd387e6f1d19e45ddbd7fe6fd5aef3f97f457863f0973e3327e68ac6daee8"

rows = [json.loads(line) for line in raw.splitlines()]
assert len(rows) == 4358
text = "\n\n".join(row["text"] for row in rows)
wiki_ids = tokenizer(
    text, add_special_tokens=False, return_tensors="pt", verbose=False
).input_ids
assert tuple(wiki_ids.shape) == (1, 299078)

@torch.inference_mode()
def score_repair_wikitext(model, ids):
    model.eval()
    device = next(model.parameters()).device
    window, stride = 2048, 1024
    num_tokens = ids.shape[1]
    previous_end = scored = windows = 0
    nll_sum = 0.0
    started = time.perf_counter()

    for begin in range(0, num_tokens, stride):
        end = min(begin + window, num_tokens)
        batch = ids[:, begin:end].to(device)
        # The overlap supplies context. Each target contributes to loss once.
        first_target = max(1, previous_end - begin)
        logits = model(input_ids=batch, use_cache=False).logits
        predictions = logits[0, first_target - 1:-1].float()
        targets = batch[0, first_target:]
        nll_sum += F.cross_entropy(predictions, targets, reduction="sum").item()
        scored += targets.numel()
        windows += 1
        previous_end = end
        del logits, predictions, targets, batch

        if windows % 50 == 0 or end == num_tokens:
            print(f"  {scored:,}/{num_tokens - 1:,} targets scored", flush=True)
        if end == num_tokens:
            break

    assert scored == 299077 and windows == 292
    mean_nll = nll_sum / scored
    return {
        "window": window, "stride": stride, "windows": windows,
        "input_tokens": num_tokens, "scored_tokens": scored,
        "mean_nll": mean_nll, "perplexity": math.exp(mean_nll),
        "evaluation_seconds": time.perf_counter() - started,
    }

print("Checking the unrepaired GPTQ seed-43 model...", flush=True)
baseline = score_repair_wikitext(model, wiki_ids)

reference_ppl = 10.146844867244772
tolerance = 0.001
difference = abs(baseline["perplexity"] - reference_ppl)
packed_bytes = report["packed_block_files_bytes"]
baseline.update({
    "configuration": "gptq_w4_seed43_before_repair",
    "dataset_sha256": dataset_hash,
    "original_perplexity": reference_ppl,
    "absolute_perplexity_difference": difference,
    "absolute_tolerance": tolerance,
    "baseline_check_passed": difference <= tolerance,
    "packed_block_bytes": packed_bytes,
    "repair_budget_bytes": packed_bytes // 100,
})

out = Path(repair_env["RUN"]) / "repair_baseline_check.json"
out.write_text(json.dumps(baseline, indent=2, allow_nan=False), encoding="utf-8")
print(json.dumps(baseline, indent=2))
print("Saved:", out)
assert baseline["baseline_check_passed"], "Inspect the baseline difference before repair."
print("\nSEED-43 REPAIR BASELINE VERIFIED")


# %% Repair replication — Step 3: select seed-43 repair rows using C4

from pathlib import Path
import hashlib
import json

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

run_dir = Path(repair_env["RUN"])
report = repair_env["report"]
base = json.loads((run_dir / "repair_baseline_check.json").read_text())
assert base["configuration"] == "gptq_w4_seed43_before_repair"
assert base["baseline_check_passed"]
budget = base["repair_budget_bytes"]
assert budget == report["packed_block_files_bytes"] // 100 == 7_064_713

qmodel = repair_env["model"]
assert qmodel._compression_run_id == "gptq_w4_seed43"
qmodel.eval()
device = next(qmodel.parameters()).device

cal_path = dataset / "data/calibration/c4_seed_43.json"
cal_bytes = cal_path.read_bytes()
cal_hash = hashlib.sha256(cal_bytes).hexdigest()
assert cal_hash == report["calibration_sha256"]
assert cal_hash == "24b65876bab5097afa8708ec0fb47261d603c08a059dec3c8c89f5b0c57e3f9f"
samples = json.loads(cal_bytes)
assert len(samples) == 128
assert all(len(s["input_ids"]) == 2048 for s in samples)

print("Loading the original FP16 reference weights on CPU...", flush=True)
dense_ref = AutoModelForCausalLM.from_pretrained(
    report["model"]["model_id"],
    revision=report["model"]["revision"],
    cache_dir="/kaggle/working/qwen_model_cache",
    local_files_only=True,
    dtype=torch.float16,
    device_map={"": "cpu"},
).eval()
dense_ref.requires_grad_(False)

module_names = [
    f"model.layers.{block}.{suffix}"
    for block in range(28)
    for suffix in repair_env["names"]
]
assert len(module_names) == len(set(module_names)) == 196

@torch.inference_mode()
def collect_row_scores():
    weight_scores, activation_sums, widths, handles = [], [], [], []
    token_counts = [0] * len(module_names)

    def make_hook(layer_id, delta):
        def measure(module, args):
            x = args[0].reshape(-1, delta.shape[1]).float()
            # Use identical inputs for the dense and GPTQ weight rows.
            error = F.linear(x, delta)
            activation_sums[layer_id].add_(error.square_().sum(dim=0))
            token_counts[layer_id] += x.shape[0]
        return measure

    try:
        for lid, name in enumerate(module_names):
            qlayer = qmodel.get_submodule(name)
            original = dense_ref.get_submodule(name).weight
            delta = original.to(device=device, dtype=torch.float32)
            delta.sub_(qlayer.weight.detach())
            widths.append(delta.shape[1])
            weight_scores.append(delta.square().sum(dim=1).cpu().numpy())
            activation_sums.append(torch.zeros(delta.shape[0], device=device))
            handles.append(qlayer.register_forward_pre_hook(make_hook(lid, delta)))

        print("Measuring row errors on 262,144 seed-43 C4 tokens...", flush=True)
        for i, sample in enumerate(samples, start=1):
            ids = torch.tensor([sample["input_ids"]], device=device)
            qmodel.model(input_ids=ids, use_cache=False)
            if i % 16 == 0:
                torch.cuda.synchronize()
                print(f"  {i}/128 sequences", flush=True)

        assert all(n == 262144 for n in token_counts)
        activation_scores = [
            (total / n).cpu().numpy()
            for total, n in zip(activation_sums, token_counts)
        ]
        return widths, weight_scores, activation_scores
    finally:
        for handle in handles:
            handle.remove()

widths, weight_scores, activation_scores = collect_row_scores()
torch.cuda.empty_cache()

# Same binary format as seed 42: 44-byte header, then 6 bytes of IDs
# plus 2 bytes per FP16 weight in each selected row.
header_bytes = 44
record_bytes = np.array([6 + 2 * w for w in widths], dtype=np.int64)
row_counts = np.array([len(v) for v in weight_scores])
layer_ids = np.repeat(np.arange(len(module_names)), row_counts)
row_ids = np.concatenate([np.arange(n) for n in row_counts])
costs = record_bytes[layer_ids]

def select_ranked(scores):
    values = np.concatenate(scores).astype(np.float64)
    assert np.isfinite(values).all() and (values >= 0).all()
    order = np.argsort(-(values / costs), kind="stable")
    remaining = budget - header_bytes
    selected = [[] for _ in module_names]
    min_cost = int(record_bytes.min())

    for idx in order:
        cost = int(costs[idx])
        if cost <= remaining:
            selected[layer_ids[idx]].append(int(row_ids[idx]))
            remaining -= cost
        if remaining < min_cost:
            break
    return [sorted(rows) for rows in selected]

plans = {
    "weight_error": select_ranked(weight_scores),
    "activation_error": select_ranked(activation_scores),
}

# Each random control matches the activation-based repair within every layer.
for seed in (101, 102, 103):
    rng = np.random.default_rng(seed)
    plans[f"random_{seed}"] = [
        sorted(rng.choice(n, size=len(chosen), replace=False).tolist())
        for n, chosen in zip(row_counts, plans["activation_error"])
    ]

sizes = {}
for method, selection in plans.items():
    size = header_bytes + sum(
        len(rows) * int(cost) for rows, cost in zip(selection, record_bytes)
    )
    assert size <= budget
    sizes[method] = size
    count = sum(map(len, selection))
    print(f"{method:18s} {count:,} rows | {size:,}/{budget:,} bytes")

assert all(sizes[f"random_{s}"] == sizes["activation_error"] for s in (101, 102, 103))

plan = {
    "base_run": "gptq_w4_seed43",
    "model": report["model"],
    "calibration_sha256": cal_hash,
    "calibration_tokens": 262144,
    "budget_bytes": budget,
    "header_bytes": header_bytes,
    "layer_names": module_names,
    "row_widths": widths,
    "planned_patch_bytes": sizes,
    "selected_rows": plans,
}
plan_path = run_dir / "repair_row_selections.json"
if plan_path.exists():
    assert json.loads(plan_path.read_text()) == plan, "Saved selection differs."
else:
    tmp = plan_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(plan, separators=(",", ":")), encoding="utf-8")
    tmp.replace(plan_path)

print("\nSEED-43 REPAIR ROW SELECTION COMPLETE")
print("Saved:", plan_path)


# %% Repair replication — Step 4: evaluate the five seed-43 repairs on WikiText-2

from pathlib import Path
import hashlib
import json
import struct

import numpy as np
import pandas as pd
import torch
from IPython.display import FileLink, display

run_dir = Path(repair_env["RUN"])
trial_dir = run_dir / "repair_trials"
trial_dir.mkdir(exist_ok=True)

plan_path = run_dir / "repair_row_selections.json"
plan = json.loads(plan_path.read_text())
plan_hash = hashlib.sha256(plan_path.read_bytes()).hexdigest()
base = json.loads((run_dir / "repair_baseline_check.json").read_text())
report = repair_env["report"]
qmodel = repair_env["model"]

assert base["baseline_check_passed"]
assert base["configuration"] == "gptq_w4_seed43_before_repair"
assert plan["base_run"] == qmodel._compression_run_id == "gptq_w4_seed43"
assert plan["calibration_sha256"] == report["calibration_sha256"]
assert plan["budget_bytes"] == base["repair_budget_bytes"] == 7_064_713
assert tuple(wiki_ids.shape) == (1, 299078)

dense_nll = 2.1130760961557904  # Original dense 1.5B, same WikiText-2 targets
base_nll = base["mean_nll"]
assert base_nll > dense_nll

blocks = sorted(report["blocks"], key=lambda b: b["index"])
assert [b["index"] for b in blocks] == list(range(28))
base_id = hashlib.sha256(
    b"".join(bytes.fromhex(b["sha256"]) for b in blocks)
).digest()

names = plan["layer_names"]
widths = plan["row_widths"]
layers = [qmodel.get_submodule(name) for name in names]
header = struct.Struct("<8s32sI")
record_header = struct.Struct("<HI")
magic = b"QROWFP16"
assert len(layers) == len(widths) == 196
assert header.size == plan["header_bytes"] == 44
assert all(layer.in_features == width for layer, width in zip(layers, widths))

def write_patch(method):
    selection = plan["selected_rows"][method]
    path = trial_dir / f"{method}.bin"
    tmp = path.with_suffix(".bin.tmp")
    with tmp.open("wb") as out:
        out.write(header.pack(magic, base_id, sum(map(len, selection))))
        for lid, rows in enumerate(selection):
            if not rows:
                continue
            assert rows == sorted(set(rows))
            assert 0 <= rows[0] <= rows[-1] < layers[lid].out_features
            weight = dense_ref.get_submodule(names[lid]).weight
            values = weight.detach()[rows].cpu().numpy().astype("<f2", copy=False)
            for row, vector in zip(rows, values):
                out.write(record_header.pack(lid, row))
                out.write(vector.tobytes())

    assert tmp.stat().st_size == plan["planned_patch_bytes"][method]
    assert tmp.stat().st_size <= plan["budget_bytes"]
    tmp.replace(path)
    return path

def read_patch(path, selection):
    patches = []
    with path.open("rb") as src:
        tag, fingerprint, count = header.unpack(src.read(header.size))
        assert tag == magic and fingerprint == base_id
        assert count == sum(map(len, selection))
        for lid, rows in enumerate(selection):
            if not rows:
                continue
            values = np.empty((len(rows), widths[lid]), dtype="<f2")
            for i, row in enumerate(rows):
                assert record_header.unpack(src.read(record_header.size)) == (lid, row)
                values[i] = np.frombuffer(src.read(2 * widths[lid]), dtype="<f2")
            assert np.isfinite(values).all()
            patches.append((lid, rows, torch.from_numpy(values)))
        assert src.read(1) == b""
    return patches

@torch.inference_mode()
def evaluate_patch(patches):
    originals = []
    try:
        for lid, rows, values in patches:
            weight = layers[lid].weight
            idx = torch.tensor(rows, device=weight.device, dtype=torch.long)
            originals.append((weight, idx, weight.index_select(0, idx)))
            weight.index_copy_(0, idx, values.to(weight.device))
        return score_repair_wikitext(qmodel, wiki_ids)
    finally:
        for weight, idx, original in originals:
            weight.index_copy_(0, idx, original)
            assert torch.equal(weight.index_select(0, idx), original)

methods = ["weight_error", "activation_error", "random_101", "random_102", "random_103"]
records = []

for method in methods:
    selection = plan["selected_rows"][method]
    patch = write_patch(method)
    patch_hash = hashlib.sha256(patch.read_bytes()).hexdigest()
    result_path = trial_dir / f"{method}_wikitext2.json"

    if result_path.exists():
        result = json.loads(result_path.read_text())
        assert result["patch_sha256"] == patch_hash
        assert result["selection_plan_sha256"] == plan_hash
        assert result["dataset_sha256"] == base["dataset_sha256"]
        assert result["baseline_mean_nll"] == base_nll
        assert result["scored_tokens"] == 299077
        print(f"Using verified saved result for {method}.", flush=True)
    else:
        print(f"\nEvaluating {method} | {patch.stat().st_size:,} bytes", flush=True)
        metrics = evaluate_patch(read_patch(patch, selection))
        assert metrics["scored_tokens"] == 299077 and metrics["windows"] == 292
        result = {
            "method": method,
            "calibration_seed": 43,
            "rows_restored": sum(map(len, selection)),
            "patch_bytes": patch.stat().st_size,
            "patch_sha256": patch_hash,
            "selection_plan_sha256": plan_hash,
            "dataset_sha256": base["dataset_sha256"],
            "baseline_mean_nll": base_nll,
            "dense_mean_nll": dense_nll,
            **metrics,
            "ppl_change_vs_unrepaired": metrics["perplexity"] - base["perplexity"],
            "lost_nll_recovered_pct": (
                100 * (base_nll - metrics["mean_nll"]) / (base_nll - dense_nll)
            ),
        }
        tmp = result_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
        tmp.replace(result_path)

    records.append(result)
    print(
        f"{method}: PPL {result['perplexity']:.5f} | "
        f"lost NLL recovered {result['lost_nll_recovered_pct']:+.2f}%",
        flush=True,
    )

table = pd.DataFrame(records)
csv_path = trial_dir / "qwen15b_seed43_repair_results.csv"
table.to_csv(csv_path, index=False)
display(table[[
    "method", "rows_restored", "patch_bytes", "perplexity",
    "ppl_change_vs_unrepaired", "lost_nll_recovered_pct",
]].round(5))

random_ppl = table.loc[table.method.str.startswith("random_"), "perplexity"]
print("\nSEED-43 REPAIR REPLICATION COMPLETE")
print(f"Unrepaired GPTQ perplexity: {base['perplexity']:.5f}")
print(f"Mean random-control perplexity: {random_ppl.mean():.5f}")
print(f"Best random-control perplexity: {random_ppl.min():.5f}")

# Put a small downloadable copy directly in Kaggle's output folder.
download_path = Path("/kaggle/working") / csv_path.name
download_path.write_bytes(csv_path.read_bytes())
print("CSV:", download_path)
get_ipython().run_line_magic("cd", " /kaggle/working")
display(FileLink(download_path.name))
