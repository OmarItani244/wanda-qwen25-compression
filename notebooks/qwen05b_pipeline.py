# Qwen2.5-0.5B: data preparation, dense baselines, Wanda, magnitude pruning
# and 4-bit GPTQ.
#
# Kaggle notebook code for one NVIDIA Tesla T4 GPU, in the order it was run.
# Each "# %%" line starts one notebook cell. Cells check their inputs with
# assertions and write every result as JSON under
# /kaggle/working/wanda_qwen_final. Kaggle sessions are time-limited, so some
# cells only back up the project folder or restore it in a new session; those
# cells run no experiments.
#
# Stages
#   CELL 1-3     Record the environment, create folders, list saved archives
#   CELL 4       Load Qwen2.5-0.5B at a pinned revision and test it on the GPU
#   CELL 5       Download the evaluation sets at pinned revisions and hash them
#   CELL 6       Build three C4 calibration sets (seeds 42, 43, 44)
#   CELL 7-9     Check the perplexity and multiple-choice scorers on
#                development data
#   CELL 10-11   Dense FP16 baselines on the four benchmarks
#   CELL 12      Record the projection matrices eligible for compression
#   CELL 13-14   Wanda scores, per-row masks and block-by-block replay
#   CELL 15-25   Wanda 20% for seeds 42, 43, 44: pruning, evaluation and
#                paired analysis
#   RECOVERY     Rebuild Wanda 20%, seed 44 after a session reset
#   NEW EXPERIMENT / EVALUATION / ANALYSIS
#                Wanda 30% and 50% for seeds 42, 43, 44
#   MAGNITUDE PRUNING / EVALUATION
#                Row-wise magnitude pruning at 20%, 30% and 50%
#   ANALYSIS     Direct comparison of Wanda and magnitude pruning
#   GPTQ         One-layer GPTQ pilot, then 4-bit GPTQ for seeds 42, 43, 44
#   FINISH       Summarize GPTQ and back up all 64 evaluations

# %% CELL 1 — Inspect the environment and create project folders

import os
import sys
import json
import platform
import subprocess
import importlib.metadata as metadata
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")

for folder in [
    "environment",
    "configs",
    "results",
    "logs",
    "checkpoints",
    "figures",
]:
    (PROJECT_ROOT / folder).mkdir(parents=True, exist_ok=True)

def package_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "NOT INSTALLED"

packages = [
    "torch",
    "transformers",
    "accelerate",
    "datasets",
    "tokenizers",
    "safetensors",
    "numpy",
    "pandas",
    "bitsandbytes",
    "gptqmodel",
    "auto-gptq",
    "lm_eval",
]

report = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "python": sys.version,
    "platform": platform.platform(),
    "packages": {
        name: package_version(name)
        for name in packages
    },
}

try:
    import torch

    report["cuda_available"] = torch.cuda.is_available()
    report["torch_cuda_version"] = torch.version.cuda
    report["gpus"] = []

    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            report["gpus"].append({
                "index": index,
                "name": props.name,
                "memory_GiB": round(
                    props.total_memory / (1024 ** 3), 2
                ),
                "compute_capability": (
                    f"{props.major}.{props.minor}"
                ),
            })

        # Small CUDA operation to check that execution actually works.
        with torch.inference_mode():
            x = torch.ones(
                (32, 32),
                device="cuda:0",
                dtype=torch.float16,
            )
            y = x @ x
            torch.cuda.synchronize()
            report["cuda_smoke_test"] = bool(
                torch.all(y == 32).item()
            )

        del x, y
        torch.cuda.empty_cache()
    else:
        report["cuda_smoke_test"] = False

except Exception as exc:
    report["torch_error"] = (
        f"{type(exc).__name__}: {exc}"
    )

try:
    process = subprocess.run(
        ["nvidia-smi"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    report["nvidia_smi"] = (
        process.stdout.strip() or process.stderr.strip()
    )
except Exception as exc:
    report["nvidia_smi"] = (
        f"{type(exc).__name__}: {exc}"
    )

report_path = (
    PROJECT_ROOT / "environment" / "initial_environment.json"
)
report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print(json.dumps(report, indent=2))
print(f"\nSaved environment report: {report_path}")



# %% CELL 2 — Check storage and locate evidence archives

import shutil
from pathlib import Path

disk = shutil.disk_usage("/kaggle/working")

print("Kaggle working storage")
print(f"  Total: {disk.total / (1024 ** 3):.2f} GiB")
print(f"  Used:  {disk.used / (1024 ** 3):.2f} GiB")
print(f"  Free:  {disk.free / (1024 ** 3):.2f} GiB")

candidates = set()

known_archive = Path("/kaggle/working/pilot_evidence.zip")
if known_archive.is_file():
    candidates.add(known_archive)

pilot_folder = Path("/kaggle/working/compression_pilot")
if pilot_folder.exists():
    candidates.update(pilot_folder.rglob("*.zip"))

# Look for archives attached as notebook inputs.
input_folder = Path("/kaggle/input")
if input_folder.exists():
    candidates.update(input_folder.rglob("*evidence*.zip"))

PILOT_ARCHIVES = sorted(candidates)

print("\nEvidence archives found:")
if PILOT_ARCHIVES:
    for index, path in enumerate(PILOT_ARCHIVES):
        print(
            f"[{index}] {path} "
            f"({path.stat().st_size / (1024 ** 2):.2f} MiB)"
        )
else:
    print("No pilot evidence archive found in this notebook.")
    print(
        "Recover it from the old notebook output or your "
        "downloaded copy. The environment check is still valid."
    )


# %% CELL 3 — List pilot archive contents safely

import zipfile

for archive_path in PILOT_ARCHIVES:
    print(f"\nARCHIVE: {archive_path}")

    try:
        with zipfile.ZipFile(archive_path, "r") as archive:
            entries = [
                item for item in archive.infolist()
                if not item.is_dir()
            ]

            print(f"Files: {len(entries)}")

            for item in entries[:100]:
                print(
                    f"  {item.filename} "
                    f"({item.file_size:,} bytes)"
                )

            if len(entries) > 100:
                print(
                    f"  ... {len(entries) - 100} additional files"
                )

    except zipfile.BadZipFile:
        print("ERROR: This file is not a readable ZIP archive.")


# %% CELL 4 — Download and test Qwen2.5-0.5B on GPU 0

import gc
import json
import time
from pathlib import Path

import torch
from huggingface_hub import HfApi
from transformers import AutoTokenizer, AutoModelForCausalLM

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
MODEL_CACHE = PROJECT_ROOT / "model_cache"
CONFIG_DIR = PROJECT_ROOT / "configs"
RESULTS_DIR = PROJECT_ROOT / "results"

for directory in [MODEL_CACHE, CONFIG_DIR, RESULTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

MODEL_ID = "Qwen/Qwen2.5-0.5B"
DEVICE = "cuda:0"

assert torch.cuda.is_available(), "Enable a GPU before running this cell."

# Release a previous copy if this cell is rerun.
for variable_name in [
    "model", "tokenizer", "inputs", "forward_output", "generated_ids"
]:
    globals().pop(variable_name, None)

gc.collect()
torch.cuda.empty_cache()
torch.cuda.set_device(0)
torch.manual_seed(42)

# Record and reuse the exact model revision for reproducibility.
revision_path = CONFIG_DIR / "qwen2_5_0_5b_revision.json"

if revision_path.exists():
    model_record = json.loads(
        revision_path.read_text(encoding="utf-8")
    )
    assert model_record["model_id"] == MODEL_ID
    revision = model_record["revision"]
else:
    revision = HfApi().model_info(MODEL_ID).sha
    assert revision, "Could not resolve the model revision."

    model_record = {
        "model_id": MODEL_ID,
        "revision": revision,
    }
    revision_path.write_text(
        json.dumps(model_record, indent=2),
        encoding="utf-8",
    )

print(f"Model: {MODEL_ID}")
print(f"Revision: {revision}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print("Downloading/loading tokenizer and model...")

start_time = time.perf_counter()

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    revision=revision,
    cache_dir=str(MODEL_CACHE),
    trust_remote_code=False,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    revision=revision,
    cache_dir=str(MODEL_CACHE),
    dtype=torch.float16,
    device_map={"": DEVICE},
    attn_implementation="sdpa",
    trust_remote_code=False,
)

model.eval()
model.requires_grad_(False)

torch.cuda.synchronize()
load_seconds = time.perf_counter() - start_time

parameter_devices = sorted({
    str(parameter.device)
    for parameter in model.parameters()
})

assert parameter_devices == [DEVICE], (
    f"Unexpected model placement: {parameter_devices}"
)

# Use a plain completion prompt because this is the base model.
prompt = "The purpose of a scientific experiment is"

inputs = tokenizer(
    prompt,
    return_tensors="pt",
).to(DEVICE)

torch.cuda.reset_peak_memory_stats(0)

with torch.inference_mode():
    forward_output = model(
        **inputs,
        use_cache=False,
    )

    finite_logits = bool(
        torch.isfinite(forward_output.logits).all().item()
    )

    assert finite_logits, "Model produced NaN or infinite logits."
    del forward_output

    generated_ids = model.generate(
        **inputs,
        max_new_tokens=32,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )

torch.cuda.synchronize()

generated_text = tokenizer.decode(
    generated_ids[0],
    skip_special_tokens=True,
)

result = {
    "model_id": MODEL_ID,
    "revision": revision,
    "parameter_count": sum(
        parameter.numel() for parameter in model.parameters()
    ),
    "dtype": str(next(model.parameters()).dtype),
    "devices": parameter_devices,
    "attention_implementation": model.config._attn_implementation,
    "load_seconds_including_download": round(load_seconds, 2),
    "finite_logits": finite_logits,
    "smoke_test_peak_allocated_GiB": round(
        torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3
    ),
    "generated_text": generated_text,
}

result_path = RESULTS_DIR / "qwen_0_5b_loading_test.json"
result_path.write_text(
    json.dumps(result, indent=2),
    encoding="utf-8",
)

print("\nMODEL LOADING TEST PASSED")
print(json.dumps(result, indent=2))
print(f"\nSaved: {result_path}")


# %% CELL 5 — Download and freeze evaluation datasets

import json
import random
import hashlib
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
DATA_DIR = PROJECT_ROOT / "data" / "evaluation"
DATA_CACHE = PROJECT_ROOT / "dataset_cache"
CONFIG_DIR = PROJECT_ROOT / "configs"

for directory in [DATA_DIR, DATA_CACHE, CONFIG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

revision_path = CONFIG_DIR / "evaluation_dataset_revisions.json"
manifest_path = CONFIG_DIR / "evaluation_manifest.json"

if revision_path.exists():
    revisions = json.loads(
        revision_path.read_text(encoding="utf-8")
    )
else:
    revisions = {}

api = HfApi()

def pinned_revision(repo_id):
    if repo_id not in revisions:
        revision = api.dataset_info(repo_id).sha
        assert revision, f"Could not resolve revision: {repo_id}"

        revisions[repo_id] = revision
        revision_path.write_text(
            json.dumps(revisions, indent=2),
            encoding="utf-8",
        )

    return revisions[repo_id]

def save_fixed_jsonl(rows, destination):
    """Save reproducibly; refuse to overwrite different existing data."""
    payload = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
        for row in rows
    ).encode("utf-8")

    digest = hashlib.sha256(payload).hexdigest()

    if destination.exists():
        existing_digest = hashlib.sha256(
            destination.read_bytes()
        ).hexdigest()

        if existing_digest != digest:
            raise RuntimeError(
                f"Existing data differs: {destination}\n"
                "Stop here and check the downloaded data."
            )
    else:
        temporary = destination.with_suffix(".jsonl.tmp")
        temporary.write_bytes(payload)
        temporary.replace(destination)

    return digest

specifications = [
    {
        "name": "wikitext2_test",
        "repo": "Salesforce/wikitext",
        "config": "wikitext-2-raw-v1",
        "split": "test",
        "expected_rows": 4358,
    },
    {
        "name": "arc_easy_test",
        "repo": "allenai/ai2_arc",
        "config": "ARC-Easy",
        "split": "test",
        "expected_rows": 2376,
    },
    {
        "name": "arc_challenge_test",
        "repo": "allenai/ai2_arc",
        "config": "ARC-Challenge",
        "split": "test",
        "expected_rows": 1172,
    },
    {
        "name": "hellaswag_validation_2000",
        "repo": "allenai/hellaswag",
        "config": None,
        "split": "validation",
        "sample_size": 2000,
        "sample_seed": 42,
    },
]

manifest = {}

for spec in specifications:
    name = spec["name"]
    print(f"\nPreparing {name}...", flush=True)

    revision = pinned_revision(spec["repo"])

    dataset = load_dataset(
        spec["repo"],
        name=spec["config"],
        split=spec["split"],
        revision=revision,
        cache_dir=str(DATA_CACHE),
    )

    source_rows = len(dataset)

    if "expected_rows" in spec:
        assert source_rows == spec["expected_rows"], (
            f"{name}: expected {spec['expected_rows']} rows, "
            f"found {source_rows}."
        )

    if "sample_size" in spec:
        assert source_rows >= spec["sample_size"]

        rng = random.Random(spec["sample_seed"])
        indices = sorted(
            rng.sample(
                range(source_rows),
                spec["sample_size"],
            )
        )
    else:
        indices = list(range(source_rows))

    selected = dataset.select(indices)

    # Validate the data fields before saving.
    if name.startswith("arc_"):
        for row in selected:
            labels = row["choices"]["label"]
            answers = row["choices"]["text"]

            assert len(labels) == len(answers) >= 2
            assert row["answerKey"] in labels
            assert row["question"].strip()

    elif name.startswith("hellaswag"):
        for row in selected:
            assert len(row["endings"]) == 4
            assert int(row["label"]) in range(4)
            assert row["ctx"].strip()

    else:
        assert "text" in selected.column_names
        assert any(row["text"].strip() for row in selected)

    output_path = DATA_DIR / f"{name}.jsonl"
    digest = save_fixed_jsonl(selected, output_path)

    manifest[name] = {
        "repository": spec["repo"],
        "revision": revision,
        "config": spec["config"],
        "split": spec["split"],
        "source_rows": source_rows,
        "selected_rows": len(selected),
        "selection_seed": spec.get("sample_seed"),
        "selected_indices": indices,
        "path": str(output_path),
        "sha256": digest,
    }

    # Save progress after each successful dataset.
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    temporary_manifest.replace(manifest_path)

    print(f"  Source rows: {source_rows:,}")
    print(f"  Selected rows: {len(selected):,}")
    print(f"  Revision: {revision}")
    print(f"  SHA256: {digest}")
    print(f"  Saved: {output_path}")

print("\nEVALUATION DATA PREPARATION PASSED")
print(f"Manifest saved: {manifest_path}")
print(
    "\nWikiText rows are text entries, not individual test questions. "
    "We will tokenize and score the text in the evaluation stage."
)


# %% CELL 6 — Prepare three reproducible C4 calibration sets

import json
import random
import hashlib
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_url

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
CAL_DIR = PROJECT_ROOT / "data" / "calibration"
CONFIG_DIR = PROJECT_ROOT / "configs"

CAL_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_DIR.mkdir(parents=True, exist_ok=True)

assert "tokenizer" in globals(), "Run Cell 4 first."

C4_REPO = "allenai/c4"
C4_SHARD = "en/c4-train.00000-of-01024.json.gz"

SEQUENCE_LENGTH = 2048
SAMPLES_PER_DRAW = 128
POOL_SIZE = 512
MAX_DOCUMENTS_TO_SCAN = 30000
CALIBRATION_SEEDS = [42, 43, 44]

pool_path = CAL_DIR / "c4_token_pool.json"
settings_path = CONFIG_DIR / "calibration_settings.json"
manifest_path = CONFIG_DIR / "calibration_manifest.json"

tokenizer_record = json.loads(
    (CONFIG_DIR / "qwen2_5_0_5b_revision.json").read_text(
        encoding="utf-8"
    )
)

def write_fixed_json(path, value):
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    digest = hashlib.sha256(payload).hexdigest()

    if path.exists():
        existing = hashlib.sha256(path.read_bytes()).hexdigest()
        assert existing == digest, (
            f"Existing file differs: {path}. "
            "Stop and check the saved file."
        )
    else:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_bytes(payload)
        temporary.replace(path)

    return digest

if settings_path.exists():
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    c4_revision = settings["dataset_revision"]
else:
    c4_revision = HfApi().dataset_info(C4_REPO).sha
    assert c4_revision, "Could not resolve the C4 revision."

    settings = {
        "dataset": C4_REPO,
        "dataset_revision": c4_revision,
        "shard": C4_SHARD,
        "tokenizer": tokenizer_record,
        "sequence_length": SEQUENCE_LENGTH,
        "samples_per_draw": SAMPLES_PER_DRAW,
        "pool_size": POOL_SIZE,
        "max_documents_to_scan": MAX_DOCUMENTS_TO_SCAN,
        "seeds": CALIBRATION_SEEDS,
        "pool_selection": (
            "First 512 unique documents in the pinned shard "
            "with at least 2048 tokens"
        ),
        "add_special_tokens": False,
    }
    write_fixed_json(settings_path, settings)

assert settings["tokenizer"] == tokenizer_record
assert settings["sequence_length"] == SEQUENCE_LENGTH
assert settings["samples_per_draw"] == SAMPLES_PER_DRAW
assert settings["pool_size"] == POOL_SIZE
assert settings["seeds"] == CALIBRATION_SEEDS
assert settings["shard"] == C4_SHARD

if pool_path.exists():
    print("Loading the previously saved calibration pool...")
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
else:
    shard_url = hf_hub_url(
        repo_id=C4_REPO,
        filename=C4_SHARD,
        repo_type="dataset",
        revision=c4_revision,
    )

    print("Streaming one C4 English training shard...", flush=True)

    stream = load_dataset(
        "json",
        data_files={"train": shard_url},
        split="train",
        streaming=True,
    )

    pool = []
    seen_text_hashes = set()

    for source_index, row in enumerate(stream):
        if source_index >= MAX_DOCUMENTS_TO_SCAN:
            break

        text = row["text"]
        text_hash = hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

        if text_hash in seen_text_hashes:
            continue

        token_ids = tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            verbose=False,
        )["input_ids"]

        if len(token_ids) < SEQUENCE_LENGTH:
            continue

        seen_text_hashes.add(text_hash)

        pool.append({
            "source_index": source_index,
            "text_sha256": text_hash,
            "input_ids": token_ids,
        })

        if len(pool) % 64 == 0:
            print(
                f"  Collected {len(pool)}/{POOL_SIZE} documents "
                f"after scanning {source_index + 1:,}",
                flush=True,
            )

        if len(pool) == POOL_SIZE:
            break

    assert len(pool) == POOL_SIZE, (
        f"Collected only {len(pool)} eligible documents. "
        "Check the C4 source before changing the settings."
    )

    write_fixed_json(pool_path, pool)

assert len(pool) == POOL_SIZE
assert all(
    len(document["input_ids"]) >= SEQUENCE_LENGTH
    for document in pool
)

pool_hash = hashlib.sha256(pool_path.read_bytes()).hexdigest()

manifest = {
    "settings": settings,
    "pool_sha256": pool_hash,
    "draws": {},
}

for seed in CALIBRATION_SEEDS:
    rng = random.Random(seed)

    # No repeated documents within a draw.
    # Different draws may share documents.
    chosen_indices = rng.sample(
        range(POOL_SIZE), SAMPLES_PER_DRAW
    )

    samples = []

    for pool_index in chosen_indices:
        document = pool[pool_index]
        ids = document["input_ids"]

        start = rng.randint(0, len(ids) - SEQUENCE_LENGTH)
        window = ids[start:start + SEQUENCE_LENGTH]

        assert len(window) == SEQUENCE_LENGTH

        samples.append({
            "pool_index": pool_index,
            "source_index": document["source_index"],
            "text_sha256": document["text_sha256"],
            "start_token": start,
            "input_ids": window,
        })

    output_path = CAL_DIR / f"c4_seed_{seed}.json"
    digest = write_fixed_json(output_path, samples)

    manifest["draws"][str(seed)] = {
        "path": str(output_path),
        "sha256": digest,
        "sequences": len(samples),
        "tokens_per_sequence": SEQUENCE_LENGTH,
        "total_tokens": len(samples) * SEQUENCE_LENGTH,
    }

    print(
        f"Seed {seed}: {len(samples)} sequences, "
        f"{len(samples) * SEQUENCE_LENGTH:,} tokens"
    )
    print(f"  SHA256: {digest}")

write_fixed_json(manifest_path, manifest)

print("\nCALIBRATION DATA PREPARATION PASSED")
print(f"Pool documents: {len(pool)}")
print(f"Manifest: {manifest_path}")
print("No pruning or quantization has been performed.")


# %% CELL 7 — Validate perplexity scoring on development data

import json
import math
import time
import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
RESULTS_DIR = PROJECT_ROOT / "results"
DEV_DIR = PROJECT_ROOT / "data" / "development"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DEV_DIR.mkdir(parents=True, exist_ok=True)

assert "model" in globals(), "Run Cell 4 first."
assert "tokenizer" in globals(), "Run Cell 4 first."
assert next(model.parameters()).device == torch.device("cuda:0")

model.eval()

revisions = json.loads(
    (PROJECT_ROOT / "configs" /
     "evaluation_dataset_revisions.json").read_text(
        encoding="utf-8"
    )
)

validation = load_dataset(
    "Salesforce/wikitext",
    name="wikitext-2-raw-v1",
    split="validation",
    revision=revisions["Salesforce/wikitext"],
    cache_dir=str(PROJECT_ROOT / "dataset_cache"),
)

# Preserve the same text-joining rule for future evaluation.
validation_text = "\n\n".join(validation["text"])

all_validation_ids = tokenizer(
    validation_text,
    add_special_tokens=False,
    truncation=False,
    return_attention_mask=False,
    verbose=False,
)["input_ids"]

assert len(all_validation_ids) >= 2048
dev_ids = all_validation_ids[:2048]

dev_path = DEV_DIR / "wikitext2_validation_first2048.json"
dev_payload = json.dumps(dev_ids, separators=(",", ":")).encode("utf-8")

if dev_path.exists():
    assert dev_path.read_bytes() == dev_payload, (
        "Existing development tokens differ. Stop here."
    )
else:
    dev_path.write_bytes(dev_payload)

dev_hash = hashlib.sha256(dev_payload).hexdigest()


@torch.inference_mode()
def score_window(input_token_ids, labels, check_builtin=False):
    """
    Both tensors have shape [1, sequence_length].
    A label of -100 means that token is context only.
    """
    assert input_token_ids.shape == labels.shape
    assert input_token_ids.shape[0] == 1

    input_token_ids = input_token_ids.to("cuda:0")
    labels = labels.to("cuda:0")

    output = model(
        input_ids=input_token_ids,
        labels=labels if check_builtin else None,
        use_cache=False,
    )

    # Position t predicts the token at position t+1.
    shifted_logits = output.logits[:, :-1, :].float()
    shifted_labels = labels[:, 1:]

    scored_tokens = int(
        (shifted_labels != -100).sum().item()
    )
    assert scored_tokens > 0

    loss_sum = F.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.shape[-1]),
        shifted_labels.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )

    nll_sum = float(loss_sum.item())
    assert math.isfinite(nll_sum), "Non-finite token loss."

    result = {
        "nll_sum": nll_sum,
        "scored_tokens": scored_tokens,
        "mean_nll": nll_sum / scored_tokens,
    }

    if check_builtin:
        builtin_loss = float(output.loss.item())
        difference = abs(result["mean_nll"] - builtin_loss)

        assert math.isfinite(builtin_loss)
        assert difference < 0.001, (
            f"Manual/built-in loss mismatch: {difference}"
        )

        result["builtin_mean_nll"] = builtin_loss
        result["absolute_difference"] = difference

    return result


# Test 1: score every predictable token.
small_input = torch.tensor([dev_ids[:128]], dtype=torch.long)
full_labels = small_input.clone()

full_check = score_window(
    small_input, full_labels, check_builtin=True
)
assert full_check["scored_tokens"] == 127

print("Unmasked loss check passed:")
print(json.dumps(full_check, indent=2))


# Test 2: first 64 tokens provide context only.
masked_labels = small_input.clone()
masked_labels[:, :64] = -100

masked_check = score_window(
    small_input, masked_labels, check_builtin=True
)
assert masked_check["scored_tokens"] == 64

print("\nMasked loss check passed:")
print(json.dumps(masked_check, indent=2))


# Development-only sliding-window evaluation.
WINDOW_LENGTH = 512
STRIDE = 256
sequence = torch.tensor([dev_ids], dtype=torch.long)

previous_end = 0
total_nll = 0.0
total_scored = 0
window_results = []

torch.cuda.synchronize()
start_time = time.perf_counter()

for begin in range(0, sequence.shape[1], STRIDE):
    end = min(begin + WINDOW_LENGTH, sequence.shape[1])

    window = sequence[:, begin:end]
    labels = window.clone()

    # Tokens before previous_end were already scored.
    context_only = max(0, previous_end - begin)
    labels[:, :context_only] = -100

    # Verify the global positions scored in this window.
    positions = (
        torch.where(labels[0, 1:] != -100)[0] + begin + 1
    )
    expected_start = max(1, previous_end)

    assert torch.equal(
        positions,
        torch.arange(expected_start, end),
    ), "Missing or repeated target positions."

    scores = score_window(window, labels)

    total_nll += scores["nll_sum"]
    total_scored += scores["scored_tokens"]

    window_results.append({
        "begin": begin,
        "end": end,
        **scores,
    })

    previous_end = end

    if end == sequence.shape[1]:
        break

torch.cuda.synchronize()
elapsed_seconds = time.perf_counter() - start_time

# Every token except the very first must be scored exactly once.
assert total_scored == len(dev_ids) - 1

mean_nll = total_nll / total_scored
perplexity = math.exp(mean_nll)

report = {
    "purpose": "development correctness check, not final evaluation",
    "model": "Qwen/Qwen2.5-0.5B",
    "dataset": "Salesforce/wikitext",
    "config": "wikitext-2-raw-v1",
    "split": "validation",
    "development_tokens_sha256": dev_hash,
    "text_joining": "double newline",
    "add_special_tokens": False,
    "input_tokens": len(dev_ids),
    "scored_tokens": total_scored,
    "window_length": WINDOW_LENGTH,
    "stride": STRIDE,
    "mean_nll": mean_nll,
    "perplexity": perplexity,
    "elapsed_seconds": elapsed_seconds,
    "unmasked_check": full_check,
    "masked_check": masked_check,
    "windows": window_results,
}

report_path = RESULTS_DIR / "perplexity_development_check.json"
report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\nPERPLEXITY VALIDATION PASSED")
print(f"Input tokens: {len(dev_ids):,}")
print(f"Scored tokens: {total_scored:,}")
print(f"Development perplexity: {perplexity:.4f}")
print(f"Elapsed time: {elapsed_seconds:.2f} seconds")
print(f"Saved: {report_path}")


# %% Restore the previously recorded dataset revisions

import json
from pathlib import Path

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
config_dir = PROJECT_ROOT / "configs"
config_dir.mkdir(parents=True, exist_ok=True)

revisions = {
    "Salesforce/wikitext":
        "b08601e04326c79dfdd32d625aee71d232d685c3",
    "allenai/ai2_arc":
        "210d026faf9955653af8916fad021475a3f00453",
    "allenai/hellaswag":
        "55aa56627db098098f50549e650a00be2684f4bf",
}

path = config_dir / "evaluation_dataset_revisions.json"

if path.exists():
    existing = json.loads(path.read_text(encoding="utf-8"))
    assert existing == revisions, "Existing revisions differ; stop here."
else:
    path.write_text(
        json.dumps(revisions, indent=2),
        encoding="utf-8",
    )

print(f"Restored: {path}")
print(
    "Calibration manifest exists:",
    (config_dir / "calibration_manifest.json").exists(),
)


# %% CELL 8 — Back up project progress and check calibration files

import json
import zipfile
from pathlib import Path
from datetime import datetime, timezone
from IPython.display import display, FileLink

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")

required_calibration_files = [
    PROJECT_ROOT / "configs" / "calibration_settings.json",
    PROJECT_ROOT / "configs" / "calibration_manifest.json",
    PROJECT_ROOT / "data" / "calibration" / "c4_token_pool.json",
    *[
        PROJECT_ROOT / "data" / "calibration" / f"c4_seed_{seed}.json"
        for seed in [42, 43, 44]
    ],
]

missing = [
    str(path.relative_to(PROJECT_ROOT))
    for path in required_calibration_files
    if not path.is_file()
]

print("Calibration files:")
if missing:
    print("MISSING:")
    for name in missing:
        print(f"  {name}")
else:
    print("All expected calibration files are present.")

timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
backup_path = Path(
    f"/kaggle/working/wanda_progress_{timestamp}.zip"
)

# Include small project artifacts, not model weights or caches.
folders_to_include = [
    "environment",
    "configs",
    "data",
    "results",
    "logs",
    "figures",
    "scripts",
]

file_count = 0

with zipfile.ZipFile(
    backup_path,
    mode="w",
    compression=zipfile.ZIP_DEFLATED,
) as archive:
    for folder_name in folders_to_include:
        folder = PROJECT_ROOT / folder_name
        if not folder.exists():
            continue

        for path in sorted(folder.rglob("*")):
            if path.is_file() and not path.name.endswith(".tmp"):
                archive.write(
                    path,
                    arcname=str(path.relative_to(PROJECT_ROOT)),
                )
                file_count += 1

    archive.writestr(
        "backup_status.json",
        json.dumps({
            "timestamp_utc": timestamp,
            "project_files_included": file_count,
            "missing_calibration_files": missing,
            "model_weights_and_caches_included": False,
            "notebook_code_included": False,
        }, indent=2),
    )

with zipfile.ZipFile(backup_path) as archive:
    bad_file = archive.testzip()
    assert bad_file is None, f"Backup verification failed: {bad_file}"

print(f"\nBACKUP VERIFIED — {file_count} project files")
print(f"Size: {backup_path.stat().st_size / (1024 ** 2):.2f} MiB")
print(f"Path: {backup_path}")

display(FileLink(str(backup_path)))


# %% CELL 9 — Validate multiple-choice scoring on development examples

import json
import math
import random
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
DEV_DIR = PROJECT_ROOT / "data" / "development"
RESULTS_DIR = PROJECT_ROOT / "results"

DEV_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

assert "model" in globals(), "Run Cell 4 first."
assert "tokenizer" in globals(), "Run Cell 4 first."

model.eval()

revisions = json.loads(
    (PROJECT_ROOT / "configs" /
     "evaluation_dataset_revisions.json").read_text(
        encoding="utf-8"
    )
)


def clean_hellaswag(text):
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def prepare_mc_example(task, row):
    if task.startswith("arc_"):
        prompt = f"Question: {row['question']}\nAnswer:"
        choices = list(row["choices"]["text"])
        gold = row["choices"]["label"].index(row["answerKey"])
    else:
        context = row["ctx_a"] + " " + row["ctx_b"].capitalize()
        prompt = clean_hellaswag(
            row["activity_label"] + ": " + context
        )
        choices = [
            clean_hellaswag(ending)
            for ending in row["endings"]
        ]
        gold = int(row["label"])

    prompt = prompt.rstrip()

    assert prompt
    assert all(choice.strip() for choice in choices)
    assert 0 <= gold < len(choices)

    return {
        "prompt": prompt,
        "choices": choices,
        "gold_index": gold,
    }


@torch.inference_mode()
def score_answer(prompt, answer, verify_builtin=False):
    continuation = " " + answer

    prompt_ids = tokenizer.encode(
        prompt, add_special_tokens=False
    )
    combined_ids = tokenizer.encode(
        prompt + continuation,
        add_special_tokens=False,
    )

    # Do not silently mis-score a token crossing the boundary.
    assert combined_ids[:len(prompt_ids)] == prompt_ids, (
        "Tokenizer boundary mismatch. Stop here."
    )

    answer_ids = combined_ids[len(prompt_ids):]
    assert len(prompt_ids) > 0
    assert len(answer_ids) > 0

    # No silent truncation.
    assert len(combined_ids) <= model.config.max_position_embeddings

    inputs = torch.tensor(
        [combined_ids],
        dtype=torch.long,
        device="cuda:0",
    )

    labels = inputs.clone()
    labels[:, :len(prompt_ids)] = -100

    output = model(
        input_ids=inputs,
        labels=labels if verify_builtin else None,
        use_cache=False,
    )

    # The last prompt position predicts the first answer token.
    start = len(prompt_ids) - 1
    answer_logits = output.logits[
        0, start:-1, :
    ].float()

    targets = inputs[0, len(prompt_ids):]

    assert answer_logits.shape[0] == len(answer_ids)
    assert targets.numel() == len(answer_ids)

    nll = F.cross_entropy(
        answer_logits,
        targets,
        reduction="sum",
    )

    log_probability = -float(nll.item())
    assert math.isfinite(log_probability)

    result = {
        "log_probability": log_probability,
        "answer_tokens": len(answer_ids),
        "answer_characters": len(answer),
        "char_normalized_score": (
            log_probability / len(answer)
        ),
    }

    if verify_builtin:
        builtin_nll = float(output.loss.item())
        manual_nll = -log_probability / len(answer_ids)

        difference = abs(builtin_nll - manual_nll)
        assert difference < 0.001, (
            f"Answer-loss mismatch: {difference}"
        )

        result["builtin_loss_difference"] = difference

    return result


task_specs = [
    ("arc_easy", "allenai/ai2_arc", "ARC-Easy"),
    ("arc_challenge", "allenai/ai2_arc", "ARC-Challenge"),
    ("hellaswag", "allenai/hellaswag", None),
]

development_examples = {}
reports = {}

for task, repository, config in task_specs:
    print(f"\nChecking {task}...", flush=True)

    dataset = load_dataset(
        repository,
        name=config,
        split="train",
        revision=revisions[repository],
        cache_dir=str(PROJECT_ROOT / "dataset_cache"),
    )

    selected_indices = random.Random(123).sample(
        range(len(dataset)), 4
    )

    examples = [
        {
            "source_index": index,
            **prepare_mc_example(task, dataset[index]),
        }
        for index in selected_indices
    ]

    development_examples[task] = {
        "repository": repository,
        "revision": revisions[repository],
        "config": config,
        "split": "train",
        "selection_seed": 123,
        "examples": examples,
    }

    torch.cuda.synchronize()
    started = time.perf_counter()
    records = []

    for example_index, example in enumerate(examples):
        scores = [
            score_answer(
                example["prompt"],
                answer,
                verify_builtin=(example_index == 0),
            )
            for answer in example["choices"]
        ]

        raw_prediction = max(
            range(len(scores)),
            key=lambda i: scores[i]["log_probability"],
        )
        normalized_prediction = max(
            range(len(scores)),
            key=lambda i: scores[i]["char_normalized_score"],
        )

        records.append({
            **example,
            "scores": scores,
            "raw_prediction": raw_prediction,
            "normalized_prediction": normalized_prediction,
            "raw_correct": raw_prediction == example["gold_index"],
            "normalized_correct": (
                normalized_prediction == example["gold_index"]
            ),
        })

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    raw_correct = sum(record["raw_correct"] for record in records)
    normalized_correct = sum(
        record["normalized_correct"] for record in records
    )

    reports[task] = {
        "examples": len(records),
        "raw_correct": raw_correct,
        "normalized_correct": normalized_correct,
        "elapsed_seconds": elapsed,
        "records": records,
    }

    print("  Token-boundary and answer-loss checks passed.")
    print(f"  Raw accuracy: {raw_correct}/4")
    print(f"  Character-normalized accuracy: {normalized_correct}/4")
    print(f"  Time: {elapsed:.2f} seconds")


(DEV_DIR / "multiple_choice_development.json").write_text(
    json.dumps(development_examples, indent=2),
    encoding="utf-8",
)

report_path = RESULTS_DIR / "multiple_choice_development_check.json"
report_path.write_text(
    json.dumps({
        "purpose": "development validation, not final results",
        "model_id": "Qwen/Qwen2.5-0.5B",
        "model_revision": json.loads(
            (PROJECT_ROOT / "configs" /
             "qwen2_5_0_5b_revision.json").read_text(
                encoding="utf-8"
            )
        )["revision"],
        "few_shot_examples": 0,
        "chat_template_used": False,
        "normalization": "log probability / answer character count",
        "tasks": reports,
    }, indent=2),
    encoding="utf-8",
)

print("\nMULTIPLE-CHOICE DEVELOPMENT CHECK PASSED")
print(f"Saved: {report_path}")


# %% CELL 10 — Full WikiText-2 FP16 baseline: Qwen2.5-0.5B

import gc
import json
import math
import time
import hashlib
from pathlib import Path

import torch

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
CONFIG_DIR = PROJECT_ROOT / "configs"
RESULTS_DIR = PROJECT_ROOT / "results" / "qwen2_5_0_5b"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

assert "model" in globals(), "Run Cell 4 first."
assert "tokenizer" in globals(), "Run Cell 4 first."
assert "score_window" in globals(), "Run Cell 7 first."

assert next(model.parameters()).device == torch.device("cuda:0")
assert next(model.parameters()).dtype == torch.float16
assert model.config.model_type == "qwen2"
assert sum(p.numel() for p in model.parameters()) == 494032768

model.eval()

WINDOW_LENGTH = 2048
STRIDE = 1024

# Freeze the perplexity protocol for all final configurations.
protocol = {
    "window_length": WINDOW_LENGTH,
    "stride": STRIDE,
    "text_joining": "double newline",
    "add_special_tokens": False,
    "batch_size": 1,
    "use_cache": False,
    "loss_accumulation": "sum NLL divided by exact scored-token count",
    "first_token_scored": False,
}

protocol_path = CONFIG_DIR / "final_perplexity_protocol.json"

if protocol_path.exists():
    existing = json.loads(protocol_path.read_text(encoding="utf-8"))
    assert existing == protocol, "Existing protocol differs. Stop here."
else:
    protocol_path.write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

manifest = json.loads(
    (CONFIG_DIR / "evaluation_manifest.json").read_text(
        encoding="utf-8"
    )
)

dataset_record = manifest["wikitext2_test"]
dataset_path = Path(dataset_record["path"])

actual_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
assert actual_hash == dataset_record["sha256"], (
    "WikiText-2 file hash mismatch."
)

rows = [
    json.loads(line)
    for line in dataset_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

assert len(rows) == 4358

text = "\n\n".join(row["text"] for row in rows)
token_ids = tokenizer(
    text,
    add_special_tokens=False,
    truncation=False,
    return_attention_mask=False,
    verbose=False,
)["input_ids"]

assert len(token_ids) > WINDOW_LENGTH

sequence = torch.tensor([token_ids], dtype=torch.long)
token_hash = hashlib.sha256(
    json.dumps(token_ids, separators=(",", ":")).encode("utf-8")
).hexdigest()

model_record = json.loads(
    (CONFIG_DIR / "qwen2_5_0_5b_revision.json").read_text(
        encoding="utf-8"
    )
)

run_spec = {
    "model": model_record,
    "method": "fp16",
    "dataset": "wikitext2_test",
    "dataset_revision": dataset_record["revision"],
    "dataset_sha256": actual_hash,
    "token_ids_sha256": token_hash,
    "protocol": protocol,
    "attention_implementation": model.config._attn_implementation,
    "torch_version": torch.__version__,
    "gpu": torch.cuda.get_device_name(0),
}

result_path = RESULTS_DIR / "fp16_wikitext2_test.json"

if result_path.exists():
    previous = json.loads(result_path.read_text(encoding="utf-8"))
    assert previous["run_spec"] == run_spec, (
        "Existing result has different settings. Stop here."
    )
    print("A completed matching result already exists:")
    print(json.dumps(previous["summary"], indent=2))

else:
    print(f"Model: {model_record['model_id']}")
    print(f"Test input tokens: {len(token_ids):,}")
    print(f"Expected scored tokens: {len(token_ids) - 1:,}")
    print(f"Window: {WINDOW_LENGTH}; stride: {STRIDE}")

    # Small warm-up; excluded from evaluation timing.
    with torch.inference_mode():
        warmup = model(
            input_ids=sequence[:, :32].to("cuda:0"),
            use_cache=False,
        )
    del warmup
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(0)

    started = time.perf_counter()
    previous_end = 0
    total_nll = 0.0
    total_scored = 0
    windows = []

    for begin in range(0, sequence.shape[1], STRIDE):
        end = min(begin + WINDOW_LENGTH, sequence.shape[1])
        window = sequence[:, begin:end]
        labels = window.clone()

        context_only = max(0, previous_end - begin)
        labels[:, :context_only] = -100

        positions = (
            torch.where(labels[0, 1:] != -100)[0] + begin + 1
        )
        assert torch.equal(
            positions,
            torch.arange(max(1, previous_end), end),
        ), "Missing or duplicated target positions."

        scores = score_window(window, labels)

        total_nll += scores["nll_sum"]
        total_scored += scores["scored_tokens"]

        windows.append({
            "begin": begin,
            "end": end,
            **scores,
        })

        previous_end = end

        if len(windows) % 10 == 0 or end == sequence.shape[1]:
            elapsed = time.perf_counter() - started
            percent = 100 * total_scored / (len(token_ids) - 1)
            print(
                f"  {percent:5.1f}% | "
                f"{total_scored:,} scored tokens | "
                f"{elapsed:.1f} seconds",
                flush=True,
            )

        if end == sequence.shape[1]:
            break

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    assert total_scored == len(token_ids) - 1

    mean_nll = total_nll / total_scored
    assert math.isfinite(mean_nll)

    summary = {
        "input_tokens": len(token_ids),
        "scored_tokens": total_scored,
        "windows": len(windows),
        "mean_nll": mean_nll,
        "perplexity": math.exp(mean_nll),
        "evaluation_seconds": elapsed,
        "scored_tokens_per_second": total_scored / elapsed,
        "evaluation_peak_allocated_GiB": (
            torch.cuda.max_memory_allocated(0) / (1024 ** 3)
        ),
        "evaluation_peak_reserved_GiB": (
            torch.cuda.max_memory_reserved(0) / (1024 ** 3)
        ),
    }

    report = {
        "run_spec": run_spec,
        "summary": summary,
        "windows": windows,
    }

    temporary = result_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    temporary.replace(result_path)

    print("\nFULL WIKITEXT-2 BASELINE COMPLETE")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved: {result_path}")


# %% CELL 11 — Full multiple-choice FP16 baselines
# Requires Cell 9's prepare_mc_example() and score_answer().

import json
import time
import hashlib
import importlib.metadata as metadata
from pathlib import Path

import torch

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
CONFIG_DIR = PROJECT_ROOT / "configs"
RESULTS_DIR = PROJECT_ROOT / "results" / "qwen2_5_0_5b"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

assert "model" in globals(), "Run Cell 4 first."
assert "prepare_mc_example" in globals(), "Run Cell 9 first."
assert "score_answer" in globals(), "Run Cell 9 first."

assert next(model.parameters()).device == torch.device("cuda:0")
assert next(model.parameters()).dtype == torch.float16
assert sum(p.numel() for p in model.parameters()) == 494032768

model.eval()

manifest = json.loads(
    (CONFIG_DIR / "evaluation_manifest.json").read_text(
        encoding="utf-8"
    )
)
model_record = json.loads(
    (CONFIG_DIR / "qwen2_5_0_5b_revision.json").read_text(
        encoding="utf-8"
    )
)

protocol = {
    "version": 1,
    "few_shot_examples": 0,
    "chat_template": False,
    "candidate_scoring": "complete answer log probability",
    "answer_prefix": "single space",
    "normalization": "divide by answer character count, excluding prefix",
    "metrics": ["accuracy", "accuracy_char_normalized"],
    "arc_prompt": "Question: {question}\\nAnswer:",
    "hellaswag_preprocessing": "Cell 9 prepare_mc_example",
    "candidate_batch_size": 1,
    "truncation": False,
    "use_cache": False,
}

def save_json_atomic(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)

protocol_path = CONFIG_DIR / "final_multiple_choice_protocol.json"

if protocol_path.exists():
    assert json.loads(
        protocol_path.read_text(encoding="utf-8")
    ) == protocol, "Existing protocol differs. Stop here."
else:
    save_json_atomic(protocol_path, protocol)

tasks = [
    ("arc_easy", "arc_easy_test"),
    ("arc_challenge", "arc_challenge_test"),
    ("hellaswag", "hellaswag_validation_2000"),
]

baseline_summaries = {}

for task, dataset_key in tasks:
    entry = manifest[dataset_key]
    data_path = Path(entry["path"])

    actual_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()
    assert actual_hash == entry["sha256"], (
        f"Dataset hash mismatch: {dataset_key}"
    )

    rows = [
        json.loads(line)
        for line in data_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == entry["selected_rows"]

    run_spec = {
        "model": model_record,
        "method": "fp16",
        "dataset": dataset_key,
        "dataset_revision": entry["revision"],
        "dataset_sha256": actual_hash,
        "protocol": protocol,
        "torch": torch.__version__,
        "transformers": metadata.version("transformers"),
        "attention_implementation": model.config._attn_implementation,
        "gpu": torch.cuda.get_device_name(0),
    }

    result_path = RESULTS_DIR / f"fp16_{dataset_key}.json"
    progress_path = RESULTS_DIR / f"fp16_{dataset_key}.progress.json"

    if result_path.exists():
        saved = json.loads(result_path.read_text(encoding="utf-8"))
        assert saved["run_spec"] == run_spec, (
            f"Existing result settings differ: {task}"
        )
        baseline_summaries[task] = saved["summary"]
        print(f"\n{task}: completed result already exists.")
        print(json.dumps(saved["summary"], indent=2))
        continue

    if progress_path.exists():
        progress = json.loads(
            progress_path.read_text(encoding="utf-8")
        )
        assert progress["run_spec"] == run_spec, (
            f"Checkpoint settings differ: {task}"
        )
        records = progress["records"]
        elapsed_saved = progress["evaluation_seconds"]
    else:
        records = []
        elapsed_saved = 0.0

    assert len(records) <= len(rows)
    assert all(
        record["row_index"] == index
        for index, record in enumerate(records)
    )

    print(
        f"\nRunning {task}: starting at "
        f"{len(records):,}/{len(rows):,} examples",
        flush=True,
    )

    torch.cuda.synchronize()
    segment_start = time.perf_counter()

    for row_index in range(len(records), len(rows)):
        example = prepare_mc_example(task, rows[row_index])

        scores = [
            score_answer(
                example["prompt"],
                answer,
                verify_builtin=False,
            )
            for answer in example["choices"]
        ]

        raw_prediction = max(
            range(len(scores)),
            key=lambda i: scores[i]["log_probability"],
        )
        normalized_prediction = max(
            range(len(scores)),
            key=lambda i: scores[i]["char_normalized_score"],
        )

        gold = example["gold_index"]

        records.append({
            "row_index": row_index,
            "source_id": str(
                rows[row_index].get(
                    "id", rows[row_index].get("ind", row_index)
                )
            ),
            "gold_index": gold,
            "raw_prediction": raw_prediction,
            "normalized_prediction": normalized_prediction,
            "raw_correct": raw_prediction == gold,
            "normalized_correct": normalized_prediction == gold,
            "scores": scores,
        })

        if len(records) % 25 == 0 or len(records) == len(rows):
            torch.cuda.synchronize()
            elapsed_saved += time.perf_counter() - segment_start

            save_json_atomic(progress_path, {
                "run_spec": run_spec,
                "evaluation_seconds": elapsed_saved,
                "records": records,
            })

            if len(records) % 100 == 0 or len(records) == len(rows):
                print(
                    f"  {len(records):,}/{len(rows):,} completed | "
                    f"{elapsed_saved / 60:.1f} minutes",
                    flush=True,
                )

            # Exclude checkpoint-writing time from evaluation time.
            segment_start = time.perf_counter()

    raw_correct = sum(r["raw_correct"] for r in records)
    normalized_correct = sum(
        r["normalized_correct"] for r in records
    )

    summary = {
        "examples": len(records),
        "raw_correct": raw_correct,
        "accuracy": raw_correct / len(records),
        "normalized_correct": normalized_correct,
        "accuracy_char_normalized": (
            normalized_correct / len(records)
        ),
        "evaluation_seconds": elapsed_saved,
        "seconds_per_example": elapsed_saved / len(records),
    }

    save_json_atomic(result_path, {
        "run_spec": run_spec,
        "summary": summary,
        "records": records,
    })

    baseline_summaries[task] = summary

    print(f"\n{task} COMPLETE")
    print(json.dumps(summary, indent=2))
    print(f"Saved: {result_path}")

print("\nALL MULTIPLE-CHOICE BASELINES COMPLETE")
print(json.dumps(baseline_summaries, indent=2))


# %% CELL 12 — Inspect and record the weights eligible for pruning

import json
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
CONFIG_DIR = PROJECT_ROOT / "configs"
CONFIG_DIR.mkdir(parents=True, exist_ok=True)

assert "model" in globals(), "Run Cell 4 first."
assert model.config.model_type == "qwen2"
assert sum(p.numel() for p in model.parameters()) == 494032768

TARGET_PROJECTIONS = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
}

eligible_layers = {}
layer_records = []

total_parameters = sum(p.numel() for p in model.parameters())
eligible_weights = 0
existing_zeros = 0

with torch.no_grad():
    for name, module in model.named_modules():
        leaf_name = name.rsplit(".", 1)[-1]

        if (
            isinstance(module, nn.Linear)
            and name.startswith("model.layers.")
            and leaf_name in TARGET_PROJECTIONS
        ):
            weight_count = module.weight.numel()
            zero_count = int(
                (module.weight == 0).sum().item()
            )

            eligible_layers[name] = module
            eligible_weights += weight_count
            existing_zeros += zero_count

            layer_records.append({
                "name": name,
                "weight_shape": list(module.weight.shape),
                "weight_count": weight_count,
                "existing_zero_count": zero_count,
                "has_bias": module.bias is not None,
                "dtype": str(module.weight.dtype),
                "device": str(module.weight.device),
            })

number_of_blocks = model.config.num_hidden_layers
expected_layer_count = number_of_blocks * len(TARGET_PROJECTIONS)

assert len(eligible_layers) == expected_layer_count, (
    f"Expected {expected_layer_count} projection layers, "
    f"found {len(eligible_layers)}. Stop and check the model structure."
)

# Verify each transformer block has exactly the expected projections.
for block_index in range(number_of_blocks):
    prefix = f"model.layers.{block_index}."

    found = {
        name.rsplit(".", 1)[-1]
        for name in eligible_layers
        if name.startswith(prefix)
    }

    assert found == TARGET_PROJECTIONS, (
        f"Unexpected projection coverage in block {block_index}: {found}"
    )

assert eligible_weights > 0
initial_sparsity = existing_zeros / eligible_weights

# Dense pretrained models may already contain a few exact zeros.
assert initial_sparsity < 0.001, (
    f"Model has {initial_sparsity:.2%} eligible-weight sparsity. "
    "It may already have been pruned. Stop here."
)

report = {
    "model_id": "Qwen/Qwen2.5-0.5B",
    "model_revision": json.loads(
        (CONFIG_DIR / "qwen2_5_0_5b_revision.json").read_text(
            encoding="utf-8"
        )
    )["revision"],
    "transformer_blocks": number_of_blocks,
    "eligible_linear_layers": len(eligible_layers),
    "total_parameters": total_parameters,
    "eligible_weight_count": eligible_weights,
    "eligible_fraction_of_total_parameters": (
        eligible_weights / total_parameters
    ),
    "initial_eligible_weight_sparsity": initial_sparsity,
    "prune_biases": False,
    "target_projections": sorted(TARGET_PROJECTIONS),
    "layers": layer_records,
}

report_path = CONFIG_DIR / "qwen2_5_0_5b_pruning_scope.json"

if report_path.exists():
    previous = json.loads(report_path.read_text(encoding="utf-8"))
    assert previous == report, (
        "The previously recorded pruning scope differs. Stop here."
    )
else:
    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

print("PRUNING SCOPE CHECK PASSED")
print(f"Transformer blocks: {number_of_blocks}")
print(f"Eligible linear layers: {len(eligible_layers)}")
print(f"Total parameters: {total_parameters:,}")
print(f"Eligible weights: {eligible_weights:,}")
print(
    "Eligible share of total parameters: "
    f"{100 * eligible_weights / total_parameters:.2f}%"
)
print(f"Initial eligible-weight sparsity: {100 * initial_sparsity:.6f}%")

print("\nFirst transformer block:")
for record in layer_records:
    if record["name"].startswith("model.layers.0."):
        print(f"  {record['name']}: {record['weight_shape']}")

print(f"\nSaved: {report_path}")
print("Model weights have NOT been modified.")


# %% CELL 13 — Implement and validate Wanda's core operations

import json
import hashlib
from pathlib import Path

import torch

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
SCRIPT_DIR = PROJECT_ROOT / "scripts"
SCRIPT_DIR.mkdir(parents=True, exist_ok=True)

assert "model" in globals(), "Run Cell 4 first."
model.eval()

# Save implementation source so it is included in future backups.
core_source = r'''
import torch

class ActivationStats:
    """Accumulate squared input activations per input channel."""

    def __init__(self, input_features, device):
        self.sum_squares = torch.zeros(
            input_features, dtype=torch.float32, device=device
        )
        self.samples = 0

    @torch.no_grad()
    def add(self, inputs):
        x = inputs.detach()
        if x.ndim == 2:
            x = x.unsqueeze(0)
        if x.ndim != 3:
            raise ValueError(f"Unexpected activation shape: {x.shape}")
        if x.shape[-1] != self.sum_squares.numel():
            raise ValueError("Input-channel count mismatch.")

        self.samples += x.shape[0]
        flat = x.reshape(-1, x.shape[-1]).float()
        self.sum_squares.add_(flat.square().sum(dim=0))

    def scale(self):
        if self.samples == 0:
            raise ValueError("No calibration activations collected.")
        return self.sum_squares / self.samples


@torch.no_grad()
def pruning_mask(weights, sparsity, activation_scale=None):
    """True entries identify weights selected for removal."""
    if weights.ndim != 2 or not 0 <= sparsity <= 1:
        raise ValueError("Expected matrix weights and sparsity in [0, 1].")

    scores = weights.detach().float().abs()

    if activation_scale is not None:
        scale = activation_scale.to(
            device=weights.device, dtype=torch.float32
        )
        if scale.shape != (weights.shape[1],):
            raise ValueError("Activation-scale shape mismatch.")
        if not torch.isfinite(scale).all() or (scale < 0).any():
            raise ValueError("Invalid activation statistics.")
        scores = scores * scale.sqrt().unsqueeze(0)

    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite pruning scores.")

    count = int(weights.shape[1] * sparsity)
    order = torch.argsort(scores, dim=1, stable=True)

    mask = torch.zeros_like(weights, dtype=torch.bool)
    mask.scatter_(1, order[:, :count], True)
    return mask
'''

script_path = SCRIPT_DIR / "pruning_core.py"
script_path.write_text(core_source, encoding="utf-8")
exec(compile(core_source, str(script_path), "exec"), globals())

# ---- Check 1: a hand-calculated example ----
weights = torch.tensor([
    [1.0, 2.0, 3.0, 4.0],
    [-1.0, -2.0, -3.0, -4.0],
])

# Wanda scores in both rows: [10, 2, 3, 4].
scale = torch.tensor([100.0, 1.0, 1.0, 1.0])

wanda_mask = pruning_mask(weights, 0.5, scale)
magnitude_mask = pruning_mask(weights, 0.5)

assert torch.equal(
    wanda_mask,
    torch.tensor([[False, True, True, False]]).repeat(2, 1),
)
assert torch.equal(
    magnitude_mask,
    torch.tensor([[True, True, False, False]]).repeat(2, 1),
)

# Check zero/full sparsity and deterministic tie handling.
assert not pruning_mask(weights, 0.0).any()
assert pruning_mask(weights, 1.0).all()
assert torch.equal(
    pruning_mask(torch.ones(1, 4), 0.5),
    torch.tensor([[True, True, False, False]]),
)

print("Hand-calculated scores, edge cases, and tie checks passed.")

# ---- Check 2: actual Qwen input activations ----
layer = model.model.layers[0].self_attn.q_proj
weight_before = layer.weight.detach().clone()

stats = ActivationStats(layer.in_features, layer.weight.device)
captured_inputs = []

def capture_inputs(module, args):
    x = args[0].detach()
    stats.add(x)
    captured_inputs.append(x.float().cpu())

samples_path = (
    PROJECT_ROOT / "data" / "calibration" / "c4_seed_42.json"
)
calibration_manifest = json.loads(
    (PROJECT_ROOT / "configs" / "calibration_manifest.json")
    .read_text(encoding="utf-8")
)

assert hashlib.sha256(samples_path.read_bytes()).hexdigest() == (
    calibration_manifest["draws"]["42"]["sha256"]
)

samples = json.loads(samples_path.read_text(encoding="utf-8"))

handle = layer.register_forward_pre_hook(capture_inputs)

try:
    with torch.inference_mode():
        # Short slices are used only for implementation validation.
        for sample in samples[:2]:
            input_ids = torch.tensor(
                [sample["input_ids"][:256]],
                dtype=torch.long,
                device="cuda:0",
            )

            # Backbone only: no vocabulary-sized language-model logits.
            outputs = model.model(
                input_ids=input_ids,
                use_cache=False,
            )
            del outputs
finally:
    handle.remove()

assert stats.samples == 2
assert len(captured_inputs) == 2

# Independent CPU calculation from the collected activations.
joined = torch.cat(captured_inputs, dim=0).double()
expected_scale = joined.square().sum(dim=(0, 1)) / joined.shape[0]
actual_scale = stats.scale().cpu().double()

torch.testing.assert_close(
    actual_scale,
    expected_scale,
    rtol=1e-4,
    atol=1e-6,
)

print("Activation accumulation matches the independent calculation.")

mask_checks = []

for sparsity in [0.2, 0.3, 0.5]:
    mask = pruning_mask(layer.weight, sparsity, stats.scale())
    expected_per_row = int(layer.in_features * sparsity)

    assert torch.all(mask.sum(dim=1) == expected_per_row)

    # Apply only to a COPY.
    pruned_copy = layer.weight.detach().clone()
    pruned_copy[mask] = 0

    assert torch.all(pruned_copy[mask] == 0)
    assert torch.equal(pruned_copy[~mask], layer.weight.detach()[~mask])

    mask_checks.append({
        "requested_sparsity": sparsity,
        "selected_weights_per_row": expected_per_row,
        "input_features": layer.in_features,
        "actual_mask_fraction": mask.float().mean().item(),
    })

    del pruned_copy, mask

assert torch.equal(layer.weight.detach(), weight_before)
print("Mask counts and surviving-weight preservation checks passed.")
print("Original Qwen weights are unchanged.")

report = {
    "status": "passed",
    "scope": "core operations only; full sequential pruning not yet validated",
    "layer": "model.layers.0.self_attn.q_proj",
    "validation_sequences": 2,
    "validation_sequence_length": 256,
    "activation_samples": stats.samples,
    "max_activation_scale_absolute_error": (
        actual_scale - expected_scale
    ).abs().max().item(),
    "mask_checks": mask_checks,
    "implementation_sha256": hashlib.sha256(
        script_path.read_bytes()
    ).hexdigest(),
}

report_path = PROJECT_ROOT / "results" / "pruning_core_validation.json"
report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

del weight_before, captured_inputs, joined, stats
torch.cuda.empty_cache()

print("\nPRUNING CORE VALIDATION PASSED")
print(json.dumps(report, indent=2))
print(f"\nImplementation: {script_path}")
print(f"Validation report: {report_path}")


# %% CELL 14 — Validate explicit block-by-block Qwen execution

import json
from pathlib import Path

import torch

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
SCRIPT_DIR = PROJECT_ROOT / "scripts"
SCRIPT_DIR.mkdir(parents=True, exist_ok=True)

assert "model" in globals(), "Run Cell 4 first."
assert model.config.model_type == "qwen2"
model.eval()

# Save helpers for the sequential pruning implementation.
adapter_source = r'''
import torch

def clone_tree(value):
    """Copy tensor-containing arguments without retaining computation graphs."""
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, tuple):
        return tuple(clone_tree(item) for item in value)
    if isinstance(value, list):
        return [clone_tree(item) for item in value]
    if isinstance(value, dict):
        return {key: clone_tree(item) for key, item in value.items()}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported block argument type: {type(value)}")


def trees_equal(left, right):
    if torch.is_tensor(left):
        return (
            torch.is_tensor(right)
            and left.shape == right.shape
            and left.dtype == right.dtype
            and torch.equal(left, right)
        )
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return (
            left.keys() == right.keys()
            and all(trees_equal(left[k], right[k]) for k in left)
        )
    if isinstance(left, (tuple, list)):
        return (
            len(left) == len(right)
            and all(trees_equal(a, b) for a, b in zip(left, right))
        )
    return left == right


def unpack_block_call(args, kwargs):
    """Separate hidden states from the block's other arguments."""
    kwargs = dict(kwargs)

    if len(args) == 1:
        hidden = args[0]
        if "hidden_states" in kwargs:
            raise ValueError("Hidden states supplied twice.")
    elif len(args) == 0 and "hidden_states" in kwargs:
        hidden = kwargs.pop("hidden_states")
    else:
        raise ValueError(
            f"Unexpected block call: {len(args)} positional arguments"
        )

    if not torch.is_tensor(hidden):
        raise TypeError("Expected tensor hidden states.")

    return hidden, kwargs


@torch.inference_mode()
def run_decoder_block(block, hidden_states, block_kwargs):
    output = block(hidden_states, **block_kwargs)

    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)) and torch.is_tensor(output[0]):
        return output[0]

    raise TypeError(f"Unexpected decoder output type: {type(output)}")
'''

adapter_path = SCRIPT_DIR / "qwen_block_adapter.py"
adapter_path.write_text(adapter_source, encoding="utf-8")
exec(compile(adapter_source, str(adapter_path), "exec"), globals())

samples = json.loads(
    (PROJECT_ROOT / "data" / "calibration" / "c4_seed_42.json")
    .read_text(encoding="utf-8")
)

blocks = model.model.layers
checks = []

for sample_index, sample in enumerate(samples[:2]):
    captured = {}
    handles = []

    def make_capture_hook(block_index):
        def hook(module, args, kwargs):
            hidden, other_kwargs = unpack_block_call(args, kwargs)

            captured[block_index] = {
                "kwargs": clone_tree(other_kwargs),
            }

            # Only the first block's input is needed for replay.
            if block_index == 0:
                captured[block_index]["hidden"] = hidden.detach().clone()

        return hook

    try:
        for block_index, block in enumerate(blocks):
            handles.append(
                block.register_forward_pre_hook(
                    make_capture_hook(block_index),
                    with_kwargs=True,
                )
            )

        input_ids = torch.tensor(
            [sample["input_ids"][:256]],
            dtype=torch.long,
            device="cuda:0",
        )

        with torch.inference_mode():
            normal_output = model.model(
                input_ids=input_ids,
                use_cache=False,
                return_dict=True,
            )
            expected = normal_output.last_hidden_state.detach().clone()
            del normal_output

    finally:
        for handle in handles:
            handle.remove()

    assert len(captured) == len(blocks), (
        "Did not capture every transformer block."
    )

    # Check whether the non-hidden-state arguments can be shared
    # across blocks for this architecture and input.
    first_kwargs = captured[0]["kwargs"]

    shared_arguments = all(
        trees_equal(first_kwargs, captured[index]["kwargs"])
        for index in range(len(blocks))
    )

    assert shared_arguments, (
        "Block arguments vary across layers; "
        "the sequential implementation must be adapted."
    )

    with torch.inference_mode():
        hidden = captured[0]["hidden"]

        for block in blocks:
            hidden = run_decoder_block(block, hidden, first_kwargs)

        # Qwen applies a final normalization after the decoder blocks.
        replayed = model.model.norm(hidden)

    assert torch.isfinite(replayed).all()

    torch.testing.assert_close(
        replayed,
        expected,
        rtol=1e-3,
        atol=1e-3,
    )

    difference = (
        replayed.float() - expected.float()
    ).abs()

    check = {
        "sample_index": sample_index,
        "sequence_length": input_ids.shape[1],
        "blocks": len(blocks),
        "shared_block_arguments": shared_arguments,
        "argument_names": sorted(first_kwargs.keys()),
        "max_absolute_difference": difference.max().item(),
        "mean_absolute_difference": difference.mean().item(),
    }

    checks.append(check)
    print(f"Sample {sample_index}: block replay passed.")
    print(json.dumps(check, indent=2))

    del captured, hidden, replayed, expected, difference
    del first_kwargs, input_ids

torch.cuda.empty_cache()

report = {
    "status": "passed",
    "purpose": "Validate Qwen sequential execution without pruning",
    "model_id": "Qwen/Qwen2.5-0.5B",
    "checks": checks,
}

report_path = (
    PROJECT_ROOT / "results" / "qwen_block_replay_validation.json"
)
report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\nBLOCK-BY-BLOCK EXECUTION VALIDATION PASSED")
print("Model weights have NOT been modified.")
print(f"Adapter saved: {adapter_path}")
print(f"Report saved: {report_path}")


# %% CELL 15 — First Wanda run: 20% sparsity, calibration seed 42

import gc
import json
import time
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
RUN_ID = "wanda_s20_seed42"
SPARSITY = 0.20
SEED = 42

RUN_DIR = PROJECT_ROOT / "results" / "qwen2_5_0_5b" / RUN_ID
MASK_DIR = PROJECT_ROOT / "data" / "pruning_masks"
RUN_DIR.mkdir(parents=True, exist_ok=True)
MASK_DIR.mkdir(parents=True, exist_ok=True)

assert "model" in globals(), "Run Cell 4 first."
assert "ActivationStats" in globals(), "Run Cell 13 first."
assert "run_decoder_block" in globals(), "Run Cell 14 first."
assert next(model.parameters()).device == torch.device("cuda:0")
assert next(model.parameters()).dtype == torch.float16
assert sum(p.numel() for p in model.parameters()) == 494032768

report_path = RUN_DIR / "pruning_report.json"
assert not report_path.exists(), (
    "This run already has a completed report. Do not prune again."
)

# Record the exact notebook cell as implementation evidence.
ipython = get_ipython()
(PROJECT_ROOT / "scripts" / "wanda_first_run_cell.py").write_text(
    ipython.history_manager.input_hist_raw[-1],
    encoding="utf-8",
)

model.eval()
model.requires_grad_(False)

TARGETS = {
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
}

blocks = model.model.layers

# Guard against accidentally pruning an already-pruned model.
initial_zeros = 0
eligible_count = 0

for name, module in model.named_modules():
    if (
        isinstance(module, nn.Linear)
        and name.startswith("model.layers.")
        and name.rsplit(".", 1)[-1] in TARGETS
    ):
        zeros = int((module.weight == 0).sum().item())
        count = module.weight.numel()
        assert zeros / count < 0.001, (
            f"{name} is already sparse. Reload the original model first."
        )
        initial_zeros += zeros
        eligible_count += count

assert eligible_count == 357826560

# Verify calibration data before using it.
cal_path = (
    PROJECT_ROOT / "data" / "calibration" / f"c4_seed_{SEED}.json"
)
cal_manifest = json.loads(
    (PROJECT_ROOT / "configs" / "calibration_manifest.json")
    .read_text(encoding="utf-8")
)
cal_hash = hashlib.sha256(cal_path.read_bytes()).hexdigest()
assert cal_hash == cal_manifest["draws"][str(SEED)]["sha256"]

samples = json.loads(cal_path.read_text(encoding="utf-8"))
assert len(samples) == 128
assert all(len(s["input_ids"]) == 2048 for s in samples)

sample_count = len(samples)
sequence_length = 2048
hidden_size = model.config.hidden_size

packed_masks = {}
layer_reports = []
shared_kwargs = None

gc.collect()
torch.cuda.empty_cache()
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats(0)
started = time.perf_counter()

# Approximately 448 MiB per buffer for this model/configuration.
inps = torch.empty(
    (sample_count, sequence_length, hidden_size),
    dtype=torch.float16,
    device="cuda:0",
)
outs = torch.empty_like(inps)

# Capture the inputs to the first decoder block, then stop execution.
class StopAtFirstBlock(Exception):
    pass

capture_index = 0

def capture_first_block(module, args, kwargs):
    global shared_kwargs

    hidden, other_kwargs = unpack_block_call(args, kwargs)

    assert hidden.shape == (1, sequence_length, hidden_size)
    assert other_kwargs.get("past_key_values") is None
    assert not other_kwargs.get("use_cache", False)

    if shared_kwargs is None:
        shared_kwargs = clone_tree(other_kwargs)
    else:
        assert trees_equal(shared_kwargs, other_kwargs), (
            "Calibration examples require different block arguments."
        )

    inps[capture_index].copy_(hidden[0])
    raise StopAtFirstBlock()

handle = blocks[0].register_forward_pre_hook(
    capture_first_block, with_kwargs=True
)

print("Capturing calibration inputs...", flush=True)

try:
    with torch.inference_mode():
        for capture_index, sample in enumerate(samples):
            ids = torch.tensor(
                [sample["input_ids"]],
                dtype=torch.long,
                device="cuda:0",
            )
            try:
                model.model(input_ids=ids, use_cache=False)
            except StopAtFirstBlock:
                pass
            else:
                raise RuntimeError("First-block capture did not trigger.")
finally:
    handle.remove()

assert shared_kwargs is not None
assert torch.isfinite(inps).all()

print("Calibration inputs captured. Starting sequential pruning.", flush=True)

with torch.inference_mode():
    for block_index, block in enumerate(blocks):
        block_started = time.perf_counter()

        projections = {
            name: module
            for name, module in block.named_modules()
            if (
                isinstance(module, nn.Linear)
                and name.rsplit(".", 1)[-1] in TARGETS
            )
        }
        assert len(projections) == 7

        statistics = {
            name: ActivationStats(module.in_features, module.weight.device)
            for name, module in projections.items()
        }

        handles = []

        def make_stats_hook(name):
            def hook(module, args):
                statistics[name].add(args[0])
            return hook

        try:
            for name, module in projections.items():
                handles.append(
                    module.register_forward_pre_hook(make_stats_hook(name))
                )

            # Collect all statistics with this block still unpruned.
            for sample_index in range(sample_count):
                block_output = run_decoder_block(
                    block, inps[sample_index:sample_index + 1], shared_kwargs
                )
                del block_output
        finally:
            for hook_handle in handles:
                hook_handle.remove()

        # Apply each mask only after statistics collection is complete.
        for name, module in projections.items():
            stats = statistics[name]
            assert stats.samples == sample_count

            mask = pruning_mask(
                module.weight, SPARSITY, stats.scale()
            )
            selected_per_row = int(module.in_features * SPARSITY)
            assert torch.all(mask.sum(dim=1) == selected_per_row)

            full_name = f"model.layers.{block_index}.{name}"
            selected_count = int(mask.sum().item())

            # Bit-packed masks are sufficient to reconstruct pruning later.
            packed_masks[full_name] = np.packbits(
                mask.cpu().numpy().reshape(-1),
                bitorder="little",
            )

            module.weight.masked_fill_(mask, 0)

            layer_reports.append({
                "name": full_name,
                "shape": list(module.weight.shape),
                "weights": module.weight.numel(),
                "selected_count": selected_count,
                "actual_zero_count": int(
                    (module.weight == 0).sum().item()
                ),
            })
            del mask

        # Recompute outputs AFTER pruning.
        # These become the calibration inputs for the next block.
        for sample_index in range(sample_count):
            block_output = run_decoder_block(
                block, inps[sample_index:sample_index + 1], shared_kwargs
            )
            outs[sample_index].copy_(block_output[0])
            del block_output

        assert torch.isfinite(outs).all(), (
            f"Non-finite activations after block {block_index}."
        )

        inps, outs = outs, inps
        del statistics

        torch.cuda.synchronize()
        print(
            f"  Block {block_index + 1:02d}/{len(blocks)} complete | "
            f"{time.perf_counter() - block_started:.1f} seconds",
            flush=True,
        )

torch.cuda.synchronize()
pruning_seconds = time.perf_counter() - started
peak_allocated = torch.cuda.max_memory_allocated(0) / (1024 ** 3)

assert len(layer_reports) == 168

mask_path = MASK_DIR / f"qwen2_5_0_5b_{RUN_ID}.npz"
np.savez_compressed(mask_path, **packed_masks)

# Verify that the saved mask arrays can be read back exactly.
with np.load(mask_path, allow_pickle=False) as saved:
    assert set(saved.files) == set(packed_masks)
    for name, packed in packed_masks.items():
        assert np.array_equal(saved[name], packed)

model_record = json.loads(
    (PROJECT_ROOT / "configs" / "qwen2_5_0_5b_revision.json")
    .read_text(encoding="utf-8")
)

selected_total = sum(r["selected_count"] for r in layer_reports)
zero_total = sum(r["actual_zero_count"] for r in layer_reports)

report = {
    "status": "completed",
    "run_id": RUN_ID,
    "model": model_record,
    "requested_eligible_sparsity": SPARSITY,
    "selected_mask_fraction": selected_total / eligible_count,
    "actual_eligible_zero_fraction": zero_total / eligible_count,
    "initial_eligible_zero_count": initial_zeros,
    "eligible_weights": eligible_count,
    "calibration_seed": SEED,
    "calibration_sha256": cal_hash,
    "calibration_sequences": sample_count,
    "sequence_length": sequence_length,
    "pruning_seconds_including_input_capture": pruning_seconds,
    "pruning_peak_allocated_GiB": peak_allocated,
    "mask_path": str(mask_path),
    "mask_sha256": hashlib.sha256(mask_path.read_bytes()).hexdigest(),
    "mask_bitorder": "little",
    "sequential_pruned_output_propagation": True,
    "layers": layer_reports,
}

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

# Mark the in-memory model so later evaluation can use the correct identity.
model._compression_run_id = RUN_ID

del inps, outs, shared_kwargs, packed_masks
gc.collect()
torch.cuda.empty_cache()

print("\nWANDA PRUNING COMPLETE")
print(f"Run: {RUN_ID}")
print(f"Selected mask fraction: {selected_total / eligible_count:.6%}")
print(f"Actual eligible-weight sparsity: {zero_total / eligible_count:.6%}")
print(f"Preparation time: {pruning_seconds / 60:.2f} minutes")
print(f"Peak allocated GPU memory: {peak_allocated:.3f} GiB")
print(f"Masks saved: {mask_path}")
print(f"Report saved: {report_path}")
print("The model in GPU memory is now Wanda-pruned.")


# %% CELL 16 — WikiText-2 evaluation of Wanda 20%, seed 42

import json
import math
import time
import hashlib
from pathlib import Path

import torch

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
RUN_ID = "wanda_s20_seed42"
MODEL_RESULTS = PROJECT_ROOT / "results" / "qwen2_5_0_5b"
RUN_DIR = MODEL_RESULTS / RUN_ID

assert "model" in globals(), "The pruned model must be loaded."
assert "score_window" in globals(), "Run Cell 7 to define the scorer."
assert getattr(model, "_compression_run_id", None) == RUN_ID, (
    "The loaded model is not marked as this pruning run. "
    "Stop here; do not rerun pruning."
)

model.eval()

baseline = json.loads(
    (MODEL_RESULTS / "fp16_wikitext2_test.json").read_text(
        encoding="utf-8"
    )
)
pruning_report = json.loads(
    (RUN_DIR / "pruning_report.json").read_text(encoding="utf-8")
)
manifest = json.loads(
    (PROJECT_ROOT / "configs" / "evaluation_manifest.json")
    .read_text(encoding="utf-8")
)

assert pruning_report["status"] == "completed"
assert pruning_report["model"] == baseline["run_spec"]["model"]
assert next(model.parameters()).dtype == torch.float16
assert next(model.parameters()).device == torch.device("cuda:0")
assert model.config._attn_implementation == (
    baseline["run_spec"]["attention_implementation"]
)

# Check that the loaded model still has the recorded sparsity.
modules = dict(model.named_modules())
for record in pruning_report["layers"]:
    weight = modules[record["name"]].weight
    assert int((weight == 0).sum().item()) == record["actual_zero_count"], (
        f"Sparsity mismatch in {record['name']}"
    )

entry = manifest["wikitext2_test"]
data_path = Path(entry["path"])
assert hashlib.sha256(data_path.read_bytes()).hexdigest() == (
    baseline["run_spec"]["dataset_sha256"]
)

rows = [
    json.loads(line)
    for line in data_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
text = "\n\n".join(row["text"] for row in rows)

token_ids = tokenizer(
    text,
    add_special_tokens=False,
    truncation=False,
    return_attention_mask=False,
    verbose=False,
)["input_ids"]

token_hash = hashlib.sha256(
    json.dumps(token_ids, separators=(",", ":")).encode("utf-8")
).hexdigest()

assert token_hash == baseline["run_spec"]["token_ids_sha256"], (
    "Tokenized evaluation data differs from the baseline."
)

protocol = baseline["run_spec"]["protocol"]
WINDOW_LENGTH = protocol["window_length"]
STRIDE = protocol["stride"]

sequence = torch.tensor([token_ids], dtype=torch.long)

run_spec = {
    **baseline["run_spec"],
    "method": RUN_ID,
    "torch_version": torch.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "pruning_mask_sha256": pruning_report["mask_sha256"],
    "calibration_sha256": pruning_report["calibration_sha256"],
}

result_path = RUN_DIR / "wikitext2_test.json"

if result_path.exists():
    saved = json.loads(result_path.read_text(encoding="utf-8"))
    assert saved["run_spec"] == run_spec, (
        "Existing result uses different settings. Stop here."
    )
    print("Matching completed result already exists:")
    print(json.dumps(saved["summary"], indent=2))

else:
    with torch.inference_mode():
        warmup = model(
            input_ids=sequence[:, :32].to("cuda:0"),
            use_cache=False,
        )
    del warmup

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(0)

    started = time.perf_counter()
    previous_end = 0
    total_nll = 0.0
    total_scored = 0
    windows = []

    print(f"Evaluating {RUN_ID} on WikiText-2...", flush=True)

    for begin in range(0, len(token_ids), STRIDE):
        end = min(begin + WINDOW_LENGTH, len(token_ids))
        window = sequence[:, begin:end]
        labels = window.clone()

        context_only = max(0, previous_end - begin)
        labels[:, :context_only] = -100

        positions = (
            torch.where(labels[0, 1:] != -100)[0] + begin + 1
        )
        assert torch.equal(
            positions,
            torch.arange(max(1, previous_end), end),
        ), "Missing or duplicated target positions."

        scores = score_window(window, labels)

        total_nll += scores["nll_sum"]
        total_scored += scores["scored_tokens"]
        windows.append({"begin": begin, "end": end, **scores})
        previous_end = end

        if len(windows) % 25 == 0 or end == len(token_ids):
            print(
                f"  {100 * total_scored / (len(token_ids) - 1):.1f}% | "
                f"{time.perf_counter() - started:.1f} seconds",
                flush=True,
            )

        if end == len(token_ids):
            break

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    assert total_scored == baseline["summary"]["scored_tokens"]

    mean_nll = total_nll / total_scored
    assert math.isfinite(mean_nll)
    perplexity = math.exp(mean_nll)
    baseline_ppl = baseline["summary"]["perplexity"]

    summary = {
        "input_tokens": len(token_ids),
        "scored_tokens": total_scored,
        "windows": len(windows),
        "mean_nll": mean_nll,
        "perplexity": perplexity,
        "baseline_perplexity": baseline_ppl,
        "perplexity_change": perplexity - baseline_ppl,
        "perplexity_relative_change_percent": (
            100 * (perplexity / baseline_ppl - 1)
        ),
        "evaluation_seconds": elapsed,
        "evaluation_peak_allocated_GiB": (
            torch.cuda.max_memory_allocated(0) / (1024 ** 3)
        ),
        "evaluation_peak_reserved_GiB": (
            torch.cuda.max_memory_reserved(0) / (1024 ** 3)
        ),
    }

    temporary = result_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps({
            "run_spec": run_spec,
            "summary": summary,
            "windows": windows,
        }, indent=2),
        encoding="utf-8",
    )
    temporary.replace(result_path)

    print("\nWANDA WIKITEXT-2 EVALUATION COMPLETE")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved: {result_path}")


# %% CELL 17 — Multiple-choice evaluation: Wanda 20%, seed 42

import json
import time
import hashlib
import importlib.metadata as metadata
from pathlib import Path

import torch

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
RUN_ID = "wanda_s20_seed42"
MODEL_RESULTS = PROJECT_ROOT / "results" / "qwen2_5_0_5b"
RUN_DIR = MODEL_RESULTS / RUN_ID

assert "model" in globals(), "The pruned model must be loaded."
assert "prepare_mc_example" in globals(), "Cell 9 functions are required."
assert "score_answer" in globals(), "Cell 9 functions are required."
assert getattr(model, "_compression_run_id", None) == RUN_ID, (
    "The loaded model does not match this pruning run. Stop here."
)
assert next(model.parameters()).dtype == torch.float16
assert next(model.parameters()).device == torch.device("cuda:0")

model.eval()

manifest = json.loads(
    (PROJECT_ROOT / "configs" / "evaluation_manifest.json")
    .read_text(encoding="utf-8")
)
pruning_report = json.loads(
    (RUN_DIR / "pruning_report.json").read_text(encoding="utf-8")
)

# Verify the recorded sparsity is still present.
modules = dict(model.named_modules())
for record in pruning_report["layers"]:
    assert int(
        (modules[record["name"]].weight == 0).sum().item()
    ) == record["actual_zero_count"], (
        f"Sparsity mismatch: {record['name']}"
    )

def save_atomic(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2), encoding="utf-8"
    )
    temporary.replace(path)

tasks = [
    ("arc_easy", "arc_easy_test"),
    ("arc_challenge", "arc_challenge_test"),
    ("hellaswag", "hellaswag_validation_2000"),
]

all_summaries = {}

for task, dataset_key in tasks:
    baseline = json.loads(
        (MODEL_RESULTS / f"fp16_{dataset_key}.json")
        .read_text(encoding="utf-8")
    )

    assert baseline["run_spec"]["model"] == pruning_report["model"]
    assert baseline["run_spec"]["attention_implementation"] == (
        model.config._attn_implementation
    )

    entry = manifest[dataset_key]
    data_path = Path(entry["path"])
    data_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()

    assert data_hash == baseline["run_spec"]["dataset_sha256"], (
        f"Evaluation data differs from baseline: {dataset_key}"
    )

    rows = [
        json.loads(line)
        for line in data_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == baseline["summary"]["examples"]

    run_spec = {
        **baseline["run_spec"],
        "method": RUN_ID,
        "torch": torch.__version__,
        "transformers": metadata.version("transformers"),
        "gpu": torch.cuda.get_device_name(0),
        "pruning_mask_sha256": pruning_report["mask_sha256"],
        "calibration_sha256": pruning_report["calibration_sha256"],
    }

    result_path = RUN_DIR / f"{dataset_key}.json"
    progress_path = RUN_DIR / f"{dataset_key}.progress.json"

    if result_path.exists():
        saved = json.loads(result_path.read_text(encoding="utf-8"))
        assert saved["run_spec"] == run_spec
        all_summaries[task] = saved["summary"]

        print(f"\n{task}: completed result already exists.")
        print(json.dumps(saved["summary"], indent=2))
        continue

    if progress_path.exists():
        progress = json.loads(
            progress_path.read_text(encoding="utf-8")
        )
        assert progress["run_spec"] == run_spec
        records = progress["records"]
        elapsed_saved = progress["evaluation_seconds"]
    else:
        records = []
        elapsed_saved = 0.0

    assert len(records) <= len(rows)
    assert all(
        record["row_index"] == index
        for index, record in enumerate(records)
    )

    print(
        f"\nRunning {task}: "
        f"{len(records):,}/{len(rows):,} already completed",
        flush=True,
    )

    torch.cuda.synchronize()
    segment_start = time.perf_counter()

    for row_index in range(len(records), len(rows)):
        example = prepare_mc_example(task, rows[row_index])

        scores = [
            score_answer(example["prompt"], answer)
            for answer in example["choices"]
        ]

        raw_prediction = max(
            range(len(scores)),
            key=lambda i: scores[i]["log_probability"],
        )
        normalized_prediction = max(
            range(len(scores)),
            key=lambda i: scores[i]["char_normalized_score"],
        )

        gold = example["gold_index"]

        records.append({
            "row_index": row_index,
            "source_id": str(
                rows[row_index].get(
                    "id", rows[row_index].get("ind", row_index)
                )
            ),
            "gold_index": gold,
            "raw_prediction": raw_prediction,
            "normalized_prediction": normalized_prediction,
            "raw_correct": raw_prediction == gold,
            "normalized_correct": normalized_prediction == gold,
            "scores": scores,
        })

        if len(records) % 25 == 0 or len(records) == len(rows):
            torch.cuda.synchronize()
            elapsed_saved += time.perf_counter() - segment_start

            save_atomic(progress_path, {
                "run_spec": run_spec,
                "evaluation_seconds": elapsed_saved,
                "records": records,
            })

            if len(records) % 100 == 0 or len(records) == len(rows):
                print(
                    f"  {len(records):,}/{len(rows):,} | "
                    f"{elapsed_saved / 60:.1f} minutes",
                    flush=True,
                )

            segment_start = time.perf_counter()

    raw_correct = sum(r["raw_correct"] for r in records)
    normalized_correct = sum(
        r["normalized_correct"] for r in records
    )

    accuracy = raw_correct / len(records)
    normalized_accuracy = normalized_correct / len(records)

    summary = {
        "examples": len(records),
        "raw_correct": raw_correct,
        "accuracy": accuracy,
        "normalized_correct": normalized_correct,
        "accuracy_char_normalized": normalized_accuracy,
        "raw_change_percentage_points": 100 * (
            accuracy - baseline["summary"]["accuracy"]
        ),
        "normalized_change_percentage_points": 100 * (
            normalized_accuracy
            - baseline["summary"]["accuracy_char_normalized"]
        ),
        "evaluation_seconds": elapsed_saved,
    }

    save_atomic(result_path, {
        "run_spec": run_spec,
        "summary": summary,
        "records": records,
    })

    all_summaries[task] = summary

    print(f"\n{task} COMPLETE")
    print(json.dumps(summary, indent=2))

print("\nWANDA MULTIPLE-CHOICE EVALUATION COMPLETE")
print(json.dumps(all_summaries, indent=2))


# %% CELL 18 — Paired analysis of the first Wanda configuration

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
MODEL_RESULTS = PROJECT_ROOT / "results" / "qwen2_5_0_5b"
RUN_ID = "wanda_s20_seed42"
RUN_DIR = MODEL_RESULTS / RUN_ID

BOOTSTRAP_REPEATS = 10000
BOOTSTRAP_SEED = 2026
rng = np.random.default_rng(BOOTSTRAP_SEED)

tasks = [
    ("ARC-Easy", "arc_easy_test"),
    ("ARC-Challenge", "arc_challenge_test"),
    ("HellaSwag", "hellaswag_validation_2000"),
]

analysis_rows = []

for task_name, dataset_key in tasks:
    baseline = json.loads(
        (MODEL_RESULTS / f"fp16_{dataset_key}.json")
        .read_text(encoding="utf-8")
    )
    pruned = json.loads(
        (RUN_DIR / f"{dataset_key}.json")
        .read_text(encoding="utf-8")
    )

    assert baseline["run_spec"]["dataset_sha256"] == (
        pruned["run_spec"]["dataset_sha256"]
    )
    assert baseline["run_spec"]["protocol"] == (
        pruned["run_spec"]["protocol"]
    )

    base_records = baseline["records"]
    pruned_records = pruned["records"]

    assert len(base_records) == len(pruned_records)

    for base_record, pruned_record in zip(base_records, pruned_records):
        for key in ["row_index", "source_id", "gold_index"]:
            assert base_record[key] == pruned_record[key], (
                f"Example alignment mismatch: {task_name}, {key}"
            )

    for metric_name, correct_key in [
        ("Raw accuracy", "raw_correct"),
        ("Character-normalized accuracy", "normalized_correct"),
    ]:
        base_correct = np.array(
            [r[correct_key] for r in base_records],
            dtype=bool,
        )
        pruned_correct = np.array(
            [r[correct_key] for r in pruned_records],
            dtype=bool,
        )

        both_correct = int((base_correct & pruned_correct).sum())
        improved = int((~base_correct & pruned_correct).sum())
        worsened = int((base_correct & ~pruned_correct).sum())
        both_wrong = int((~base_correct & ~pruned_correct).sum())

        n = len(base_correct)

        # Each question has a paired accuracy difference of:
        # -1: pruning broke it, 0: unchanged correctness, +1: pruning fixed it.
        #
        # Resampling these category counts is equivalent to an
        # example-level paired bootstrap for the mean accuracy difference.
        probabilities = np.array([
            worsened,
            both_correct + both_wrong,
            improved,
        ], dtype=float) / n

        bootstrap_counts = rng.multinomial(
            n,
            probabilities,
            size=BOOTSTRAP_REPEATS,
        )

        bootstrap_changes = 100 * (
            bootstrap_counts[:, 2] - bootstrap_counts[:, 0]
        ) / n

        lower, upper = np.quantile(
            bootstrap_changes, [0.025, 0.975]
        )

        analysis_rows.append({
            "task": task_name,
            "metric": metric_name,
            "examples": n,
            "baseline_accuracy_percent": 100 * base_correct.mean(),
            "pruned_accuracy_percent": 100 * pruned_correct.mean(),
            "change_percentage_points": 100 * (improved - worsened) / n,
            "ci95_lower_pp": float(lower),
            "ci95_upper_pp": float(upper),
            "both_correct": both_correct,
            "improved_questions": improved,
            "worsened_questions": worsened,
            "both_wrong": both_wrong,
        })

table = pd.DataFrame(analysis_rows)
csv_path = RUN_DIR / "paired_accuracy_analysis.csv"
table.to_csv(csv_path, index=False)

report = {
    "run_id": RUN_ID,
    "method": "example-level paired percentile bootstrap",
    "bootstrap_repeats": BOOTSTRAP_REPEATS,
    "bootstrap_seed": BOOTSTRAP_SEED,
    "confidence_level": 0.95,
    "scope": (
        "Uncertainty from resampling evaluated examples; "
        "does not include calibration variability."
    ),
    "multiple_comparison_adjustment": False,
    "results": analysis_rows,
}

report_path = RUN_DIR / "paired_accuracy_analysis.json"
report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("PAIRED ANALYSIS COMPLETE\n")
print(table[[
    "task",
    "metric",
    "change_percentage_points",
    "ci95_lower_pp",
    "ci95_upper_pp",
    "improved_questions",
    "worsened_questions",
]].round(3).to_string(index=False))

print(f"\nSaved: {csv_path}")
print(f"Saved: {report_path}")


# %% CELL 19 — Wanda 20% sparsity, calibration seed 43

import gc
import json
import time
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
RUN_ID = "wanda_s20_seed43"
SPARSITY = 0.20
SEED = 43

RUN_DIR = PROJECT_ROOT / "results" / "qwen2_5_0_5b" / RUN_ID
MASK_DIR = PROJECT_ROOT / "data" / "pruning_masks"
RUN_DIR.mkdir(parents=True, exist_ok=True)
MASK_DIR.mkdir(parents=True, exist_ok=True)

assert "model" in globals(), "Run Cell 4 first."
assert "ActivationStats" in globals(), "Run Cell 13 first."
assert "run_decoder_block" in globals(), "Run Cell 14 first."
assert next(model.parameters()).device == torch.device("cuda:0")
assert next(model.parameters()).dtype == torch.float16
assert sum(p.numel() for p in model.parameters()) == 494032768
assert not hasattr(model, "_compression_run_id"), (
    "The loaded model is already marked as compressed. "
    "Reload the original model using Cell 4."
)

report_path = RUN_DIR / "pruning_report.json"
assert not report_path.exists(), (
    "Seed 43 already has a completed report. Do not prune again."
)

# Preserve this run's implementation separately.
ipython = get_ipython()
(PROJECT_ROOT / "scripts" / f"{RUN_ID}_cell.py").write_text(
    ipython.history_manager.input_hist_raw[-1],
    encoding="utf-8",
)

model.eval()
model.requires_grad_(False)

TARGETS = {
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
}

blocks = model.model.layers

# Guard against pruning an already-pruned model.
initial_zeros = 0
eligible_count = 0

for name, module in model.named_modules():
    if (
        isinstance(module, nn.Linear)
        and name.startswith("model.layers.")
        and name.rsplit(".", 1)[-1] in TARGETS
    ):
        zeros = int((module.weight == 0).sum().item())
        count = module.weight.numel()

        assert zeros / count < 0.001, (
            f"{name} is already sparse. "
            "Reload the original model using Cell 4."
        )

        initial_zeros += zeros
        eligible_count += count

assert eligible_count == 357826560

# Verify seed-43 calibration data.
cal_path = (
    PROJECT_ROOT / "data" / "calibration" / f"c4_seed_{SEED}.json"
)
cal_manifest = json.loads(
    (PROJECT_ROOT / "configs" / "calibration_manifest.json")
    .read_text(encoding="utf-8")
)

cal_hash = hashlib.sha256(cal_path.read_bytes()).hexdigest()
assert cal_hash == cal_manifest["draws"][str(SEED)]["sha256"]

samples = json.loads(cal_path.read_text(encoding="utf-8"))
assert len(samples) == 128
assert all(len(sample["input_ids"]) == 2048 for sample in samples)

sample_count = len(samples)
sequence_length = 2048
hidden_size = model.config.hidden_size

packed_masks = {}
layer_reports = []
shared_kwargs = None

gc.collect()
torch.cuda.empty_cache()
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats(0)
started = time.perf_counter()

inps = torch.empty(
    (sample_count, sequence_length, hidden_size),
    dtype=torch.float16,
    device="cuda:0",
)
outs = torch.empty_like(inps)

class StopAtFirstBlock(Exception):
    pass

capture_index = 0

def capture_first_block(module, args, kwargs):
    global shared_kwargs

    hidden, other_kwargs = unpack_block_call(args, kwargs)

    assert hidden.shape == (1, sequence_length, hidden_size)
    assert other_kwargs.get("past_key_values") is None
    assert not other_kwargs.get("use_cache", False)

    if shared_kwargs is None:
        shared_kwargs = clone_tree(other_kwargs)
    else:
        assert trees_equal(shared_kwargs, other_kwargs), (
            "Calibration examples require different block arguments."
        )

    inps[capture_index].copy_(hidden[0])
    raise StopAtFirstBlock()

handle = blocks[0].register_forward_pre_hook(
    capture_first_block,
    with_kwargs=True,
)

print(f"Run: {RUN_ID}")
print("Capturing calibration inputs...", flush=True)

try:
    with torch.inference_mode():
        for capture_index, sample in enumerate(samples):
            ids = torch.tensor(
                [sample["input_ids"]],
                dtype=torch.long,
                device="cuda:0",
            )

            try:
                model.model(input_ids=ids, use_cache=False)
            except StopAtFirstBlock:
                pass
            else:
                raise RuntimeError("First-block capture did not trigger.")
finally:
    handle.remove()

assert shared_kwargs is not None
assert torch.isfinite(inps).all()

print(
    "Calibration inputs captured. Starting sequential pruning.",
    flush=True,
)

with torch.inference_mode():
    for block_index, block in enumerate(blocks):
        block_started = time.perf_counter()

        projections = {
            name: module
            for name, module in block.named_modules()
            if (
                isinstance(module, nn.Linear)
                and name.rsplit(".", 1)[-1] in TARGETS
            )
        }
        assert len(projections) == 7

        statistics = {
            name: ActivationStats(
                module.in_features,
                module.weight.device,
            )
            for name, module in projections.items()
        }

        handles = []

        def make_stats_hook(name):
            def hook(module, args):
                statistics[name].add(args[0])
            return hook

        try:
            for name, module in projections.items():
                handles.append(
                    module.register_forward_pre_hook(
                        make_stats_hook(name)
                    )
                )

            # Collect statistics before pruning this block.
            for sample_index in range(sample_count):
                block_output = run_decoder_block(
                    block,
                    inps[sample_index:sample_index + 1],
                    shared_kwargs,
                )
                del block_output
        finally:
            for hook_handle in handles:
                hook_handle.remove()

        # Apply the masks after collecting all statistics.
        for name, module in projections.items():
            stats = statistics[name]
            assert stats.samples == sample_count

            mask = pruning_mask(
                module.weight,
                SPARSITY,
                stats.scale(),
            )

            selected_per_row = int(module.in_features * SPARSITY)
            assert torch.all(mask.sum(dim=1) == selected_per_row)

            full_name = f"model.layers.{block_index}.{name}"
            selected_count = int(mask.sum().item())

            packed_masks[full_name] = np.packbits(
                mask.cpu().numpy().reshape(-1),
                bitorder="little",
            )

            module.weight.masked_fill_(mask, 0)

            layer_reports.append({
                "name": full_name,
                "shape": list(module.weight.shape),
                "weights": module.weight.numel(),
                "selected_count": selected_count,
                "actual_zero_count": int(
                    (module.weight == 0).sum().item()
                ),
            })

            del mask

        # Pass the newly pruned block's outputs to the next block.
        for sample_index in range(sample_count):
            block_output = run_decoder_block(
                block,
                inps[sample_index:sample_index + 1],
                shared_kwargs,
            )
            outs[sample_index].copy_(block_output[0])
            del block_output

        assert torch.isfinite(outs).all(), (
            f"Non-finite activations after block {block_index}."
        )

        inps, outs = outs, inps
        del statistics

        torch.cuda.synchronize()

        print(
            f"  Block {block_index + 1:02d}/{len(blocks)} complete | "
            f"{time.perf_counter() - block_started:.1f} seconds",
            flush=True,
        )

torch.cuda.synchronize()
pruning_seconds = time.perf_counter() - started
peak_allocated = torch.cuda.max_memory_allocated(0) / (1024 ** 3)

assert len(layer_reports) == 168

mask_path = MASK_DIR / f"qwen2_5_0_5b_{RUN_ID}.npz"
np.savez_compressed(mask_path, **packed_masks)

with np.load(mask_path, allow_pickle=False) as saved:
    assert set(saved.files) == set(packed_masks)
    for name, packed in packed_masks.items():
        assert np.array_equal(saved[name], packed)

model_record = json.loads(
    (PROJECT_ROOT / "configs" / "qwen2_5_0_5b_revision.json")
    .read_text(encoding="utf-8")
)

selected_total = sum(r["selected_count"] for r in layer_reports)
zero_total = sum(r["actual_zero_count"] for r in layer_reports)

report = {
    "status": "completed",
    "run_id": RUN_ID,
    "model": model_record,
    "requested_eligible_sparsity": SPARSITY,
    "selected_mask_fraction": selected_total / eligible_count,
    "actual_eligible_zero_fraction": zero_total / eligible_count,
    "initial_eligible_zero_count": initial_zeros,
    "eligible_weights": eligible_count,
    "calibration_seed": SEED,
    "calibration_sha256": cal_hash,
    "calibration_sequences": sample_count,
    "sequence_length": sequence_length,
    "pruning_seconds_including_input_capture": pruning_seconds,
    "pruning_peak_allocated_GiB": peak_allocated,
    "mask_path": str(mask_path),
    "mask_sha256": hashlib.sha256(mask_path.read_bytes()).hexdigest(),
    "mask_bitorder": "little",
    "sequential_pruned_output_propagation": True,
    "layers": layer_reports,
}

temporary_report = report_path.with_suffix(".json.tmp")
temporary_report.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)
temporary_report.replace(report_path)

model._compression_run_id = RUN_ID

del inps, outs, shared_kwargs, packed_masks
gc.collect()
torch.cuda.empty_cache()

print("\nWANDA PRUNING COMPLETE")
print(f"Run: {RUN_ID}")
print(f"Selected mask fraction: {selected_total / eligible_count:.6%}")
print(f"Actual eligible-weight sparsity: {zero_total / eligible_count:.6%}")
print(f"Preparation time: {pruning_seconds / 60:.2f} minutes")
print(f"Peak allocated GPU memory: {peak_allocated:.3f} GiB")
print(f"Masks saved: {mask_path}")
print(f"Report saved: {report_path}")
print("The model in GPU memory is now Wanda-pruned using seed 43.")


# %% CELL 20 — WikiText-2 evaluation: Wanda 20%, seed 43

import gc
import json
import math
import time
import hashlib
from pathlib import Path

import torch

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
RUN_ID = "wanda_s20_seed43"
MODEL_RESULTS = PROJECT_ROOT / "results" / "qwen2_5_0_5b"
RUN_DIR = MODEL_RESULTS / RUN_ID

assert "model" in globals(), "The pruned model must be loaded."
assert "score_window" in globals(), "Cell 7's scorer is required."
assert getattr(model, "_compression_run_id", None) == RUN_ID, (
    "The loaded model is not the seed-43 configuration. Stop here."
)

# Release temporary references that may retain previous model weights.
# The current model itself remains loaded.
for variable_name in [
    "eligible_layers", "layer", "modules", "weight",
    "projections", "block", "module",
]:
    globals().pop(variable_name, None)

gc.collect()
torch.cuda.empty_cache()
model.eval()

baseline = json.loads(
    (MODEL_RESULTS / "fp16_wikitext2_test.json")
    .read_text(encoding="utf-8")
)
pruning_report = json.loads(
    (RUN_DIR / "pruning_report.json")
    .read_text(encoding="utf-8")
)
manifest = json.loads(
    (PROJECT_ROOT / "configs" / "evaluation_manifest.json")
    .read_text(encoding="utf-8")
)

assert pruning_report["status"] == "completed"
assert pruning_report["model"] == baseline["run_spec"]["model"]
assert next(model.parameters()).dtype == torch.float16
assert next(model.parameters()).device == torch.device("cuda:0")
assert model.config._attn_implementation == (
    baseline["run_spec"]["attention_implementation"]
)

# Confirm that the loaded model matches the recorded sparsity.
current_modules = dict(model.named_modules())
for record in pruning_report["layers"]:
    current_weight = current_modules[record["name"]].weight
    assert int((current_weight == 0).sum().item()) == (
        record["actual_zero_count"]
    ), f"Sparsity mismatch: {record['name']}"

del current_modules, current_weight

entry = manifest["wikitext2_test"]
data_path = Path(entry["path"])

assert hashlib.sha256(data_path.read_bytes()).hexdigest() == (
    baseline["run_spec"]["dataset_sha256"]
)

rows = [
    json.loads(line)
    for line in data_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
text = "\n\n".join(row["text"] for row in rows)

token_ids = tokenizer(
    text,
    add_special_tokens=False,
    truncation=False,
    return_attention_mask=False,
    verbose=False,
)["input_ids"]

token_hash = hashlib.sha256(
    json.dumps(token_ids, separators=(",", ":")).encode("utf-8")
).hexdigest()

assert token_hash == baseline["run_spec"]["token_ids_sha256"], (
    "Evaluation tokens differ from the baseline."
)

protocol = baseline["run_spec"]["protocol"]
WINDOW_LENGTH = protocol["window_length"]
STRIDE = protocol["stride"]

sequence = torch.tensor([token_ids], dtype=torch.long)

run_spec = {
    **baseline["run_spec"],
    "method": RUN_ID,
    "torch_version": torch.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "pruning_mask_sha256": pruning_report["mask_sha256"],
    "calibration_sha256": pruning_report["calibration_sha256"],
}

result_path = RUN_DIR / "wikitext2_test.json"

if result_path.exists():
    saved = json.loads(result_path.read_text(encoding="utf-8"))
    assert saved["run_spec"] == run_spec, (
        "Existing result uses different settings. Stop here."
    )
    print("Matching completed result already exists:")
    print(json.dumps(saved["summary"], indent=2))

else:
    with torch.inference_mode():
        warmup = model(
            input_ids=sequence[:, :32].to("cuda:0"),
            use_cache=False,
        )
    del warmup

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(0)

    started = time.perf_counter()
    previous_end = 0
    total_nll = 0.0
    total_scored = 0
    windows = []

    print(f"Evaluating {RUN_ID} on WikiText-2...", flush=True)

    for begin in range(0, len(token_ids), STRIDE):
        end = min(begin + WINDOW_LENGTH, len(token_ids))
        window = sequence[:, begin:end]
        labels = window.clone()

        context_only = max(0, previous_end - begin)
        labels[:, :context_only] = -100

        positions = (
            torch.where(labels[0, 1:] != -100)[0] + begin + 1
        )
        assert torch.equal(
            positions,
            torch.arange(max(1, previous_end), end),
        ), "Missing or duplicated target positions."

        scores = score_window(window, labels)

        total_nll += scores["nll_sum"]
        total_scored += scores["scored_tokens"]
        windows.append({"begin": begin, "end": end, **scores})
        previous_end = end

        if len(windows) % 25 == 0 or end == len(token_ids):
            print(
                f"  {100 * total_scored / (len(token_ids) - 1):.1f}% | "
                f"{time.perf_counter() - started:.1f} seconds",
                flush=True,
            )

        if end == len(token_ids):
            break

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    assert total_scored == baseline["summary"]["scored_tokens"]

    mean_nll = total_nll / total_scored
    assert math.isfinite(mean_nll)

    perplexity = math.exp(mean_nll)
    baseline_ppl = baseline["summary"]["perplexity"]

    summary = {
        "input_tokens": len(token_ids),
        "scored_tokens": total_scored,
        "windows": len(windows),
        "mean_nll": mean_nll,
        "perplexity": perplexity,
        "baseline_perplexity": baseline_ppl,
        "perplexity_change": perplexity - baseline_ppl,
        "perplexity_relative_change_percent": (
            100 * (perplexity / baseline_ppl - 1)
        ),
        "evaluation_seconds": elapsed,
        "evaluation_peak_allocated_GiB": (
            torch.cuda.max_memory_allocated(0) / (1024 ** 3)
        ),
        "evaluation_peak_reserved_GiB": (
            torch.cuda.max_memory_reserved(0) / (1024 ** 3)
        ),
    }

    temporary = result_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps({
            "run_spec": run_spec,
            "summary": summary,
            "windows": windows,
        }, indent=2),
        encoding="utf-8",
    )
    temporary.replace(result_path)

    print("\nSEED-43 WIKITEXT-2 EVALUATION COMPLETE")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved: {result_path}")


# %% CELL 21 — Multiple-choice evaluation: Wanda 20%, seed 43

import json
import time
import hashlib
import importlib.metadata as metadata
from pathlib import Path

import torch

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
RUN_ID = "wanda_s20_seed43"
MODEL_RESULTS = PROJECT_ROOT / "results" / "qwen2_5_0_5b"
RUN_DIR = MODEL_RESULTS / RUN_ID

assert "model" in globals(), "The pruned model must be loaded."
assert "prepare_mc_example" in globals(), "Cell 9 functions are required."
assert "score_answer" in globals(), "Cell 9 functions are required."
assert getattr(model, "_compression_run_id", None) == RUN_ID, (
    "The loaded model does not match seed 43. Stop here."
)
assert next(model.parameters()).dtype == torch.float16
assert next(model.parameters()).device == torch.device("cuda:0")

model.eval()

manifest = json.loads(
    (PROJECT_ROOT / "configs" / "evaluation_manifest.json")
    .read_text(encoding="utf-8")
)
pruning_report = json.loads(
    (RUN_DIR / "pruning_report.json").read_text(encoding="utf-8")
)

assert pruning_report["status"] == "completed"
assert pruning_report["calibration_seed"] == 43

# Verify the loaded model's recorded sparsity.
current_modules = dict(model.named_modules())

for record in pruning_report["layers"]:
    assert int(
        (current_modules[record["name"]].weight == 0).sum().item()
    ) == record["actual_zero_count"], (
        f"Sparsity mismatch: {record['name']}"
    )

del current_modules

def save_atomic(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)

tasks = [
    ("arc_easy", "arc_easy_test"),
    ("arc_challenge", "arc_challenge_test"),
    ("hellaswag", "hellaswag_validation_2000"),
]

all_summaries = {}

for task, dataset_key in tasks:
    baseline = json.loads(
        (MODEL_RESULTS / f"fp16_{dataset_key}.json")
        .read_text(encoding="utf-8")
    )

    assert baseline["run_spec"]["model"] == pruning_report["model"]
    assert baseline["run_spec"]["attention_implementation"] == (
        model.config._attn_implementation
    )

    entry = manifest[dataset_key]
    data_path = Path(entry["path"])
    data_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()

    assert data_hash == baseline["run_spec"]["dataset_sha256"], (
        f"Evaluation data differs from baseline: {dataset_key}"
    )

    rows = [
        json.loads(line)
        for line in data_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == baseline["summary"]["examples"]

    run_spec = {
        **baseline["run_spec"],
        "method": RUN_ID,
        "torch": torch.__version__,
        "transformers": metadata.version("transformers"),
        "gpu": torch.cuda.get_device_name(0),
        "pruning_mask_sha256": pruning_report["mask_sha256"],
        "calibration_sha256": pruning_report["calibration_sha256"],
    }

    result_path = RUN_DIR / f"{dataset_key}.json"
    progress_path = RUN_DIR / f"{dataset_key}.progress.json"

    if result_path.exists():
        saved = json.loads(result_path.read_text(encoding="utf-8"))
        assert saved["run_spec"] == run_spec, (
            f"Existing result settings differ: {task}"
        )

        all_summaries[task] = saved["summary"]
        print(f"\n{task}: completed result already exists.")
        print(json.dumps(saved["summary"], indent=2))
        continue

    if progress_path.exists():
        progress = json.loads(
            progress_path.read_text(encoding="utf-8")
        )
        assert progress["run_spec"] == run_spec, (
            f"Checkpoint settings differ: {task}"
        )

        records = progress["records"]
        elapsed_saved = progress["evaluation_seconds"]
    else:
        records = []
        elapsed_saved = 0.0

    assert len(records) <= len(rows)
    assert all(
        record["row_index"] == index
        for index, record in enumerate(records)
    )

    print(
        f"\nRunning {task}: "
        f"{len(records):,}/{len(rows):,} already completed",
        flush=True,
    )

    torch.cuda.synchronize()
    segment_start = time.perf_counter()

    for row_index in range(len(records), len(rows)):
        example = prepare_mc_example(task, rows[row_index])

        scores = [
            score_answer(example["prompt"], answer)
            for answer in example["choices"]
        ]

        raw_prediction = max(
            range(len(scores)),
            key=lambda i: scores[i]["log_probability"],
        )
        normalized_prediction = max(
            range(len(scores)),
            key=lambda i: scores[i]["char_normalized_score"],
        )

        gold = example["gold_index"]

        records.append({
            "row_index": row_index,
            "source_id": str(
                rows[row_index].get(
                    "id", rows[row_index].get("ind", row_index)
                )
            ),
            "gold_index": gold,
            "raw_prediction": raw_prediction,
            "normalized_prediction": normalized_prediction,
            "raw_correct": raw_prediction == gold,
            "normalized_correct": normalized_prediction == gold,
            "scores": scores,
        })

        if len(records) % 25 == 0 or len(records) == len(rows):
            torch.cuda.synchronize()
            elapsed_saved += time.perf_counter() - segment_start

            save_atomic(progress_path, {
                "run_spec": run_spec,
                "evaluation_seconds": elapsed_saved,
                "records": records,
            })

            if len(records) % 100 == 0 or len(records) == len(rows):
                print(
                    f"  {len(records):,}/{len(rows):,} | "
                    f"{elapsed_saved / 60:.1f} minutes",
                    flush=True,
                )

            segment_start = time.perf_counter()

    raw_correct = sum(r["raw_correct"] for r in records)
    normalized_correct = sum(
        r["normalized_correct"] for r in records
    )

    accuracy = raw_correct / len(records)
    normalized_accuracy = normalized_correct / len(records)

    summary = {
        "examples": len(records),
        "raw_correct": raw_correct,
        "accuracy": accuracy,
        "normalized_correct": normalized_correct,
        "accuracy_char_normalized": normalized_accuracy,
        "raw_change_percentage_points": 100 * (
            accuracy - baseline["summary"]["accuracy"]
        ),
        "normalized_change_percentage_points": 100 * (
            normalized_accuracy
            - baseline["summary"]["accuracy_char_normalized"]
        ),
        "evaluation_seconds": elapsed_saved,
    }

    save_atomic(result_path, {
        "run_spec": run_spec,
        "summary": summary,
        "records": records,
    })

    all_summaries[task] = summary

    print(f"\n{task} COMPLETE")
    print(json.dumps(summary, indent=2))

print("\nSEED-43 MULTIPLE-CHOICE EVALUATION COMPLETE")
print(json.dumps(all_summaries, indent=2))


# %% CELL 22 — Paired analysis: Wanda 20%, calibration seed 43

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
MODEL_RESULTS = PROJECT_ROOT / "results" / "qwen2_5_0_5b"
RUN_ID = "wanda_s20_seed43"
RUN_DIR = MODEL_RESULTS / RUN_ID

BOOTSTRAP_REPEATS = 10000
BOOTSTRAP_SEED = 2026
rng = np.random.default_rng(BOOTSTRAP_SEED)

tasks = [
    ("ARC-Easy", "arc_easy_test"),
    ("ARC-Challenge", "arc_challenge_test"),
    ("HellaSwag", "hellaswag_validation_2000"),
]

analysis_rows = []

for task_name, dataset_key in tasks:
    baseline = json.loads(
        (MODEL_RESULTS / f"fp16_{dataset_key}.json")
        .read_text(encoding="utf-8")
    )
    pruned = json.loads(
        (RUN_DIR / f"{dataset_key}.json")
        .read_text(encoding="utf-8")
    )

    assert pruned["run_spec"]["method"] == RUN_ID
    assert baseline["run_spec"]["dataset_sha256"] == (
        pruned["run_spec"]["dataset_sha256"]
    )
    assert baseline["run_spec"]["protocol"] == (
        pruned["run_spec"]["protocol"]
    )

    base_records = baseline["records"]
    pruned_records = pruned["records"]

    assert len(base_records) == len(pruned_records)

    for base_record, pruned_record in zip(base_records, pruned_records):
        for key in ["row_index", "source_id", "gold_index"]:
            assert base_record[key] == pruned_record[key], (
                f"Example alignment mismatch: {task_name}, {key}"
            )

    for metric_name, correct_key in [
        ("Raw accuracy", "raw_correct"),
        ("Character-normalized accuracy", "normalized_correct"),
    ]:
        base_correct = np.array(
            [record[correct_key] for record in base_records],
            dtype=bool,
        )
        pruned_correct = np.array(
            [record[correct_key] for record in pruned_records],
            dtype=bool,
        )

        both_correct = int((base_correct & pruned_correct).sum())
        improved = int((~base_correct & pruned_correct).sum())
        worsened = int((base_correct & ~pruned_correct).sum())
        both_wrong = int((~base_correct & ~pruned_correct).sum())

        n = len(base_correct)

        assert both_correct + improved + worsened + both_wrong == n

        probabilities = np.array([
            worsened,
            both_correct + both_wrong,
            improved,
        ], dtype=float) / n

        bootstrap_counts = rng.multinomial(
            n,
            probabilities,
            size=BOOTSTRAP_REPEATS,
        )

        bootstrap_changes = 100 * (
            bootstrap_counts[:, 2] - bootstrap_counts[:, 0]
        ) / n

        lower, upper = np.quantile(
            bootstrap_changes, [0.025, 0.975]
        )

        analysis_rows.append({
            "task": task_name,
            "metric": metric_name,
            "examples": n,
            "baseline_accuracy_percent": 100 * base_correct.mean(),
            "pruned_accuracy_percent": 100 * pruned_correct.mean(),
            "change_percentage_points": 100 * (improved - worsened) / n,
            "ci95_lower_pp": float(lower),
            "ci95_upper_pp": float(upper),
            "both_correct": both_correct,
            "improved_questions": improved,
            "worsened_questions": worsened,
            "both_wrong": both_wrong,
        })

table = pd.DataFrame(analysis_rows)
csv_path = RUN_DIR / "paired_accuracy_analysis.csv"
table.to_csv(csv_path, index=False)

report = {
    "run_id": RUN_ID,
    "method": "example-level paired percentile bootstrap",
    "bootstrap_repeats": BOOTSTRAP_REPEATS,
    "bootstrap_seed": BOOTSTRAP_SEED,
    "confidence_level": 0.95,
    "scope": (
        "Uncertainty from resampling evaluated examples; "
        "does not include calibration variability."
    ),
    "multiple_comparison_adjustment": False,
    "results": analysis_rows,
}

report_path = RUN_DIR / "paired_accuracy_analysis.json"
report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("SEED-43 PAIRED ANALYSIS COMPLETE\n")
print(table[[
    "task",
    "metric",
    "change_percentage_points",
    "ci95_lower_pp",
    "ci95_upper_pp",
    "improved_questions",
    "worsened_questions",
]].round(3).to_string(index=False))

print(f"\nSaved: {csv_path}")
print(f"Saved: {report_path}")


# %% CELL 23 — Reload the dense model and run Wanda 20%, seed 44

import gc
import json
import time
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
RUN_ID = "wanda_s20_seed44"
SPARSITY = 0.20
SEED = 44

RUN_DIR = PROJECT_ROOT / "results" / "qwen2_5_0_5b" / RUN_ID
MASK_DIR = PROJECT_ROOT / "data" / "pruning_masks"
SCRIPT_DIR = PROJECT_ROOT / "scripts"

for directory in [RUN_DIR, MASK_DIR, SCRIPT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

report_path = RUN_DIR / "pruning_report.json"
assert not report_path.exists(), (
    "Seed 44 already has a completed report. Do not prune again."
)
assert torch.cuda.is_available(), "Enable the GPU first."

# Restore validated helper definitions from saved implementation files.
for filename in ["pruning_core.py", "qwen_block_adapter.py"]:
    path = SCRIPT_DIR / filename
    assert path.is_file(), f"Missing implementation: {path}"
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"),
         globals())

# Save this cell as implementation evidence.
(SCRIPT_DIR / f"{RUN_ID}_cell.py").write_text(
    get_ipython().history_manager.input_hist_raw[-1],
    encoding="utf-8",
)

model_record = json.loads(
    (PROJECT_ROOT / "configs" / "qwen2_5_0_5b_revision.json")
    .read_text(encoding="utf-8")
)

# Release references to previous models before loading fresh weights.
for variable_name in [
    "model", "blocks", "block", "layer", "module", "modules",
    "current_modules", "current_weight", "weight",
    "eligible_layers", "projections", "statistics", "stats",
    "inps", "outs", "shared_kwargs", "outputs", "output",
    "forward_output", "warmup",
]:
    globals().pop(variable_name, None)

gc.collect()
torch.cuda.empty_cache()

print("Reloading the original dense Qwen2.5-0.5B...", flush=True)

model = AutoModelForCausalLM.from_pretrained(
    model_record["model_id"],
    revision=model_record["revision"],
    cache_dir=str(PROJECT_ROOT / "model_cache"),
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
    trust_remote_code=False,
)
model.eval()
model.requires_grad_(False)

assert sum(p.numel() for p in model.parameters()) == 494032768
assert {str(p.device) for p in model.parameters()} == {"cuda:0"}

TARGETS = {
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
}

blocks = model.model.layers
initial_zeros = 0
eligible_count = 0

for name, module in model.named_modules():
    if (
        isinstance(module, nn.Linear)
        and name.startswith("model.layers.")
        and name.rsplit(".", 1)[-1] in TARGETS
    ):
        count = module.weight.numel()
        zeros = int((module.weight == 0).sum().item())

        assert zeros / count < 0.001, (
            f"Unexpected sparsity in freshly loaded layer: {name}"
        )
        initial_zeros += zeros
        eligible_count += count

assert eligible_count == 357826560
print("Original dense weights verified.")

# Verify seed-44 calibration data.
cal_path = (
    PROJECT_ROOT / "data" / "calibration" / f"c4_seed_{SEED}.json"
)
cal_manifest = json.loads(
    (PROJECT_ROOT / "configs" / "calibration_manifest.json")
    .read_text(encoding="utf-8")
)

cal_hash = hashlib.sha256(cal_path.read_bytes()).hexdigest()
assert cal_hash == cal_manifest["draws"][str(SEED)]["sha256"]

samples = json.loads(cal_path.read_text(encoding="utf-8"))
assert len(samples) == 128
assert all(len(sample["input_ids"]) == 2048 for sample in samples)

sample_count = len(samples)
sequence_length = 2048
hidden_size = model.config.hidden_size

packed_masks = {}
layer_reports = []
shared_kwargs = None

gc.collect()
torch.cuda.empty_cache()
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats(0)
started = time.perf_counter()

inps = torch.empty(
    (sample_count, sequence_length, hidden_size),
    dtype=torch.float16,
    device="cuda:0",
)
outs = torch.empty_like(inps)

class StopAtFirstBlock(Exception):
    pass

capture_index = 0

def capture_first_block(module, args, kwargs):
    global shared_kwargs

    hidden, other_kwargs = unpack_block_call(args, kwargs)

    assert hidden.shape == (1, sequence_length, hidden_size)
    assert other_kwargs.get("past_key_values") is None
    assert not other_kwargs.get("use_cache", False)

    if shared_kwargs is None:
        shared_kwargs = clone_tree(other_kwargs)
    else:
        assert trees_equal(shared_kwargs, other_kwargs), (
            "Calibration examples require different block arguments."
        )

    inps[capture_index].copy_(hidden[0])
    raise StopAtFirstBlock()

handle = blocks[0].register_forward_pre_hook(
    capture_first_block, with_kwargs=True
)

print(f"Run: {RUN_ID}")
print("Capturing calibration inputs...", flush=True)

try:
    with torch.inference_mode():
        for capture_index, sample in enumerate(samples):
            ids = torch.tensor(
                [sample["input_ids"]],
                dtype=torch.long,
                device="cuda:0",
            )
            try:
                model.model(input_ids=ids, use_cache=False)
            except StopAtFirstBlock:
                pass
            else:
                raise RuntimeError("First-block capture did not trigger.")
finally:
    handle.remove()

assert shared_kwargs is not None
assert torch.isfinite(inps).all()

print("Starting sequential pruning...", flush=True)

with torch.inference_mode():
    for block_index, block in enumerate(blocks):
        block_started = time.perf_counter()

        projections = {
            name: module
            for name, module in block.named_modules()
            if (
                isinstance(module, nn.Linear)
                and name.rsplit(".", 1)[-1] in TARGETS
            )
        }
        assert len(projections) == 7

        statistics = {
            name: ActivationStats(
                module.in_features, module.weight.device
            )
            for name, module in projections.items()
        }

        handles = []

        def make_stats_hook(name):
            def hook(module, args):
                statistics[name].add(args[0])
            return hook

        try:
            for name, module in projections.items():
                handles.append(
                    module.register_forward_pre_hook(make_stats_hook(name))
                )

            for sample_index in range(sample_count):
                block_output = run_decoder_block(
                    block,
                    inps[sample_index:sample_index + 1],
                    shared_kwargs,
                )
                del block_output
        finally:
            for hook_handle in handles:
                hook_handle.remove()

        for name, module in projections.items():
            stats = statistics[name]
            assert stats.samples == sample_count

            mask = pruning_mask(
                module.weight, SPARSITY, stats.scale()
            )

            selected_per_row = int(module.in_features * SPARSITY)
            assert torch.all(mask.sum(dim=1) == selected_per_row)

            full_name = f"model.layers.{block_index}.{name}"
            selected_count = int(mask.sum().item())

            packed_masks[full_name] = np.packbits(
                mask.cpu().numpy().reshape(-1),
                bitorder="little",
            )

            module.weight.masked_fill_(mask, 0)

            layer_reports.append({
                "name": full_name,
                "shape": list(module.weight.shape),
                "weights": module.weight.numel(),
                "selected_count": selected_count,
                "actual_zero_count": int(
                    (module.weight == 0).sum().item()
                ),
            })
            del mask

        # Propagate outputs from the pruned block.
        for sample_index in range(sample_count):
            block_output = run_decoder_block(
                block,
                inps[sample_index:sample_index + 1],
                shared_kwargs,
            )
            outs[sample_index].copy_(block_output[0])
            del block_output

        assert torch.isfinite(outs).all(), (
            f"Non-finite activations after block {block_index}."
        )

        inps, outs = outs, inps
        del statistics

        torch.cuda.synchronize()
        print(
            f"  Block {block_index + 1:02d}/{len(blocks)} complete | "
            f"{time.perf_counter() - block_started:.1f} seconds",
            flush=True,
        )

torch.cuda.synchronize()
pruning_seconds = time.perf_counter() - started
peak_allocated = torch.cuda.max_memory_allocated(0) / (1024 ** 3)

assert len(layer_reports) == 168

mask_path = MASK_DIR / f"qwen2_5_0_5b_{RUN_ID}.npz"
np.savez_compressed(mask_path, **packed_masks)

with np.load(mask_path, allow_pickle=False) as saved:
    assert set(saved.files) == set(packed_masks)
    for name, packed in packed_masks.items():
        assert np.array_equal(saved[name], packed)

selected_total = sum(r["selected_count"] for r in layer_reports)
zero_total = sum(r["actual_zero_count"] for r in layer_reports)

report = {
    "status": "completed",
    "run_id": RUN_ID,
    "model": model_record,
    "requested_eligible_sparsity": SPARSITY,
    "selected_mask_fraction": selected_total / eligible_count,
    "actual_eligible_zero_fraction": zero_total / eligible_count,
    "initial_eligible_zero_count": initial_zeros,
    "eligible_weights": eligible_count,
    "calibration_seed": SEED,
    "calibration_sha256": cal_hash,
    "calibration_sequences": sample_count,
    "sequence_length": sequence_length,
    "pruning_seconds_including_input_capture": pruning_seconds,
    "pruning_peak_allocated_GiB": peak_allocated,
    "mask_path": str(mask_path),
    "mask_sha256": hashlib.sha256(mask_path.read_bytes()).hexdigest(),
    "mask_bitorder": "little",
    "sequential_pruned_output_propagation": True,
    "layers": layer_reports,
}

temporary = report_path.with_suffix(".json.tmp")
temporary.write_text(
    json.dumps(report, indent=2), encoding="utf-8"
)
temporary.replace(report_path)

model._compression_run_id = RUN_ID

del inps, outs, shared_kwargs, packed_masks
gc.collect()
torch.cuda.empty_cache()

print("\nSEED-44 WANDA PRUNING COMPLETE")
print(f"Run: {RUN_ID}")
print(f"Selected mask fraction: {selected_total / eligible_count:.6%}")
print(f"Actual eligible-weight sparsity: {zero_total / eligible_count:.6%}")
print(f"Preparation time: {pruning_seconds / 60:.2f} minutes")
print(f"Peak allocated GPU memory: {peak_allocated:.3f} GiB")
print(f"Masks saved: {mask_path}")
print(f"Report saved: {report_path}")
print("Keep this seed-44 model loaded for evaluation.")


# %% CELL 24 — All four benchmarks: Wanda 20%, seed 44

import gc
import json
import math
import time
import hashlib
import importlib.metadata as metadata
from pathlib import Path

import torch

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
RUN_ID = "wanda_s20_seed44"
MODEL_RESULTS = PROJECT_ROOT / "results" / "qwen2_5_0_5b"
RUN_DIR = MODEL_RESULTS / RUN_ID

assert "model" in globals(), "The pruned model must be loaded."
assert "score_window" in globals(), "Cell 7's scorer is required."
assert "prepare_mc_example" in globals(), "Cell 9 functions are required."
assert "score_answer" in globals(), "Cell 9 functions are required."
assert getattr(model, "_compression_run_id", None) == RUN_ID, (
    "The loaded model is not the seed-44 configuration."
)
assert next(model.parameters()).dtype == torch.float16
assert next(model.parameters()).device == torch.device("cuda:0")

model.eval()

def save_atomic(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2), encoding="utf-8"
    )
    temporary.replace(path)

manifest = json.loads(
    (PROJECT_ROOT / "configs" / "evaluation_manifest.json")
    .read_text(encoding="utf-8")
)
pruning_report = json.loads(
    (RUN_DIR / "pruning_report.json").read_text(encoding="utf-8")
)

assert pruning_report["status"] == "completed"
assert pruning_report["calibration_seed"] == 44

current_modules = dict(model.named_modules())
for record in pruning_report["layers"]:
    assert int(
        (current_modules[record["name"]].weight == 0).sum().item()
    ) == record["actual_zero_count"], (
        f"Sparsity mismatch: {record['name']}"
    )
del current_modules

all_summaries = {}

# --------------------------------------------------
# 1. WikiText-2
# --------------------------------------------------

baseline = json.loads(
    (MODEL_RESULTS / "fp16_wikitext2_test.json")
    .read_text(encoding="utf-8")
)

assert baseline["run_spec"]["model"] == pruning_report["model"]
assert baseline["run_spec"]["attention_implementation"] == (
    model.config._attn_implementation
)

entry = manifest["wikitext2_test"]
data_path = Path(entry["path"])

assert hashlib.sha256(data_path.read_bytes()).hexdigest() == (
    baseline["run_spec"]["dataset_sha256"]
)

rows = [
    json.loads(line)
    for line in data_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

token_ids = tokenizer(
    "\n\n".join(row["text"] for row in rows),
    add_special_tokens=False,
    truncation=False,
    return_attention_mask=False,
    verbose=False,
)["input_ids"]

token_hash = hashlib.sha256(
    json.dumps(token_ids, separators=(",", ":")).encode("utf-8")
).hexdigest()

assert token_hash == baseline["run_spec"]["token_ids_sha256"]

protocol = baseline["run_spec"]["protocol"]
window_length = protocol["window_length"]
stride = protocol["stride"]
sequence = torch.tensor([token_ids], dtype=torch.long)

run_spec = {
    **baseline["run_spec"],
    "method": RUN_ID,
    "torch_version": torch.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "pruning_mask_sha256": pruning_report["mask_sha256"],
    "calibration_sha256": pruning_report["calibration_sha256"],
}

result_path = RUN_DIR / "wikitext2_test.json"

if result_path.exists():
    saved = json.loads(result_path.read_text(encoding="utf-8"))
    assert saved["run_spec"] == run_spec
    all_summaries["wikitext2"] = saved["summary"]
    print("WikiText-2: matching completed result already exists.")

else:
    with torch.inference_mode():
        warmup = model(
            input_ids=sequence[:, :32].to("cuda:0"),
            use_cache=False,
        )
    del warmup

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(0)

    started = time.perf_counter()
    previous_end = 0
    total_nll = 0.0
    total_scored = 0
    windows = []

    print("\nRunning WikiText-2...", flush=True)

    for begin in range(0, len(token_ids), stride):
        end = min(begin + window_length, len(token_ids))
        window = sequence[:, begin:end]
        labels = window.clone()

        context_only = max(0, previous_end - begin)
        labels[:, :context_only] = -100

        positions = (
            torch.where(labels[0, 1:] != -100)[0] + begin + 1
        )
        assert torch.equal(
            positions, torch.arange(max(1, previous_end), end)
        )

        scores = score_window(window, labels)
        total_nll += scores["nll_sum"]
        total_scored += scores["scored_tokens"]
        windows.append({"begin": begin, "end": end, **scores})
        previous_end = end

        if len(windows) % 25 == 0 or end == len(token_ids):
            print(
                f"  {100 * total_scored / (len(token_ids) - 1):.1f}% | "
                f"{time.perf_counter() - started:.1f} seconds",
                flush=True,
            )

        if end == len(token_ids):
            break

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    assert total_scored == baseline["summary"]["scored_tokens"]

    mean_nll = total_nll / total_scored
    assert math.isfinite(mean_nll)

    perplexity = math.exp(mean_nll)
    baseline_ppl = baseline["summary"]["perplexity"]

    summary = {
        "input_tokens": len(token_ids),
        "scored_tokens": total_scored,
        "windows": len(windows),
        "mean_nll": mean_nll,
        "perplexity": perplexity,
        "baseline_perplexity": baseline_ppl,
        "perplexity_change": perplexity - baseline_ppl,
        "perplexity_relative_change_percent": (
            100 * (perplexity / baseline_ppl - 1)
        ),
        "evaluation_seconds": elapsed,
        "evaluation_peak_allocated_GiB": (
            torch.cuda.max_memory_allocated(0) / (1024 ** 3)
        ),
        "evaluation_peak_reserved_GiB": (
            torch.cuda.max_memory_reserved(0) / (1024 ** 3)
        ),
    }

    save_atomic(result_path, {
        "run_spec": run_spec,
        "summary": summary,
        "windows": windows,
    })

    all_summaries["wikitext2"] = summary

print("\nWikiText-2 COMPLETE")
print(json.dumps(all_summaries["wikitext2"], indent=2))

# --------------------------------------------------
# 2. ARC-Easy, ARC-Challenge, and HellaSwag
# --------------------------------------------------

tasks = [
    ("arc_easy", "arc_easy_test"),
    ("arc_challenge", "arc_challenge_test"),
    ("hellaswag", "hellaswag_validation_2000"),
]

for task, dataset_key in tasks:
    baseline = json.loads(
        (MODEL_RESULTS / f"fp16_{dataset_key}.json")
        .read_text(encoding="utf-8")
    )

    assert baseline["run_spec"]["model"] == pruning_report["model"]
    assert baseline["run_spec"]["attention_implementation"] == (
        model.config._attn_implementation
    )

    entry = manifest[dataset_key]
    data_path = Path(entry["path"])
    data_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()

    assert data_hash == baseline["run_spec"]["dataset_sha256"]

    rows = [
        json.loads(line)
        for line in data_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == baseline["summary"]["examples"]

    run_spec = {
        **baseline["run_spec"],
        "method": RUN_ID,
        "torch": torch.__version__,
        "transformers": metadata.version("transformers"),
        "gpu": torch.cuda.get_device_name(0),
        "pruning_mask_sha256": pruning_report["mask_sha256"],
        "calibration_sha256": pruning_report["calibration_sha256"],
    }

    result_path = RUN_DIR / f"{dataset_key}.json"
    progress_path = RUN_DIR / f"{dataset_key}.progress.json"

    if result_path.exists():
        saved = json.loads(result_path.read_text(encoding="utf-8"))
        assert saved["run_spec"] == run_spec
        all_summaries[task] = saved["summary"]
        print(f"\n{task}: matching completed result already exists.")
        print(json.dumps(saved["summary"], indent=2))
        continue

    if progress_path.exists():
        progress = json.loads(
            progress_path.read_text(encoding="utf-8")
        )
        assert progress["run_spec"] == run_spec
        records = progress["records"]
        elapsed_saved = progress["evaluation_seconds"]
    else:
        records = []
        elapsed_saved = 0.0

    assert len(records) <= len(rows)
    assert all(
        record["row_index"] == index
        for index, record in enumerate(records)
    )

    print(
        f"\nRunning {task}: "
        f"{len(records):,}/{len(rows):,} already completed",
        flush=True,
    )

    torch.cuda.synchronize()
    segment_start = time.perf_counter()

    for row_index in range(len(records), len(rows)):
        example = prepare_mc_example(task, rows[row_index])

        scores = [
            score_answer(example["prompt"], answer)
            for answer in example["choices"]
        ]

        raw_prediction = max(
            range(len(scores)),
            key=lambda i: scores[i]["log_probability"],
        )
        normalized_prediction = max(
            range(len(scores)),
            key=lambda i: scores[i]["char_normalized_score"],
        )

        gold = example["gold_index"]

        records.append({
            "row_index": row_index,
            "source_id": str(
                rows[row_index].get(
                    "id", rows[row_index].get("ind", row_index)
                )
            ),
            "gold_index": gold,
            "raw_prediction": raw_prediction,
            "normalized_prediction": normalized_prediction,
            "raw_correct": raw_prediction == gold,
            "normalized_correct": normalized_prediction == gold,
            "scores": scores,
        })

        if len(records) % 25 == 0 or len(records) == len(rows):
            torch.cuda.synchronize()
            elapsed_saved += time.perf_counter() - segment_start

            save_atomic(progress_path, {
                "run_spec": run_spec,
                "evaluation_seconds": elapsed_saved,
                "records": records,
            })

            if len(records) % 100 == 0 or len(records) == len(rows):
                print(
                    f"  {len(records):,}/{len(rows):,} | "
                    f"{elapsed_saved / 60:.1f} minutes",
                    flush=True,
                )

            segment_start = time.perf_counter()

    raw_correct = sum(r["raw_correct"] for r in records)
    normalized_correct = sum(
        r["normalized_correct"] for r in records
    )

    accuracy = raw_correct / len(records)
    normalized_accuracy = normalized_correct / len(records)

    summary = {
        "examples": len(records),
        "raw_correct": raw_correct,
        "accuracy": accuracy,
        "normalized_correct": normalized_correct,
        "accuracy_char_normalized": normalized_accuracy,
        "raw_change_percentage_points": 100 * (
            accuracy - baseline["summary"]["accuracy"]
        ),
        "normalized_change_percentage_points": 100 * (
            normalized_accuracy
            - baseline["summary"]["accuracy_char_normalized"]
        ),
        "evaluation_seconds": elapsed_saved,
    }

    save_atomic(result_path, {
        "run_spec": run_spec,
        "summary": summary,
        "records": records,
    })

    all_summaries[task] = summary

    print(f"\n{task} COMPLETE")
    print(json.dumps(summary, indent=2))

print("\nSEED-44 ALL FOUR BENCHMARKS COMPLETE")
print(json.dumps(all_summaries, indent=2))


# %% CELL 25 — Summarize Wanda 20% across seeds and analyze seed 44

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
MODEL_RESULTS = PROJECT_ROOT / "results" / "qwen2_5_0_5b"
SUMMARY_DIR = MODEL_RESULTS / "summaries"
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44]

metric_specs = [
    ("WikiText-2", "wikitext2_test", "perplexity", 1),
    ("ARC-Easy", "arc_easy_test", "accuracy", 100),
    ("ARC-Easy", "arc_easy_test", "accuracy_char_normalized", 100),
    ("ARC-Challenge", "arc_challenge_test", "accuracy", 100),
    (
        "ARC-Challenge",
        "arc_challenge_test",
        "accuracy_char_normalized",
        100,
    ),
    ("HellaSwag", "hellaswag_validation_2000", "accuracy", 100),
    (
        "HellaSwag",
        "hellaswag_validation_2000",
        "accuracy_char_normalized",
        100,
    ),
]

summary_rows = []

for task, filename, metric, multiplier in metric_specs:
    baseline = json.loads(
        (MODEL_RESULTS / f"fp16_{filename}.json")
        .read_text(encoding="utf-8")
    )

    values = []

    for seed in SEEDS:
        run_id = f"wanda_s20_seed{seed}"
        result = json.loads(
            (MODEL_RESULTS / run_id / f"{filename}.json")
            .read_text(encoding="utf-8")
        )

        assert result["run_spec"]["method"] == run_id
        assert result["run_spec"]["model"] == baseline["run_spec"]["model"]
        assert result["run_spec"]["dataset_sha256"] == (
            baseline["run_spec"]["dataset_sha256"]
        )
        assert result["run_spec"]["protocol"] == baseline["run_spec"]["protocol"]

        values.append(result["summary"][metric] * multiplier)

    baseline_value = baseline["summary"][metric] * multiplier

    summary_rows.append({
        "task": task,
        "metric": metric,
        "unit": "perplexity" if multiplier == 1 else "percent",
        "baseline": baseline_value,
        "seed42": values[0],
        "seed43": values[1],
        "seed44": values[2],
        "seed_mean": float(np.mean(values)),
        "seed_sample_sd": float(np.std(values, ddof=1)),
        "seed_min": float(np.min(values)),
        "seed_max": float(np.max(values)),
        "mean_change": float(np.mean(values) - baseline_value),
        "change_unit": (
            "perplexity points" if multiplier == 1 else "percentage points"
        ),
    })

summary_table = pd.DataFrame(summary_rows)
summary_path = SUMMARY_DIR / "wanda_s20_three_seed_summary.csv"
summary_table.to_csv(summary_path, index=False)

print("THREE-SEED SUMMARY")
print(
    summary_table[[
        "task", "metric", "baseline",
        "seed_mean", "seed_sample_sd", "mean_change",
    ]].round(4).to_string(index=False)
)

# Paired bootstrap analysis for seed 44.
RUN_ID = "wanda_s20_seed44"
RUN_DIR = MODEL_RESULTS / RUN_ID
rng = np.random.default_rng(2026)
paired_rows = []

tasks = [
    ("ARC-Easy", "arc_easy_test"),
    ("ARC-Challenge", "arc_challenge_test"),
    ("HellaSwag", "hellaswag_validation_2000"),
]

for task, filename in tasks:
    baseline = json.loads(
        (MODEL_RESULTS / f"fp16_{filename}.json")
        .read_text(encoding="utf-8")
    )
    pruned = json.loads(
        (RUN_DIR / f"{filename}.json").read_text(encoding="utf-8")
    )

    base_records = baseline["records"]
    pruned_records = pruned["records"]

    assert len(base_records) == len(pruned_records)

    for base_record, pruned_record in zip(base_records, pruned_records):
        for key in ["row_index", "source_id", "gold_index"]:
            assert base_record[key] == pruned_record[key]

    for metric_name, correct_key in [
        ("Raw accuracy", "raw_correct"),
        ("Character-normalized accuracy", "normalized_correct"),
    ]:
        base = np.array(
            [r[correct_key] for r in base_records], dtype=bool
        )
        compressed = np.array(
            [r[correct_key] for r in pruned_records], dtype=bool
        )

        improved = int((~base & compressed).sum())
        worsened = int((base & ~compressed).sum())
        both_correct = int((base & compressed).sum())
        both_wrong = int((~base & ~compressed).sum())
        n = len(base)

        counts = rng.multinomial(
            n,
            np.array([
                worsened,
                both_correct + both_wrong,
                improved,
            ]) / n,
            size=10000,
        )

        changes = 100 * (counts[:, 2] - counts[:, 0]) / n
        lower, upper = np.quantile(changes, [0.025, 0.975])

        paired_rows.append({
            "task": task,
            "metric": metric_name,
            "examples": n,
            "baseline_accuracy_percent": 100 * base.mean(),
            "pruned_accuracy_percent": 100 * compressed.mean(),
            "change_percentage_points": 100 * (improved - worsened) / n,
            "ci95_lower_pp": float(lower),
            "ci95_upper_pp": float(upper),
            "both_correct": both_correct,
            "improved_questions": improved,
            "worsened_questions": worsened,
            "both_wrong": both_wrong,
        })

paired_table = pd.DataFrame(paired_rows)
paired_table.to_csv(
    RUN_DIR / "paired_accuracy_analysis.csv", index=False
)

(RUN_DIR / "paired_accuracy_analysis.json").write_text(
    json.dumps({
        "run_id": RUN_ID,
        "method": "example-level paired percentile bootstrap",
        "bootstrap_repeats": 10000,
        "bootstrap_seed": 2026,
        "confidence_level": 0.95,
        "multiple_comparison_adjustment": False,
        "scope": (
            "Example resampling within seed 44; "
            "does not include calibration variability."
        ),
        "results": paired_rows,
    }, indent=2),
    encoding="utf-8",
)

print("\nSEED-44 PAIRED ANALYSIS")
print(
    paired_table[[
        "task", "metric", "change_percentage_points",
        "ci95_lower_pp", "ci95_upper_pp",
        "improved_questions", "worsened_questions",
    ]].round(3).to_string(index=False)
)

print(f"\nSummary saved: {summary_path}")
print("Seed-44 paired analysis saved.")
print("The seed standard deviation describes only these three draws.")


# %% SESSION CHECK — List saved project files and evaluations

from pathlib import Path

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")

print("PROJECT FILES")
for folder in ["configs", "data/calibration", "scripts", "results"]:
    path = PROJECT_ROOT / folder
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.exists() else []
    print(f"  {folder}: {len(files)} files")

print("\nSAVED EVALUATIONS")
result_root = PROJECT_ROOT / "results" / "qwen2_5_0_5b"

for run_id in [
    "fp16",
    "wanda_s20_seed42",
    "wanda_s20_seed43",
    "wanda_s20_seed44",
    "wanda_s30_seed42",
]:
    print(f"\n  {run_id}")
    for benchmark in [
        "wikitext2_test",
        "arc_easy_test",
        "arc_challenge_test",
        "hellaswag_validation_2000",
    ]:
        path = (
            result_root / f"fp16_{benchmark}.json"
            if run_id == "fp16"
            else result_root / run_id / f"{benchmark}.json"
        )
        print(f"    {benchmark}: {'PRESENT' if path.is_file() else 'MISSING'}")

print("\nMODEL IN MEMORY")
loaded_model = globals().get("model")
if loaded_model is None:
    print("  No variable named 'model' is loaded.")
else:
    print("  Model:", getattr(loaded_model.config, "_name_or_path", "unknown"))
    print("  Device:", next(loaded_model.parameters()).device)
    print(
        "  Compression tag:",
        getattr(loaded_model, "_compression_run_id", "not set"),
    )
    print("  A missing tag alone does not prove that weights are dense.")

print("\nAVAILABLE ZIP ARCHIVES")
archives = []
for root in [Path("/kaggle/working"), Path("/kaggle/input")]:
    if root.exists():
        archives.extend(root.rglob("*.zip"))

if archives:
    for path in sorted(archives):
        print(f"  {path}")
else:
    print("  No ZIP archives found in working or input.")


# %% SESSION CHECK — Inspect the contents of saved progress archives

from pathlib import Path
import zipfile

archives = sorted(
    Path("/kaggle/working").glob("wanda_progress_*.zip")
)

for archive in archives:
    print("\n" + "=" * 70)
    print(f"ARCHIVE: {archive.name}")
    print(f"Size: {archive.stat().st_size / (1024**2):.2f} MiB")

    try:
        with zipfile.ZipFile(archive, "r") as z:
            damaged = z.testzip()
            print(
                "Integrity:",
                "PASSED" if damaged is None else f"FAILED: {damaged}"
            )

            files = [
                name for name in z.namelist()
                if not name.endswith("/")
            ]
            print(f"Total files: {len(files)}")

            for folder in [
                "configs",
                "data/calibration",
                "data/pruning_masks",
                "scripts",
                "results",
            ]:
                matches = [
                    name for name in files
                    if f"/{folder}/" in f"/{name}"
                ]
                print(f"  {folder}: {len(matches)} files")

            print("\nResult files:")
            results = [
                name for name in files
                if "/results/" in f"/{name}"
            ]
            if results:
                for name in sorted(results):
                    print(f"  {name}")
            else:
                print("  NONE")

            print("\nScript files:")
            scripts = [
                name for name in files
                if "/scripts/" in f"/{name}"
            ]
            if scripts:
                for name in sorted(scripts):
                    print(f"  {name}")
            else:
                print("  NONE")

    except zipfile.BadZipFile:
        print("ERROR: This is not a readable ZIP archive.")
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")


# %% RESTORE — Copy project files back from a saved progress archive

from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
import hashlib
import shutil
import zipfile

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
ARCHIVE_NAME = "wanda_progress_20261113T123138Z.zip"
SEARCH_ROOTS = [Path("/kaggle/input"), Path("/kaggle/working")]

timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
safety_dir = Path("/kaggle/working") / f"before_restore_{timestamp}"

def sha256(data):
    return hashlib.sha256(data).hexdigest()

def restore_file(relative_name, data):
    relative = PurePosixPath(relative_name)
    assert not relative.is_absolute() and ".." not in relative.parts, (
        f"Unsafe archive path: {relative_name}"
    )

    destination = PROJECT_ROOT.joinpath(*relative.parts)

    if destination.exists():
        assert destination.is_file(), f"Expected a file: {destination}"
        if sha256(destination.read_bytes()) == sha256(data):
            return "unchanged"

        preserved = safety_dir.joinpath(*relative.parts)
        preserved.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(destination, preserved)

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    assert sha256(destination.read_bytes()) == sha256(data)
    return "restored"

archives = sorted({
    path
    for root in SEARCH_ROOTS if root.exists()
    for path in root.rglob(ARCHIVE_NAME)
})

counts = {"restored": 0, "unchanged": 0}

if archives:
    source = archives[0]
    print("Restoring from ZIP:", source)

    with zipfile.ZipFile(source) as archive:
        assert archive.testzip() is None, "ZIP integrity check failed."

        for entry in archive.infolist():
            if entry.is_dir():
                continue
            outcome = restore_file(entry.filename, archive.read(entry))
            counts[outcome] += 1

else:
    # Kaggle may expose an uploaded ZIP as extracted files.
    candidates = []
    input_root = Path("/kaggle/input")

    if input_root.exists():
        for script in input_root.rglob("pruning_core.py"):
            candidate = script.parent.parent
            baseline = (
                candidate / "results/qwen2_5_0_5b/"
                "fp16_wikitext2_test.json"
            )
            if baseline.is_file():
                candidates.append(candidate)

    candidates = sorted(set(candidates))
    assert len(candidates) == 1, (
        "Could not uniquely locate the uploaded backup. "
        "Attach it as a notebook input, then rerun this cell. "
        f"Matching extracted folders: {candidates}"
    )

    source = candidates[0]
    print("Restoring from extracted backup:", source)

    for path in sorted(source.rglob("*")):
        if path.is_file():
            outcome = restore_file(
                path.relative_to(source).as_posix(),
                path.read_bytes(),
            )
            counts[outcome] += 1

print("\nRESTORATION CHECK")
benchmarks = [
    "wikitext2_test",
    "arc_easy_test",
    "arc_challenge_test",
    "hellaswag_validation_2000",
]
results_dir = PROJECT_ROOT / "results/qwen2_5_0_5b"

for run_id in ["fp16", "wanda_s20_seed42", "wanda_s20_seed43"]:
    for benchmark in benchmarks:
        path = (
            results_dir / f"fp16_{benchmark}.json"
            if run_id == "fp16"
            else results_dir / run_id / f"{benchmark}.json"
        )
        assert path.is_file(), f"Missing result: {path}"
    print(f"  {run_id}: all four evaluation files PRESENT")

for name in ["pruning_core.py", "qwen_block_adapter.py"]:
    assert (PROJECT_ROOT / "scripts" / name).is_file()
    print(f"  {name}: PRESENT")

print(f"\nFiles restored: {counts['restored']}")
print(f"Identical files retained: {counts['unchanged']}")
if safety_dir.exists():
    print("Previous versions preserved at:", safety_dir)

print("\nRESTORE COMPLETE — no experiments were run.")
print("Notebook functions and model weights have NOT been restored into memory.")


# %% RECOVERY — Restore pruning helpers and load the original dense model

from pathlib import Path
import gc
import json
import importlib.util

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

def load_saved_module(module_name, filename):
    path = SCRIPTS_DIR / filename
    assert path.is_file(), f"Missing script: {path}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

core = load_saved_module("recovered_pruning_core", "pruning_core.py")
adapter = load_saved_module(
    "recovered_qwen_adapter", "qwen_block_adapter.py"
)

ActivationStats = core.ActivationStats
pruning_mask = core.pruning_mask
clone_tree = adapter.clone_tree
trees_equal = adapter.trees_equal
unpack_block_call = adapter.unpack_block_call
run_decoder_block = adapter.run_decoder_block

print("Saved pruning helpers loaded.")

# Release model references left by earlier cells.
for variable_name in [
    "model", "loaded_model", "blocks", "block", "layer",
    "module", "modules", "current_modules", "current_weight",
    "weight", "eligible_layers", "projections", "statistics",
    "stats", "inps", "outs", "shared_kwargs", "outputs",
    "output", "forward_output", "warmup",
]:
    globals().pop(variable_name, None)

gc.collect()
torch.cuda.empty_cache()

MODEL_ID = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
CACHE_DIR = PROJECT_ROOT / "model_cache"

assert torch.cuda.is_available(), "Enable a GPU before continuing."

print("Loading original dense Qwen2.5-0.5B...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    cache_dir=str(CACHE_DIR),
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    cache_dir=str(CACHE_DIR),
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
)
model.eval()
model.requires_grad_(False)

assert sum(p.numel() for p in model.parameters()) == 494032768
assert next(model.parameters()).device == torch.device("cuda:0")
assert next(model.parameters()).dtype == torch.float16

targets = {
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
}

eligible_count = 0
zero_count = 0
layer_count = 0

for name, projection in model.named_modules():
    if (
        isinstance(projection, nn.Linear)
        and name.startswith("model.layers.")
        and name.rsplit(".", 1)[-1] in targets
    ):
        count = projection.weight.numel()
        zeros = int((projection.weight == 0).sum().item())
        assert zeros / count < 0.001, f"Unexpected sparsity: {name}"
        eligible_count += count
        zero_count += zeros
        layer_count += 1

del projection

assert eligible_count == 357826560
assert layer_count == 168
assert not hasattr(model, "_compression_run_id")

print("\nRECOVERY INITIALIZATION PASSED")
print(f"Model: {MODEL_ID}")
print(f"Revision: {REVISION}")
print(f"Eligible linear layers: {layer_count}")
print(f"Initial eligible-weight sparsity: {zero_count / eligible_count:.6%}")
print("Original dense model loaded on cuda:0 in FP16.")
print("Existing results were not modified.")
print("Ready to reconstruct Wanda 20%, seed 44.")


# %% RECOVERY — Reconstruct Wanda 20% pruning, calibration seed 44

from pathlib import Path
import hashlib
import json
import torch

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
RUN_ID = "wanda_s20_seed44"

source_path = PROJECT_ROOT / "scripts" / "wanda_s20_seed43_cell.py"
target_path = PROJECT_ROOT / "scripts" / f"{RUN_ID}_cell.py"
report_path = (
    PROJECT_ROOT / "results" / "qwen2_5_0_5b"
    / RUN_ID / "pruning_report.json"
)

assert source_path.is_file(), f"Missing saved implementation: {source_path}"
assert not report_path.exists(), (
    "Seed 44 already has a pruning report. Stop here to avoid overwriting it."
)
assert "model" in globals(), "Run the recovery initialization cell first."
assert not hasattr(model, "_compression_run_id"), (
    "The model is already marked as compressed. "
    "Rerun the recovery initialization cell before pruning."
)
assert next(model.parameters()).device == torch.device("cuda:0")
assert next(model.parameters()).dtype == torch.float16

for helper_name in [
    "ActivationStats", "pruning_mask", "clone_tree",
    "trees_equal", "unpack_block_call", "run_decoder_block",
]:
    assert helper_name in globals(), f"Missing helper: {helper_name}"

# Verify the exact seed-44 calibration file used previously.
calibration_path = PROJECT_ROOT / "data/calibration/c4_seed_44.json"
expected_hash = (
    "9d7d578c15df1ebb046b05114702ab696c292"
    "c8dabc39169125db75955faa778"
)
assert calibration_path.is_file(), f"Missing: {calibration_path}"
assert hashlib.sha256(calibration_path.read_bytes()).hexdigest() == expected_hash, (
    "Seed-44 calibration data does not match the original experiment."
)

source = source_path.read_text(encoding="utf-8")

# Require the expected settings before adapting the saved implementation.
assert source.count('RUN_ID = "wanda_s20_seed43"') == 1
assert source.count("SEED = 43\n") == 1
assert "SPARSITY = 0.20" in source

# Remove notebook-history saving: we save the actual adapted script below.
history_block = '''ipython = get_ipython()
(PROJECT_ROOT / "scripts" / f"{RUN_ID}_cell.py").write_text(
    ipython.history_manager.input_hist_raw[-1],
    encoding="utf-8",
)
'''
assert source.count(history_block) == 1, (
    "The saved script differs from the inspected version. "
    "No pruning has been performed."
)
source = source.replace(history_block, "")

# Change only the run identifier, seed, and descriptive text.
source = source.replace("wanda_s20_seed43", "wanda_s20_seed44")
source = source.replace("SEED = 43\n", "SEED = 44\n")
source = source.replace("seed 43", "seed 44")
source = source.replace("Seed 43", "Seed 44")
source = source.replace("seed-43", "seed-44")
source = source.replace(
    "# CELL 19 —",
    "# RECOVERED SEED-44 RUN —",
)

# Compile before saving or executing.
compiled_script = compile(source, str(target_path), "exec")
target_path.write_text(source, encoding="utf-8")

print("Seed-44 calibration hash verified.")
print("Adapted pruning implementation saved:", target_path)
print("Starting Wanda 20%, seed 44...", flush=True)

exec(compiled_script, globals())

assert model._compression_run_id == "wanda_s20_seed44"
completed_report = json.loads(report_path.read_text(encoding="utf-8"))
assert completed_report["status"] == "completed"
assert completed_report["calibration_seed"] == 44

print("\nSEED-44 PRUNING RECOVERED")
print("Keep this model loaded for evaluation.")


# %% RECOVERY — Evaluate Wanda 20%, seed 44 on all four benchmarks

from pathlib import Path
import copy
import gc
import hashlib
import json
import math
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
import transformers

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
RESULTS_ROOT = PROJECT_ROOT / "results/qwen2_5_0_5b"
RUN_ID = "wanda_s20_seed44"
RUN_DIR = RESULTS_ROOT / RUN_ID
DEVICE = torch.device("cuda:0")

assert "model" in globals() and "tokenizer" in globals()
assert getattr(model, "_compression_run_id", None) == RUN_ID
assert next(model.parameters()).device == DEVICE
assert next(model.parameters()).dtype == torch.float16

model.eval()
model.requires_grad_(False)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)

def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

report = read_json(RUN_DIR / "pruning_report.json")
assert report["status"] == "completed"
assert report["calibration_seed"] == 44
assert report["requested_eligible_sparsity"] == 0.20

mask_path = (
    PROJECT_ROOT / "data/pruning_masks"
    / f"qwen2_5_0_5b_{RUN_ID}.npz"
)
assert file_hash(mask_path) == report["mask_sha256"]

# Record the recovery evaluation code for future sessions.
notebook = get_ipython()
(PROJECT_ROOT / "scripts" / "recovered_seed44_evaluation_cell.py").write_text(
    notebook.history_manager.input_hist_raw[-1],
    encoding="utf-8",
)

def load_dataset_and_spec(dataset_key):
    baseline = read_json(RESULTS_ROOT / f"fp16_{dataset_key}.json")
    data_path = PROJECT_ROOT / "data/evaluation" / f"{dataset_key}.jsonl"
    assert file_hash(data_path) == baseline["run_spec"]["dataset_sha256"]

    rows = [
        json.loads(line)
        for line in data_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    spec = copy.deepcopy(baseline["run_spec"])
    spec["method"] = RUN_ID
    spec["pruning_mask_sha256"] = report["mask_sha256"]
    spec["calibration_sha256"] = report["calibration_sha256"]
    spec["gpu"] = torch.cuda.get_device_name(0)
    spec["attention_implementation"] = model.config._attn_implementation
    if "torch" in spec:
        spec["torch"] = str(torch.__version__)
    if "torch_version" in spec:
        spec["torch_version"] = str(torch.__version__)
    spec["transformers"] = transformers.__version__
    spec["evaluation_implementation"] = "recovery_evaluator_v1"

    assert spec["model"] == report["model"]
    assert spec["attention_implementation"] == "sdpa"
    return rows, baseline, spec

@torch.inference_mode()
def score_window(input_token_ids, labels, check_builtin=False):
    inputs = input_token_ids.to(DEVICE)
    labels = labels.to(DEVICE)

    output = model(
        input_ids=inputs,
        labels=labels if check_builtin else None,
        use_cache=False,
    )
    logits = output.logits[:, :-1, :].float()
    targets = labels[:, 1:]
    count = int((targets != -100).sum().item())
    assert count > 0

    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    nll = float(loss.item())
    assert math.isfinite(nll)

    result = {
        "nll_sum": nll,
        "scored_tokens": count,
        "mean_nll": nll / count,
    }
    if check_builtin:
        difference = abs(result["mean_nll"] - float(output.loss.item()))
        assert difference < 0.001, f"Loss mismatch: {difference}"
    return result

def clean_hellaswag(text):
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")

def prepare_mc_example(task, row):
    if task in ("arc_easy", "arc_challenge"):
        prompt = f"Question: {row['question']}\nAnswer:"
        choices = row["choices"]["text"]
        gold = row["choices"]["label"].index(row["answerKey"])
    elif task == "hellaswag":
        context = row["ctx_a"] + " " + row["ctx_b"].capitalize()
        prompt = clean_hellaswag(row["activity_label"] + ": " + context)
        choices = [clean_hellaswag(text) for text in row["endings"]]
        gold = int(row["label"])
    else:
        raise ValueError(task)

    return prompt.rstrip(), choices, gold

@torch.inference_mode()
def score_answer(prompt, answer, verify_builtin=False):
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    combined = tokenizer.encode(
        prompt + " " + answer, add_special_tokens=False
    )
    assert combined[:len(prompt_ids)] == prompt_ids, (
        "Token boundary mismatch; evaluation stopped."
    )
    assert len(prompt_ids) > 0
    assert len(combined) > len(prompt_ids)
    assert len(combined) <= model.config.max_position_embeddings
    assert len(answer) > 0

    inputs = torch.tensor([combined], dtype=torch.long, device=DEVICE)
    labels = inputs.clone()
    labels[:, :len(prompt_ids)] = -100

    output = model(
        input_ids=inputs,
        labels=labels if verify_builtin else None,
        use_cache=False,
    )
    logits = output.logits[0, len(prompt_ids) - 1:-1, :].float()
    targets = inputs[0, len(prompt_ids):]
    nll = float(F.cross_entropy(logits, targets, reduction="sum").item())
    assert math.isfinite(nll)

    if verify_builtin:
        assert abs(nll / targets.numel() - float(output.loss.item())) < 0.001

    return {
        "log_probability": -nll,
        "answer_tokens": targets.numel(),
        "answer_characters": len(answer),
        "char_normalized_score": -nll / len(answer),
    }

# Release leftover pruning references before measuring evaluation memory.
for variable_name in ["stats", "statistics", "projections", "packed_masks"]:
    globals().pop(variable_name, None)
gc.collect()
torch.cuda.empty_cache()

# ---------------- WikiText-2 ----------------

dataset_key = "wikitext2_test"
rows, baseline, spec = load_dataset_and_spec(dataset_key)
protocol = spec["protocol"]

assert protocol["window_length"] == 2048
assert protocol["stride"] == 1024
assert protocol["text_joining"] == "double newline"
assert protocol["add_special_tokens"] is False

text = "\n\n".join(row["text"] for row in rows)
token_ids = tokenizer(
    text,
    add_special_tokens=False,
    truncation=False,
    return_attention_mask=False,
    verbose=False,
)["input_ids"]
assert len(token_ids) == baseline["summary"]["input_tokens"] == 299078

# Store an explicitly defined token hash for this recovery evaluator.
spec.pop("token_ids_sha256", None)
spec["token_ids_int64_le_sha256"] = hashlib.sha256(
    np.asarray(token_ids, dtype="<i8").tobytes()
).hexdigest()

ppl_path = RUN_DIR / f"{dataset_key}.json"

if ppl_path.exists():
    saved = read_json(ppl_path)
    assert saved["run_spec"] == spec, "Existing evaluation settings differ."
    print("WikiText-2 already completed; using saved result.")
else:
    # Check shifted and masked loss against the model's built-in loss.
    check_ids = torch.tensor([token_ids[:128]], dtype=torch.long)
    check_labels = check_ids.clone()
    check_labels[:, :64] = -100
    score_window(check_ids, check_labels, check_builtin=True)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(0)
    started = time.perf_counter()

    windows = []
    previous_end = 0
    total_nll = 0.0
    scored = 0

    print("\nRunning WikiText-2...", flush=True)

    for begin in range(0, len(token_ids), 1024):
        end = min(begin + 2048, len(token_ids))
        inputs = torch.tensor([token_ids[begin:end]], dtype=torch.long)
        labels = inputs.clone()
        labels[:, :max(0, previous_end - begin)] = -100

        positions = torch.where(labels[0, 1:] != -100)[0] + begin + 1
        assert torch.equal(
            positions,
            torch.arange(max(1, previous_end), end),
        )

        result = score_window(inputs, labels)
        windows.append({"begin": begin, "end": end, **result})
        total_nll += result["nll_sum"]
        scored += result["scored_tokens"]
        previous_end = end

        if len(windows) % 25 == 0 or end == len(token_ids):
            print(
                f"  {100 * scored / (len(token_ids) - 1):.1f}% | "
                f"{time.perf_counter() - started:.1f} seconds",
                flush=True,
            )
        if end == len(token_ids):
            break

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    assert scored == len(token_ids) - 1 == 299077

    ppl = math.exp(total_nll / scored)
    baseline_ppl = baseline["summary"]["perplexity"]
    summary = {
        "input_tokens": len(token_ids),
        "scored_tokens": scored,
        "windows": len(windows),
        "mean_nll": total_nll / scored,
        "perplexity": ppl,
        "baseline_perplexity": baseline_ppl,
        "perplexity_change": ppl - baseline_ppl,
        "perplexity_relative_change_percent": 100 * (ppl / baseline_ppl - 1),
        "evaluation_seconds": elapsed,
        "evaluation_peak_allocated_GiB":
            torch.cuda.max_memory_allocated(0) / 1024**3,
        "evaluation_peak_reserved_GiB":
            torch.cuda.max_memory_reserved(0) / 1024**3,
    }
    saved = {"run_spec": spec, "summary": summary, "windows": windows}
    write_json(ppl_path, saved)

print(json.dumps(saved["summary"], indent=2))
all_summaries = {"wikitext2": saved["summary"]}

# ---------------- Multiple-choice benchmarks ----------------

tasks = {
    "arc_easy": "arc_easy_test",
    "arc_challenge": "arc_challenge_test",
    "hellaswag": "hellaswag_validation_2000",
}

for task, dataset_key in tasks.items():
    rows, baseline, spec = load_dataset_and_spec(dataset_key)
    assert len(rows) == baseline["summary"]["examples"]

    final_path = RUN_DIR / f"{dataset_key}.json"
    progress_path = RUN_DIR / f"{dataset_key}.progress.json"

    if final_path.exists():
        saved = read_json(final_path)
        assert saved["run_spec"] == spec, "Existing evaluation settings differ."
        assert len(saved["records"]) == len(rows)
        all_summaries[task] = saved["summary"]
        print(f"\n{task}: already completed.")
        continue

    # Verify reconstructed preprocessing produces the original candidate lengths.
    prompt, choices, gold = prepare_mc_example(task, rows[0])
    reference = baseline["records"][0]
    assert gold == reference["gold_index"]
    assert len(choices) == len(reference["scores"])
    for answer, reference_score in zip(choices, reference["scores"]):
        checked = score_answer(prompt, answer, verify_builtin=True)
        assert checked["answer_tokens"] == reference_score["answer_tokens"]
        assert checked["answer_characters"] == reference_score["answer_characters"]

    records = []
    prior_seconds = 0.0
    if progress_path.exists():
        progress = read_json(progress_path)
        assert progress["run_spec"] == spec, "Checkpoint settings differ."
        records = progress["records"]
        prior_seconds = progress["elapsed_seconds"]
        assert len(records) <= len(rows)

        for index, record in enumerate(records):
            assert record["row_index"] == index
            assert record["gold_index"] == baseline["records"][index]["gold_index"]
            assert record["source_id"] == baseline["records"][index]["source_id"]

    print(
        f"\nRunning {task}: {len(records):,}/{len(rows):,} already completed",
        flush=True,
    )
    torch.cuda.synchronize()
    started = time.perf_counter()

    for index in range(len(records), len(rows)):
        row = rows[index]
        prompt, choices, gold = prepare_mc_example(task, row)
        scores = [score_answer(prompt, answer) for answer in choices]

        raw_prediction = max(
            range(len(scores)), key=lambda j: scores[j]["log_probability"]
        )
        normalized_prediction = max(
            range(len(scores)), key=lambda j: scores[j]["char_normalized_score"]
        )
        source_id = str(row.get("id", row.get("ind", index)))

        assert source_id == baseline["records"][index]["source_id"]
        assert gold == baseline["records"][index]["gold_index"]

        records.append({
            "row_index": index,
            "source_id": source_id,
            "gold_index": gold,
            "raw_prediction": raw_prediction,
            "normalized_prediction": normalized_prediction,
            "raw_correct": raw_prediction == gold,
            "normalized_correct": normalized_prediction == gold,
            "scores": scores,
        })

        if len(records) % 25 == 0 or len(records) == len(rows):
            elapsed = prior_seconds + time.perf_counter() - started
            write_json(progress_path, {
                "run_spec": spec,
                "elapsed_seconds": elapsed,
                "records": records,
            })
            # Exclude checkpoint-writing time from the cumulative timer.
            prior_seconds = elapsed
            started = time.perf_counter()

        if len(records) % 100 == 0 or len(records) == len(rows):
            elapsed = prior_seconds + time.perf_counter() - started
            print(
                f"  {len(records):,}/{len(rows):,} | "
                f"{elapsed / 60:.1f} minutes",
                flush=True,
            )

    raw_correct = sum(r["raw_correct"] for r in records)
    normalized_correct = sum(r["normalized_correct"] for r in records)
    accuracy = raw_correct / len(records)
    normalized_accuracy = normalized_correct / len(records)

    summary = {
        "examples": len(records),
        "raw_correct": raw_correct,
        "accuracy": accuracy,
        "normalized_correct": normalized_correct,
        "accuracy_char_normalized": normalized_accuracy,
        "raw_change_percentage_points":
            100 * (accuracy - baseline["summary"]["accuracy"]),
        "normalized_change_percentage_points":
            100 * (
                normalized_accuracy
                - baseline["summary"]["accuracy_char_normalized"]
            ),
        "evaluation_seconds": prior_seconds,
    }
    write_json(final_path, {
        "run_spec": spec,
        "summary": summary,
        "records": records,
    })
    all_summaries[task] = summary
    print(f"\n{task} COMPLETE")
    print(json.dumps(summary, indent=2))

print("\nSEED-44 ALL FOUR BENCHMARKS RECOVERED")
print(json.dumps(all_summaries, indent=2))
print("\nResults saved in:", RUN_DIR)


# %% RECOVERY — Seed-44 paired analysis and three-seed summary

from pathlib import Path
import json

import numpy as np
import pandas as pd

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
RESULTS_ROOT = PROJECT_ROOT / "results/qwen2_5_0_5b"
SUMMARY_DIR = RESULTS_ROOT / "summaries"
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44]
BOOTSTRAP_SEED = 2026
BOOTSTRAP_DRAWS = 10_000

TASKS = {
    "ARC-Easy": "arc_easy_test",
    "ARC-Challenge": "arc_challenge_test",
    "HellaSwag": "hellaswag_validation_2000",
}

def read_result(path):
    assert path.is_file(), f"Missing result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))

def save_json(path, payload):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)

# Preserve this analysis cell for future recovery.
(PROJECT_ROOT / "scripts" / "recovered_three_seed_analysis.py").write_text(
    get_ipython().history_manager.input_hist_raw[-1],
    encoding="utf-8",
)

# 1. Paired analysis: seed 44 versus the dense baseline.
rng = np.random.default_rng(BOOTSTRAP_SEED)
paired_rows = []

for task, dataset_key in TASKS.items():
    baseline = read_result(
        RESULTS_ROOT / f"fp16_{dataset_key}.json"
    )
    pruned = read_result(
        RESULTS_ROOT / "wanda_s20_seed44" / f"{dataset_key}.json"
    )

    for field in ["model", "dataset_sha256", "protocol"]:
        assert baseline["run_spec"][field] == pruned["run_spec"][field], (
            f"{task}: mismatched {field}"
        )

    base_records = baseline["records"]
    pruned_records = pruned["records"]
    assert len(base_records) == len(pruned_records)

    for index, (base, compressed) in enumerate(
        zip(base_records, pruned_records)
    ):
        assert base["row_index"] == compressed["row_index"] == index
        assert base["source_id"] == compressed["source_id"]
        assert base["gold_index"] == compressed["gold_index"]

    metrics = [
        ("Raw accuracy", "raw_correct", "accuracy"),
        (
            "Character-normalized accuracy",
            "normalized_correct",
            "accuracy_char_normalized",
        ),
    ]

    for label, correctness_key, summary_key in metrics:
        before = np.asarray(
            [r[correctness_key] for r in base_records], dtype=bool
        )
        after = np.asarray(
            [r[correctness_key] for r in pruned_records], dtype=bool
        )

        assert np.isclose(
            before.mean(), baseline["summary"][summary_key]
        )
        assert np.isclose(
            after.mean(), pruned["summary"][summary_key]
        )

        n = len(before)
        improved = int((~before & after).sum())
        worsened = int((before & ~after).sum())
        both_correct = int((before & after).sum())
        both_wrong = int((~before & ~after).sum())

        # Equivalent to resampling paired correctness differences:
        # -1 = worsened, 0 = unchanged correctness, +1 = improved.
        probabilities = np.array([
            worsened,
            both_correct + both_wrong,
            improved,
        ], dtype=float) / n

        draws = rng.multinomial(
            n, probabilities, size=BOOTSTRAP_DRAWS
        )
        bootstrap_changes = 100.0 * (draws[:, 2] - draws[:, 0]) / n
        lower, upper = np.quantile(
            bootstrap_changes, [0.025, 0.975]
        )

        paired_rows.append({
            "task": task,
            "metric": label,
            "examples": n,
            "change_percentage_points": 100.0 * (improved - worsened) / n,
            "ci95_lower_pp": float(lower),
            "ci95_upper_pp": float(upper),
            "improved_questions": improved,
            "worsened_questions": worsened,
            "both_correct": both_correct,
            "both_wrong": both_wrong,
        })

paired_df = pd.DataFrame(paired_rows)
paired_dir = RESULTS_ROOT / "wanda_s20_seed44"
paired_df.to_csv(
    paired_dir / "paired_accuracy_analysis.csv", index=False
)
save_json(
    paired_dir / "paired_accuracy_analysis.json",
    {
        "run_id": "wanda_s20_seed44",
        "method": "paired example-level percentile bootstrap",
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "confidence_level": 0.95,
        "multiple_comparison_adjustment": False,
        "note": (
            "Intervals describe example-level uncertainty for this "
            "fixed pruning run, not calibration-seed uncertainty."
        ),
        "results": paired_rows,
    },
)

# 2. Summary across the three distinct calibration seeds.
summary_rows = []

metric_specs = [
    ("WikiText-2", "wikitext2_test", "perplexity", 1.0),
]
for task, dataset_key in TASKS.items():
    metric_specs.extend([
        (task, dataset_key, "accuracy", 100.0),
        (task, dataset_key, "accuracy_char_normalized", 100.0),
    ])

for task, dataset_key, metric, scale in metric_specs:
    baseline = read_result(
        RESULTS_ROOT / f"fp16_{dataset_key}.json"
    )
    baseline_value = baseline["summary"][metric] * scale

    values = []
    for seed in SEEDS:
        result = read_result(
            RESULTS_ROOT / f"wanda_s20_seed{seed}" / f"{dataset_key}.json"
        )
        assert result["run_spec"]["method"] == f"wanda_s20_seed{seed}"

        for field in ["model", "dataset_sha256", "protocol"]:
            assert result["run_spec"][field] == baseline["run_spec"][field]

        values.append(result["summary"][metric] * scale)

    mean = float(np.mean(values))
    summary_rows.append({
        "task": task,
        "metric": metric,
        "baseline": baseline_value,
        "seed_42": values[0],
        "seed_43": values[1],
        "seed_44": values[2],
        "seed_mean": mean,
        "seed_sample_sd": float(np.std(values, ddof=1)),
        "mean_change": mean - baseline_value,
    })

summary_df = pd.DataFrame(summary_rows)
summary_path = SUMMARY_DIR / "wanda_s20_three_seed_summary.csv"
summary_df.to_csv(summary_path, index=False)

save_json(
    SUMMARY_DIR / "wanda_s20_three_seed_summary.json",
    {
        "seeds": SEEDS,
        "standard_deviation": "sample SD, ddof=1",
        "accuracy_units": "percent; changes in percentage points",
        "perplexity_units": "perplexity; changes in absolute units",
        "note": (
            "Seed 44 recovery replaces its lost result files. "
            "It is not an additional independent seed. "
            "Seed SD describes only these three calibration draws."
        ),
        "results": summary_rows,
    },
)

print("SEED-44 PAIRED ANALYSIS")
print(paired_df[[
    "task", "metric", "change_percentage_points",
    "ci95_lower_pp", "ci95_upper_pp",
    "improved_questions", "worsened_questions",
]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

print("\nTHREE-SEED SUMMARY")
print(summary_df[[
    "task", "metric", "baseline", "seed_mean",
    "seed_sample_sd", "mean_change",
]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\nSaved:", summary_path)
print("Seed-44 paired analysis saved.")
print("RECOVERY ANALYSIS COMPLETE")


# %% NEW EXPERIMENT — Wanda 30% sparsity, calibration seed 42

from pathlib import Path
import gc
import hashlib
import importlib.util

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
NEW_RUN_ID = "wanda_s30_seed42"

source_path = PROJECT_ROOT / "scripts/wanda_s20_seed43_cell.py"
target_path = PROJECT_ROOT / "scripts" / f"{NEW_RUN_ID}_cell.py"
new_report_path = (
    PROJECT_ROOT / "results/qwen2_5_0_5b"
    / NEW_RUN_ID / "pruning_report.json"
)
new_mask_path = (
    PROJECT_ROOT / "data/pruning_masks"
    / f"qwen2_5_0_5b_{NEW_RUN_ID}.npz"
)

assert source_path.is_file(), f"Missing implementation: {source_path}"
assert not new_report_path.exists(), (
    "This experiment already has a pruning report. "
    "Stop here rather than overwrite it."
)
assert not new_mask_path.exists(), (
    "A mask already exists for this experiment. "
    "Stop here and inspect it."
)

# Verify the original seed-42 calibration data before loading or pruning.
calibration_path = PROJECT_ROOT / "data/calibration/c4_seed_42.json"
expected_hash = (
    "3cd26f5c111319900449d36d7cdc5e0107b"
    "0642665dd3bd2c9c64ae93fc73254"
)
assert calibration_path.is_file()
assert hashlib.sha256(calibration_path.read_bytes()).hexdigest() == expected_hash

# Adapt the saved, validated implementation.
source = source_path.read_text(encoding="utf-8")
assert source.count('RUN_ID = "wanda_s20_seed43"') == 1
assert source.count("SEED = 43\n") == 1
assert source.count("SPARSITY = 0.20") == 1

history_block = '''ipython = get_ipython()
(PROJECT_ROOT / "scripts" / f"{RUN_ID}_cell.py").write_text(
    ipython.history_manager.input_hist_raw[-1],
    encoding="utf-8",
)
'''
assert source.count(history_block) == 1, (
    "Saved implementation differs from the inspected version."
)

source = source.replace(history_block, "")
source = source.replace("wanda_s20_seed43", NEW_RUN_ID)
source = source.replace("SPARSITY = 0.20", "SPARSITY = 0.30")
source = source.replace("SEED = 43\n", "SEED = 42\n")
source = source.replace("seed 43", "seed 42")
source = source.replace("Seed 43", "Seed 42")
source = source.replace("seed-43", "seed-42")
source = source.replace("20% sparsity", "30% sparsity")
source = source.replace("# CELL 19 —", "# WANDA 30% EXPERIMENT —")

compiled_script = compile(source, str(target_path), "exec")

# Restore helpers directly from the saved files.
def load_helper(module_name, filename):
    path = PROJECT_ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

core = load_helper("wanda_core_s30", "pruning_core.py")
adapter = load_helper("wanda_adapter_s30", "qwen_block_adapter.py")

ActivationStats = core.ActivationStats
pruning_mask = core.pruning_mask
clone_tree = adapter.clone_tree
trees_equal = adapter.trees_equal
unpack_block_call = adapter.unpack_block_call
run_decoder_block = adapter.run_decoder_block

assert torch.cuda.is_available(), "Enable the GPU before continuing."

# Release the old pruned model and references to its layers.
for variable_name in [
    "model", "loaded_model", "blocks", "block", "layer",
    "module", "modules", "current_modules", "current_weight",
    "weight", "eligible_layers", "projection", "projections",
    "statistics", "stats", "inps", "outs", "shared_kwargs",
    "outputs", "output", "forward_output", "warmup",
]:
    globals().pop(variable_name, None)

gc.collect()
torch.cuda.empty_cache()

MODEL_ID = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
CACHE_DIR = PROJECT_ROOT / "model_cache"

print("Reloading the original dense Qwen2.5-0.5B...", flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    cache_dir=str(CACHE_DIR),
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    cache_dir=str(CACHE_DIR),
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
)
model.eval()
model.requires_grad_(False)

assert sum(p.numel() for p in model.parameters()) == 494032768
assert not hasattr(model, "_compression_run_id")

# Save the actual adapted implementation before execution.
target_path.write_text(source, encoding="utf-8")

print("Seed-42 calibration hash verified.")
print("Starting a fresh 30% pruning run...", flush=True)

# The saved implementation also checks that eligible weights are dense.
exec(compiled_script, globals())

assert model._compression_run_id == "wanda_s30_seed42"

print("\nWANDA 30%, SEED 42 COMPLETE")
print("Keep this model loaded for evaluation.")


# %% EVALUATION — Wanda 30% sparsity, calibration seed 42

from pathlib import Path
import json

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
EXPECTED_RUN = "wanda_s30_seed42"

source_path = (
    PROJECT_ROOT / "scripts" / "recovered_seed44_evaluation_cell.py"
)
target_path = (
    PROJECT_ROOT / "scripts" / f"{EXPECTED_RUN}_evaluation_cell.py"
)
report_path = (
    PROJECT_ROOT / "results/qwen2_5_0_5b"
    / EXPECTED_RUN / "pruning_report.json"
)

assert "model" in globals() and "tokenizer" in globals()
assert getattr(model, "_compression_run_id", None) == EXPECTED_RUN, (
    "The loaded model is not marked as Wanda 30%, seed 42."
)
assert source_path.is_file(), f"Missing evaluation script: {source_path}"
assert report_path.is_file(), f"Missing pruning report: {report_path}"

pruning_report = json.loads(report_path.read_text(encoding="utf-8"))
assert pruning_report["status"] == "completed"
assert pruning_report["run_id"] == EXPECTED_RUN
assert pruning_report["calibration_seed"] == 42
assert pruning_report["requested_eligible_sparsity"] == 0.30

source = source_path.read_text(encoding="utf-8")

# Require the exact settings of the saved evaluator before adapting it.
assert source.count('RUN_ID = "wanda_s20_seed44"') == 1
assert source.count('assert report["calibration_seed"] == 44') == 1
assert source.count(
    'assert report["requested_eligible_sparsity"] == 0.20'
) == 1

# Remove its notebook-history saving block so that this run saves
# the actual adapted evaluator rather than this wrapper cell.
history_block = '''notebook = get_ipython()
(PROJECT_ROOT / "scripts" / "recovered_seed44_evaluation_cell.py").write_text(
    notebook.history_manager.input_hist_raw[-1],
    encoding="utf-8",
)
'''
assert source.count(history_block) == 1, (
    "The saved evaluator differs from the expected version. "
    "No evaluation has been started."
)
source = source.replace(history_block, "")

# Change experiment identifiers and checks, leaving scoring unchanged.
source = source.replace(
    'RUN_ID = "wanda_s20_seed44"',
    'RUN_ID = "wanda_s30_seed42"',
)
source = source.replace(
    'assert report["calibration_seed"] == 44',
    'assert report["calibration_seed"] == 42',
)
source = source.replace(
    'assert report["requested_eligible_sparsity"] == 0.20',
    'assert report["requested_eligible_sparsity"] == 0.30',
)
source = source.replace(
    "# RECOVERY — Evaluate Wanda 20%, seed 44 on all four benchmarks",
    "# EVALUATION — Wanda 30%, seed 42 on all four benchmarks",
)
source = source.replace(
    "SEED-44 ALL FOUR BENCHMARKS RECOVERED",
    "WANDA 30%, SEED 42 — ALL FOUR BENCHMARKS COMPLETE",
)

compiled_script = compile(source, str(target_path), "exec")
target_path.write_text(source, encoding="utf-8")

print("Verified loaded run:", EXPECTED_RUN)
print("Evaluation script saved:", target_path)
print("Starting all four benchmarks...", flush=True)

exec(compiled_script, globals())


# %% NEW EXPERIMENT — Wanda 30%, calibration seed 43

from pathlib import Path
import gc
import hashlib
import importlib.util
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
NEXT_RUN = "wanda_s30_seed43"

source_path = PROJECT_ROOT / "scripts/wanda_s30_seed42_cell.py"
target_path = PROJECT_ROOT / "scripts" / f"{NEXT_RUN}_cell.py"
report_path = (
    PROJECT_ROOT / "results/qwen2_5_0_5b"
    / NEXT_RUN / "pruning_report.json"
)
mask_path = (
    PROJECT_ROOT / "data/pruning_masks"
    / f"qwen2_5_0_5b_{NEXT_RUN}.npz"
)

assert source_path.is_file(), f"Missing implementation: {source_path}"
assert not report_path.exists(), "This run already has a pruning report."
assert not mask_path.exists(), "This run already has a saved pruning mask."

# Verify seed-43 calibration data.
calibration_path = PROJECT_ROOT / "data/calibration/c4_seed_43.json"
expected_hash = (
    "24b65876bab5097afa8708ec0fb47261d603"
    "c08a059dec3c8c89f5b0c57e3f9f"
)
assert calibration_path.is_file()
assert hashlib.sha256(calibration_path.read_bytes()).hexdigest() == expected_hash

# Adapt the actual saved pruning implementation.
source = source_path.read_text(encoding="utf-8")
assert source.count('RUN_ID = "wanda_s30_seed42"') == 1
assert source.count("SEED = 42\n") == 1
assert source.count("SPARSITY = 0.30") == 1
assert "input_hist_raw" not in source

source = source.replace("wanda_s30_seed42", NEXT_RUN)
source = source.replace("SEED = 42\n", "SEED = 43\n")
source = source.replace("seed 42", "seed 43")
source = source.replace("Seed 42", "Seed 43")
source = source.replace("seed-42", "seed-43")

compiled_script = compile(source, str(target_path), "exec")

def load_helper(module_name, filename):
    path = PROJECT_ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

core = load_helper("wanda_core_s30_seed43", "pruning_core.py")
adapter = load_helper("wanda_adapter_s30_seed43", "qwen_block_adapter.py")

ActivationStats = core.ActivationStats
pruning_mask = core.pruning_mask
clone_tree = adapter.clone_tree
trees_equal = adapter.trees_equal
unpack_block_call = adapter.unpack_block_call
run_decoder_block = adapter.run_decoder_block

assert torch.cuda.is_available()

# Remove references to the previous pruned model.
for variable_name in [
    "model", "loaded_model", "blocks", "block", "layer",
    "module", "modules", "current_modules", "current_weight",
    "weight", "eligible_layers", "projection", "projections",
    "statistics", "stats", "inps", "outs", "shared_kwargs",
    "outputs", "output", "forward_output", "warmup",
]:
    globals().pop(variable_name, None)

gc.collect()
torch.cuda.empty_cache()

MODEL_ID = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
CACHE_DIR = PROJECT_ROOT / "model_cache"

print("Reloading the original dense Qwen2.5-0.5B...", flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    cache_dir=str(CACHE_DIR),
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    cache_dir=str(CACHE_DIR),
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
)
model.eval()
model.requires_grad_(False)

assert sum(p.numel() for p in model.parameters()) == 494032768
assert not hasattr(model, "_compression_run_id")

target_path.write_text(source, encoding="utf-8")

print("Seed-43 calibration hash verified.")
print("Starting Wanda 30%, seed 43...", flush=True)

# This implementation also checks dense weights before pruning.
exec(compiled_script, globals())

assert model._compression_run_id == "wanda_s30_seed43"
finished = json.loads(
    (
        PROJECT_ROOT / "results/qwen2_5_0_5b"
        / "wanda_s30_seed43/pruning_report.json"
    ).read_text(encoding="utf-8")
)
assert finished["status"] == "completed"
assert finished["calibration_seed"] == 43
assert finished["requested_eligible_sparsity"] == 0.30

print("\nWANDA 30%, SEED 43 COMPLETE")
print("Keep this model loaded for evaluation.")


# %% EVALUATION — Wanda 30%, calibration seed 43

from pathlib import Path
import json

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
EXPECTED_RUN = "wanda_s30_seed43"

source_path = (
    PROJECT_ROOT / "scripts/wanda_s30_seed42_evaluation_cell.py"
)
target_path = (
    PROJECT_ROOT / "scripts" / f"{EXPECTED_RUN}_evaluation_cell.py"
)
pruning_report_path = (
    PROJECT_ROOT / "results/qwen2_5_0_5b"
    / EXPECTED_RUN / "pruning_report.json"
)

assert "model" in globals() and "tokenizer" in globals()
assert getattr(model, "_compression_run_id", None) == EXPECTED_RUN, (
    "The loaded model is not Wanda 30%, seed 43."
)
assert source_path.is_file(), f"Missing evaluator: {source_path}"
assert pruning_report_path.is_file(), (
    f"Missing pruning report: {pruning_report_path}"
)

pruning_report = json.loads(
    pruning_report_path.read_text(encoding="utf-8")
)
assert pruning_report["status"] == "completed"
assert pruning_report["run_id"] == EXPECTED_RUN
assert pruning_report["calibration_seed"] == 43
assert pruning_report["requested_eligible_sparsity"] == 0.30

# Adapt the saved evaluator without changing its scoring functions.
source = source_path.read_text(encoding="utf-8")

assert source.count('RUN_ID = "wanda_s30_seed42"') == 1
assert source.count('assert report["calibration_seed"] == 42') == 1
assert source.count(
    'assert report["requested_eligible_sparsity"] == 0.30'
) == 1
assert "input_hist_raw" not in source, (
    "Unexpected notebook-history saving block in the evaluator."
)

source = source.replace("wanda_s30_seed42", EXPECTED_RUN)
source = source.replace(
    'assert report["calibration_seed"] == 42',
    'assert report["calibration_seed"] == 43',
)
source = source.replace("seed 42", "seed 43")
source = source.replace("SEED 42", "SEED 43")

compiled_script = compile(source, str(target_path), "exec")
target_path.write_text(source, encoding="utf-8")

print("Verified loaded run:", EXPECTED_RUN)
print("Evaluation script saved:", target_path)
print("Starting all four benchmarks...", flush=True)

exec(compiled_script, globals())


# %% NEW EXPERIMENT — Wanda 30%, calibration seed 44

from pathlib import Path
import gc
import hashlib
import importlib.util
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
NEXT_RUN = "wanda_s30_seed44"

source_path = PROJECT_ROOT / "scripts/wanda_s30_seed43_cell.py"
target_path = PROJECT_ROOT / "scripts" / f"{NEXT_RUN}_cell.py"
next_report_path = (
    PROJECT_ROOT / "results/qwen2_5_0_5b"
    / NEXT_RUN / "pruning_report.json"
)
next_mask_path = (
    PROJECT_ROOT / "data/pruning_masks"
    / f"qwen2_5_0_5b_{NEXT_RUN}.npz"
)

assert source_path.is_file(), f"Missing implementation: {source_path}"
assert not next_report_path.exists(), (
    "This experiment already has a pruning report. Stop to avoid overwriting it."
)
assert not next_mask_path.exists(), (
    "This experiment already has a pruning mask. Stop so we can inspect it."
)

# Verify the original seed-44 calibration data.
calibration_path = PROJECT_ROOT / "data/calibration/c4_seed_44.json"
expected_hash = (
    "9d7d578c15df1ebb046b05114702ab696c292"
    "c8dabc39169125db75955faa778"
)
assert calibration_path.is_file()
assert hashlib.sha256(calibration_path.read_bytes()).hexdigest() == expected_hash

# Adapt the saved pruning implementation without changing its algorithm.
source = source_path.read_text(encoding="utf-8")
assert source.count('RUN_ID = "wanda_s30_seed43"') == 1
assert source.count("SEED = 43\n") == 1
assert source.count("SPARSITY = 0.30") == 1
assert "input_hist_raw" not in source

source = source.replace("wanda_s30_seed43", NEXT_RUN)
source = source.replace("SEED = 43\n", "SEED = 44\n")
source = source.replace("seed 43", "seed 44")
source = source.replace("Seed 43", "Seed 44")
source = source.replace("seed-43", "seed-44")

compiled_script = compile(source, str(target_path), "exec")

def load_helper(module_name, filename):
    path = PROJECT_ROOT / "scripts" / filename
    assert path.is_file(), f"Missing helper: {path}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

core = load_helper("wanda_core_s30_seed44", "pruning_core.py")
adapter = load_helper("wanda_adapter_s30_seed44", "qwen_block_adapter.py")

ActivationStats = core.ActivationStats
pruning_mask = core.pruning_mask
clone_tree = adapter.clone_tree
trees_equal = adapter.trees_equal
unpack_block_call = adapter.unpack_block_call
run_decoder_block = adapter.run_decoder_block

assert torch.cuda.is_available(), "Enable the GPU before continuing."

# Release the previous model and references to its layers.
for variable_name in [
    "model", "loaded_model", "blocks", "block", "layer",
    "module", "modules", "current_modules", "current_weight",
    "weight", "eligible_layers", "projection", "projections",
    "statistics", "stats", "inps", "outs", "shared_kwargs",
    "outputs", "output", "forward_output", "warmup",
]:
    globals().pop(variable_name, None)

gc.collect()
torch.cuda.empty_cache()

MODEL_ID = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
CACHE_DIR = PROJECT_ROOT / "model_cache"

print("Reloading the original dense Qwen2.5-0.5B...", flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    cache_dir=str(CACHE_DIR),
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    cache_dir=str(CACHE_DIR),
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
)
model.eval()
model.requires_grad_(False)

assert sum(p.numel() for p in model.parameters()) == 494032768
assert not hasattr(model, "_compression_run_id")

target_path.write_text(source, encoding="utf-8")

print("Seed-44 calibration hash verified.")
print("Starting Wanda 30%, seed 44...", flush=True)

# The implementation checks eligible weights are dense before pruning.
exec(compiled_script, globals())

assert model._compression_run_id == "wanda_s30_seed44"

finished = json.loads(
    (
        PROJECT_ROOT / "results/qwen2_5_0_5b"
        / "wanda_s30_seed44/pruning_report.json"
    ).read_text(encoding="utf-8")
)
assert finished["status"] == "completed"
assert finished["calibration_seed"] == 44
assert finished["requested_eligible_sparsity"] == 0.30

print("\nWANDA 30%, SEED 44 COMPLETE")
print("Keep this model loaded for evaluation.")


# %% EVALUATION — Wanda 30%, calibration seed 44

from pathlib import Path
import json

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
EXPECTED_RUN = "wanda_s30_seed44"

source_path = (
    PROJECT_ROOT / "scripts/wanda_s30_seed43_evaluation_cell.py"
)
target_path = (
    PROJECT_ROOT / "scripts" / f"{EXPECTED_RUN}_evaluation_cell.py"
)
pruning_report_path = (
    PROJECT_ROOT / "results/qwen2_5_0_5b"
    / EXPECTED_RUN / "pruning_report.json"
)

assert "model" in globals() and "tokenizer" in globals()
assert getattr(model, "_compression_run_id", None) == EXPECTED_RUN, (
    "The loaded model is not Wanda 30%, seed 44."
)
assert source_path.is_file(), f"Missing evaluator: {source_path}"
assert pruning_report_path.is_file(), (
    f"Missing pruning report: {pruning_report_path}"
)

pruning_report = json.loads(
    pruning_report_path.read_text(encoding="utf-8")
)
assert pruning_report["status"] == "completed"
assert pruning_report["run_id"] == EXPECTED_RUN
assert pruning_report["calibration_seed"] == 44
assert pruning_report["requested_eligible_sparsity"] == 0.30

# Reuse the saved evaluator with unchanged scoring functions.
source = source_path.read_text(encoding="utf-8")

assert source.count('RUN_ID = "wanda_s30_seed43"') == 1
assert source.count('assert report["calibration_seed"] == 43') == 1
assert source.count(
    'assert report["requested_eligible_sparsity"] == 0.30'
) == 1
assert "input_hist_raw" not in source, (
    "Unexpected notebook-history saving block in the evaluator."
)

source = source.replace("wanda_s30_seed43", EXPECTED_RUN)
source = source.replace(
    'assert report["calibration_seed"] == 43',
    'assert report["calibration_seed"] == 44',
)
source = source.replace("seed 43", "seed 44")
source = source.replace("SEED 43", "SEED 44")

compiled_script = compile(source, str(target_path), "exec")
target_path.write_text(source, encoding="utf-8")

print("Verified loaded run:", EXPECTED_RUN)
print("Evaluation script saved:", target_path)
print("Starting all four benchmarks...", flush=True)

exec(compiled_script, globals())


# %% ANALYSIS — Wanda 30% across three seeds, plus 20% versus 30%

from pathlib import Path
import json

import numpy as np
import pandas as pd

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
RESULTS_ROOT = PROJECT_ROOT / "results/qwen2_5_0_5b"
SUMMARY_DIR = RESULTS_ROOT / "summaries"
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44]
BOOTSTRAP_SEED = 2026
BOOTSTRAP_DRAWS = 10_000

TASKS = {
    "ARC-Easy": "arc_easy_test",
    "ARC-Challenge": "arc_challenge_test",
    "HellaSwag": "hellaswag_validation_2000",
}

def read_result(path):
    assert path.is_file(), f"Missing result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))

def save_json(path, payload):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)

def check_compatible(baseline, result, expected_run):
    assert result["run_spec"]["method"] == expected_run
    for field in ["model", "dataset_sha256", "protocol"]:
        assert baseline["run_spec"][field] == result["run_spec"][field], (
            f"{expected_run}: mismatched {field}"
        )

# Preserve the analysis code.
(PROJECT_ROOT / "scripts/wanda_s30_analysis_cell.py").write_text(
    get_ipython().history_manager.input_hist_raw[-1],
    encoding="utf-8",
)

# ------------------------------------------------------------
# 1. Paired bootstrap analyses: each 30% seed versus baseline
# ------------------------------------------------------------

all_paired_rows = []

for seed in SEEDS:
    run_id = f"wanda_s30_seed{seed}"
    run_dir = RESULTS_ROOT / run_id
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    paired_rows = []

    for task, dataset_key in TASKS.items():
        baseline = read_result(
            RESULTS_ROOT / f"fp16_{dataset_key}.json"
        )
        pruned = read_result(run_dir / f"{dataset_key}.json")
        check_compatible(baseline, pruned, run_id)

        base_records = baseline["records"]
        pruned_records = pruned["records"]
        assert len(base_records) == len(pruned_records)
        assert len(base_records) == baseline["summary"]["examples"]
        assert len(pruned_records) == pruned["summary"]["examples"]

        for index, (base, compressed) in enumerate(
            zip(base_records, pruned_records)
        ):
            assert base["row_index"] == compressed["row_index"] == index
            assert base["source_id"] == compressed["source_id"]
            assert base["gold_index"] == compressed["gold_index"]

        metrics = [
            ("Raw accuracy", "raw_correct", "accuracy"),
            (
                "Character-normalized accuracy",
                "normalized_correct",
                "accuracy_char_normalized",
            ),
        ]

        for label, correctness_key, summary_key in metrics:
            before = np.asarray(
                [r[correctness_key] for r in base_records],
                dtype=bool,
            )
            after = np.asarray(
                [r[correctness_key] for r in pruned_records],
                dtype=bool,
            )

            assert np.isclose(
                before.mean(), baseline["summary"][summary_key]
            )
            assert np.isclose(
                after.mean(), pruned["summary"][summary_key]
            )

            n = len(before)
            improved = int((~before & after).sum())
            worsened = int((before & ~after).sum())
            both_correct = int((before & after).sum())
            both_wrong = int((~before & ~after).sum())

            # Paired correctness differences: -1, 0, +1.
            probabilities = np.array([
                worsened,
                both_correct + both_wrong,
                improved,
            ], dtype=float) / n

            draws = rng.multinomial(
                n, probabilities, size=BOOTSTRAP_DRAWS
            )
            changes = 100.0 * (draws[:, 2] - draws[:, 0]) / n
            lower, upper = np.quantile(changes, [0.025, 0.975])

            paired_rows.append({
                "run_id": run_id,
                "seed": seed,
                "task": task,
                "metric": label,
                "examples": n,
                "change_percentage_points":
                    100.0 * (improved - worsened) / n,
                "ci95_lower_pp": float(lower),
                "ci95_upper_pp": float(upper),
                "improved_questions": improved,
                "worsened_questions": worsened,
                "both_correct": both_correct,
                "both_wrong": both_wrong,
            })

    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(
        run_dir / "paired_accuracy_analysis.csv",
        index=False,
    )
    save_json(
        run_dir / "paired_accuracy_analysis.json",
        {
            "run_id": run_id,
            "method": "paired example-level percentile bootstrap",
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_draws": BOOTSTRAP_DRAWS,
            "confidence_level": 0.95,
            "multiple_comparison_adjustment": False,
            "note": (
                "Intervals describe example-level uncertainty for "
                "this fixed pruning run, not calibration-seed uncertainty."
            ),
            "results": paired_rows,
        },
    )
    all_paired_rows.extend(paired_rows)

    print(f"\n{run_id} — PAIRED ANALYSIS")
    print(paired_df[[
        "task", "metric", "change_percentage_points",
        "ci95_lower_pp", "ci95_upper_pp",
        "improved_questions", "worsened_questions",
    ]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

pd.DataFrame(all_paired_rows).to_csv(
    SUMMARY_DIR / "wanda_s30_all_seeds_paired_analysis.csv",
    index=False,
)

# ------------------------------------------------------------
# 2. Recompute summaries for both sparsity levels from source JSON
# ------------------------------------------------------------

metric_specs = [
    ("WikiText-2", "wikitext2_test", "perplexity", 1.0),
]
for task, dataset_key in TASKS.items():
    metric_specs.extend([
        (task, dataset_key, "accuracy", 100.0),
        (task, dataset_key, "accuracy_char_normalized", 100.0),
    ])

summaries = {}

for sparsity in [20, 30]:
    summary_rows = []

    for task, dataset_key, metric, scale in metric_specs:
        baseline = read_result(
            RESULTS_ROOT / f"fp16_{dataset_key}.json"
        )
        baseline_value = baseline["summary"][metric] * scale
        values = []

        for seed in SEEDS:
            run_id = f"wanda_s{sparsity}_seed{seed}"
            result = read_result(
                RESULTS_ROOT / run_id / f"{dataset_key}.json"
            )
            check_compatible(baseline, result, run_id)

            if metric == "perplexity":
                assert (
                    result["summary"]["scored_tokens"]
                    == baseline["summary"]["scored_tokens"]
                )

            values.append(result["summary"][metric] * scale)

        mean = float(np.mean(values))
        summary_rows.append({
            "task": task,
            "metric": metric,
            "baseline": baseline_value,
            "seed_42": values[0],
            "seed_43": values[1],
            "seed_44": values[2],
            "seed_mean": mean,
            "seed_sample_sd": float(np.std(values, ddof=1)),
            "mean_change": mean - baseline_value,
        })

    summaries[sparsity] = pd.DataFrame(summary_rows)

    # Save the new 30% summary; leave existing 20% summary files intact.
    if sparsity == 30:
        summaries[sparsity].to_csv(
            SUMMARY_DIR / "wanda_s30_three_seed_summary.csv",
            index=False,
        )
        save_json(
            SUMMARY_DIR / "wanda_s30_three_seed_summary.json",
            {
                "seeds": SEEDS,
                "requested_eligible_sparsity": 0.30,
                "standard_deviation": "sample SD, ddof=1",
                "accuracy_units":
                    "percent; changes in percentage points",
                "perplexity_units":
                    "perplexity; changes in absolute units",
                "note": (
                    "Seed SD describes these three calibration draws "
                    "from the fixed C4 pool. It is not a confidence interval."
                ),
                "results": summary_rows,
            },
        )

print("\nWANDA 30% — THREE-SEED SUMMARY")
print(summaries[30][[
    "task", "metric", "baseline", "seed_mean",
    "seed_sample_sd", "mean_change",
]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# ------------------------------------------------------------
# 3. Descriptive comparison: dense, 20%, and 30%
# ------------------------------------------------------------

comparison = summaries[20][[
    "task", "metric", "baseline", "seed_mean", "seed_sample_sd",
]].rename(columns={
    "seed_mean": "wanda20_mean",
    "seed_sample_sd": "wanda20_seed_sd",
}).merge(
    summaries[30][[
        "task", "metric", "seed_mean", "seed_sample_sd",
    ]].rename(columns={
        "seed_mean": "wanda30_mean",
        "seed_sample_sd": "wanda30_seed_sd",
    }),
    on=["task", "metric"],
    validate="one_to_one",
)

comparison["change_30_minus_20"] = (
    comparison["wanda30_mean"] - comparison["wanda20_mean"]
)

comparison_path = (
    SUMMARY_DIR / "wanda_s20_vs_s30_three_seed_comparison.csv"
)
comparison.to_csv(comparison_path, index=False)

print("\nDENSE VS WANDA 20% VS WANDA 30%")
print(comparison.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}",
))

ppl_row = summaries[30].query("metric == 'perplexity'").iloc[0]
relative_ppl_change = (
    100 * (ppl_row["seed_mean"] / ppl_row["baseline"] - 1)
)
print(f"\n30% mean perplexity increase: {relative_ppl_change:.4f}%")
print("\nComparison saved:", comparison_path)
print("ALL ANALYSES COMPLETE")
print("Bootstrap intervals are unadjusted for multiple comparisons.")
print("The 20%-versus-30% table is descriptive, not a significance test.")


# %% RESUME — Inspect saved work before restoring or running experiments

from pathlib import Path
import zipfile

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
RESULTS_ROOT = PROJECT_ROOT / "results/qwen2_5_0_5b"

benchmarks = [
    "wikitext2_test",
    "arc_easy_test",
    "arc_challenge_test",
    "hellaswag_validation_2000",
]

print("CURRENT PROJECT RESULTS")
runs = ["fp16"] + [
    f"wanda_s{sparsity}_seed{seed}"
    for sparsity in [20, 30, 50]
    for seed in [42, 43, 44]
]

for run_id in runs:
    present = []
    for benchmark in benchmarks:
        path = (
            RESULTS_ROOT / f"fp16_{benchmark}.json"
            if run_id == "fp16"
            else RESULTS_ROOT / run_id / f"{benchmark}.json"
        )
        if path.is_file():
            present.append(benchmark)

    print(f"  {run_id}: {len(present)}/4 evaluation files")

print("\nSAVED SCRIPTS")
scripts_dir = PROJECT_ROOT / "scripts"
scripts = sorted(scripts_dir.glob("*.py")) if scripts_dir.exists() else []
print(f"  {len(scripts)} Python scripts")

print("\nAVAILABLE BACKUP ZIPS")
archives = sorted({
    path
    for root in [Path("/kaggle/input"), Path("/kaggle/working")]
    if root.exists()
    for path in root.rglob("wanda_progress_*.zip")
})

if not archives:
    print("  No matching ZIP archives found.")

for archive in archives:
    print(f"\n  {archive}")
    print(f"  Size: {archive.stat().st_size / 1024**2:.2f} MiB")
    try:
        with zipfile.ZipFile(archive) as z:
            names = z.namelist()
            for marker in [
                "wanda_s30_seed44/wikitext2_test.json",
                "wanda_s30_seed44/hellaswag_validation_2000.json",
                "summaries/wanda_s30_three_seed_summary.csv",
            ]:
                found = any(name.endswith(marker) for name in names)
                print(f"    {marker}: {'PRESENT' if found else 'MISSING'}")
    except zipfile.BadZipFile:
        print("  ERROR: unreadable ZIP.")

print("\nEXTRACTED BACKUPS ATTACHED AS INPUT")
input_root = Path("/kaggle/input")
found_input = False

if input_root.exists():
    for baseline_path in sorted(
        input_root.rglob("fp16_wikitext2_test.json")
    ):
        found_input = True
        result_folder = baseline_path.parent
        print(f"\n  Results folder: {result_folder}")

        for run_id in [
            "wanda_s20_seed44",
            "wanda_s30_seed42",
            "wanda_s30_seed43",
            "wanda_s30_seed44",
        ]:
            count = sum(
                (result_folder / run_id / f"{name}.json").is_file()
                for name in benchmarks
            )
            print(f"    {run_id}: {count}/4 evaluation files")

        summary = (
            result_folder / "summaries"
            / "wanda_s30_three_seed_summary.csv"
        )
        print(f"    30% summary: {'PRESENT' if summary.is_file() else 'MISSING'}")

if not found_input:
    print("  No extracted project backup found.")

print("\nINSPECTION COMPLETE — no files or model weights changed.")


# %% RESUME — Restore the backup containing all 20% and 30% results

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import shutil
import json

SOURCE = Path(
    "/kaggle/input/datasets/omaritani10/"
    "wanda-backup-through-30percent"
)
PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")

timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
PRESERVED = Path("/kaggle/working") / f"before_restore_{timestamp}"

assert SOURCE.is_dir(), f"Backup not found: {SOURCE}"

benchmarks = [
    "wikitext2_test",
    "arc_easy_test",
    "arc_challenge_test",
    "hellaswag_validation_2000",
]
runs = ["fp16"] + [
    f"wanda_s{sparsity}_seed{seed}"
    for sparsity in [20, 30]
    for seed in [42, 43, 44]
]

# Check the source before copying.
required = []
for run_id in runs:
    for benchmark in benchmarks:
        relative = (
            Path("results/qwen2_5_0_5b") / f"fp16_{benchmark}.json"
            if run_id == "fp16"
            else Path("results/qwen2_5_0_5b")
                 / run_id / f"{benchmark}.json"
        )
        required.append(relative)

required.extend([
    Path("scripts/pruning_core.py"),
    Path("scripts/qwen_block_adapter.py"),
    Path("scripts/wanda_s30_seed42_cell.py"),
    Path("scripts/wanda_s30_seed42_evaluation_cell.py"),
    Path("configs/calibration_manifest.json"),
    Path("configs/qwen2_5_0_5b_revision.json"),
    Path(
        "results/qwen2_5_0_5b/summaries/"
        "wanda_s30_three_seed_summary.csv"
    ),
])

for seed in [42, 43, 44]:
    required.append(Path(f"data/calibration/c4_seed_{seed}.json"))
    for sparsity in [20, 30]:
        required.append(Path(
            f"data/pruning_masks/"
            f"qwen2_5_0_5b_wanda_s{sparsity}_seed{seed}.npz"
        ))

missing = [str(path) for path in required if not (SOURCE / path).is_file()]
assert not missing, "Backup is missing required files:\n" + "\n".join(missing)

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

files = sorted(path for path in SOURCE.rglob("*") if path.is_file())
restored = 0
unchanged = 0

print(f"Restoring from: {SOURCE}")
print(f"Checking and copying {len(files)} files...", flush=True)

for source_file in files:
    relative = source_file.relative_to(SOURCE)
    destination = PROJECT_ROOT / relative
    source_hash = sha256_file(source_file)

    if destination.exists():
        assert destination.is_file(), f"Unexpected directory: {destination}"

        if sha256_file(destination) == source_hash:
            unchanged += 1
            continue

        preserved_file = PRESERVED / relative
        preserved_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(destination, preserved_file)

    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_file, destination)
    assert sha256_file(destination) == source_hash, (
        f"Copy verification failed: {relative}"
    )
    restored += 1

print("\nRESTORED EVALUATIONS")
for run_id in runs:
    for benchmark in benchmarks:
        path = (
            PROJECT_ROOT / "results/qwen2_5_0_5b"
            / f"fp16_{benchmark}.json"
            if run_id == "fp16"
            else PROJECT_ROOT / "results/qwen2_5_0_5b"
            / run_id / f"{benchmark}.json"
        )
        result = json.loads(path.read_text(encoding="utf-8"))
        assert "run_spec" in result and "summary" in result
        assert result["run_spec"]["method"] == run_id

    print(f"  {run_id}: 4/4 result files verified")

print(f"\nFiles restored: {restored}")
print(f"Identical files retained: {unchanged}")
if PRESERVED.exists():
    print("Previous file versions preserved at:", PRESERVED)

print("\nRESTORATION COMPLETE")
print("All copied files match the attached backup.")
print("No model was loaded and no experiments were rerun.")
print("Next experiment: Wanda 50%, seed 42.")


# %% NEW EXPERIMENT — Wanda 50%, calibration seed 42

from pathlib import Path
import gc
import hashlib
import importlib.util
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
NEXT_RUN = "wanda_s50_seed42"

source_path = PROJECT_ROOT / "scripts/wanda_s30_seed42_cell.py"
target_path = PROJECT_ROOT / "scripts" / f"{NEXT_RUN}_cell.py"
next_report_path = (
    PROJECT_ROOT / "results/qwen2_5_0_5b"
    / NEXT_RUN / "pruning_report.json"
)
next_mask_path = (
    PROJECT_ROOT / "data/pruning_masks"
    / f"qwen2_5_0_5b_{NEXT_RUN}.npz"
)

assert torch.cuda.is_available(), "Enable the GPU before continuing."
assert source_path.is_file(), f"Missing implementation: {source_path}"
assert not next_report_path.exists(), (
    "This experiment already has a pruning report. Stop to avoid overwriting it."
)
assert not next_mask_path.exists(), (
    "This experiment already has a saved mask. Stop so we can inspect it."
)

# Verify the original seed-42 calibration data.
calibration_path = PROJECT_ROOT / "data/calibration/c4_seed_42.json"
expected_hash = (
    "3cd26f5c111319900449d36d7cdc5e0107b"
    "0642665dd3bd2c9c64ae93fc73254"
)
assert calibration_path.is_file()
assert hashlib.sha256(calibration_path.read_bytes()).hexdigest() == expected_hash

# Adapt only the sparsity setting and experiment identifier.
source = source_path.read_text(encoding="utf-8")
assert source.count('RUN_ID = "wanda_s30_seed42"') == 1
assert source.count("SEED = 42\n") == 1
assert source.count("SPARSITY = 0.30") == 1
assert "input_hist_raw" not in source

source = source.replace("wanda_s30_seed42", NEXT_RUN)
source = source.replace("SPARSITY = 0.30", "SPARSITY = 0.50")
source = source.replace("30%", "50%")

compiled_script = compile(source, str(target_path), "exec")

# Restore pruning helpers lost when the session stopped.
def load_helper(module_name, filename):
    path = PROJECT_ROOT / "scripts" / filename
    assert path.is_file(), f"Missing helper: {path}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

core = load_helper("wanda_core_s50_seed42", "pruning_core.py")
adapter = load_helper("wanda_adapter_s50_seed42", "qwen_block_adapter.py")

ActivationStats = core.ActivationStats
pruning_mask = core.pruning_mask
clone_tree = adapter.clone_tree
trees_equal = adapter.trees_equal
unpack_block_call = adapter.unpack_block_call
run_decoder_block = adapter.run_decoder_block

# Release any previous model references.
for variable_name in [
    "model", "loaded_model", "blocks", "block", "layer",
    "module", "modules", "current_modules", "current_weight",
    "weight", "eligible_layers", "projection", "projections",
    "statistics", "stats", "inps", "outs", "shared_kwargs",
    "outputs", "output", "forward_output", "warmup",
]:
    globals().pop(variable_name, None)

gc.collect()
torch.cuda.empty_cache()

MODEL_ID = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
CACHE_DIR = PROJECT_ROOT / "model_cache"

print("GPU:", torch.cuda.get_device_name(0))
print("Loading the original dense Qwen2.5-0.5B...", flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    cache_dir=str(CACHE_DIR),
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    cache_dir=str(CACHE_DIR),
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
)
model.eval()
model.requires_grad_(False)

assert sum(p.numel() for p in model.parameters()) == 494032768
assert next(model.parameters()).device == torch.device("cuda:0")
assert next(model.parameters()).dtype == torch.float16
assert not hasattr(model, "_compression_run_id")

target_path.write_text(source, encoding="utf-8")

print("Seed-42 calibration hash verified.")
print("Starting Wanda 50%, seed 42...", flush=True)

# The implementation checks eligible weights are dense before pruning.
exec(compiled_script, globals())

assert model._compression_run_id == "wanda_s50_seed42"

finished = json.loads(
    (
        PROJECT_ROOT / "results/qwen2_5_0_5b"
        / "wanda_s50_seed42/pruning_report.json"
    ).read_text(encoding="utf-8")
)
assert finished["status"] == "completed"
assert finished["calibration_seed"] == 42
assert finished["requested_eligible_sparsity"] == 0.50

print("\nWANDA 50%, SEED 42 COMPLETE")
print("Keep this model loaded for evaluation.")


# %% EVALUATION — Wanda 50%, calibration seed 42

from pathlib import Path
import json

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
EXPECTED_RUN = "wanda_s50_seed42"

source_path = (
    PROJECT_ROOT / "scripts/wanda_s30_seed42_evaluation_cell.py"
)
target_path = (
    PROJECT_ROOT / "scripts" / f"{EXPECTED_RUN}_evaluation_cell.py"
)
pruning_report_path = (
    PROJECT_ROOT / "results/qwen2_5_0_5b"
    / EXPECTED_RUN / "pruning_report.json"
)

assert "model" in globals() and "tokenizer" in globals()
assert getattr(model, "_compression_run_id", None) == EXPECTED_RUN, (
    "The loaded model is not Wanda 50%, seed 42."
)
assert source_path.is_file(), f"Missing evaluator: {source_path}"
assert pruning_report_path.is_file(), (
    f"Missing pruning report: {pruning_report_path}"
)

pruning_report = json.loads(
    pruning_report_path.read_text(encoding="utf-8")
)
assert pruning_report["status"] == "completed"
assert pruning_report["run_id"] == EXPECTED_RUN
assert pruning_report["calibration_seed"] == 42
assert pruning_report["requested_eligible_sparsity"] == 0.50

# Reuse the saved evaluator without changing its scoring functions.
# It also restores the evaluation helpers lost after restarting.
source = source_path.read_text(encoding="utf-8")

assert source.count('RUN_ID = "wanda_s30_seed42"') == 1
assert source.count('assert report["calibration_seed"] == 42') == 1
assert source.count(
    'assert report["requested_eligible_sparsity"] == 0.30'
) == 1
assert "input_hist_raw" not in source, (
    "Unexpected notebook-history saving block in the evaluator."
)

source = source.replace("wanda_s30_seed42", EXPECTED_RUN)
source = source.replace(
    'assert report["requested_eligible_sparsity"] == 0.30',
    'assert report["requested_eligible_sparsity"] == 0.50',
)
source = source.replace("30%", "50%")

compiled_script = compile(source, str(target_path), "exec")
target_path.write_text(source, encoding="utf-8")

print("Verified loaded run:", EXPECTED_RUN)
print("Evaluation script saved:", target_path)
print("Starting all four benchmarks...", flush=True)

exec(compiled_script, globals())


# %% NEW EXPERIMENT — Wanda 50%, calibration seed 43

from pathlib import Path
import gc
import hashlib
import importlib.util
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
NEXT_RUN = "wanda_s50_seed43"

source_path = PROJECT_ROOT / "scripts/wanda_s50_seed42_cell.py"
target_path = PROJECT_ROOT / "scripts" / f"{NEXT_RUN}_cell.py"
next_report_path = (
    PROJECT_ROOT / "results/qwen2_5_0_5b"
    / NEXT_RUN / "pruning_report.json"
)
next_mask_path = (
    PROJECT_ROOT / "data/pruning_masks"
    / f"qwen2_5_0_5b_{NEXT_RUN}.npz"
)

assert torch.cuda.is_available(), "Enable the GPU before continuing."
assert source_path.is_file(), f"Missing implementation: {source_path}"
assert not next_report_path.exists(), (
    "This experiment already has a pruning report."
)
assert not next_mask_path.exists(), (
    "This experiment already has a saved mask."
)

# Verify the original seed-43 calibration data.
calibration_path = PROJECT_ROOT / "data/calibration/c4_seed_43.json"
expected_hash = (
    "24b65876bab5097afa8708ec0fb47261d603"
    "c08a059dec3c8c89f5b0c57e3f9f"
)
assert calibration_path.is_file()
assert hashlib.sha256(calibration_path.read_bytes()).hexdigest() == expected_hash

# Adapt the saved implementation without changing the pruning algorithm.
source = source_path.read_text(encoding="utf-8")
assert source.count('RUN_ID = "wanda_s50_seed42"') == 1
assert source.count("SEED = 42\n") == 1
assert source.count("SPARSITY = 0.50") == 1
assert "input_hist_raw" not in source

source = source.replace("wanda_s50_seed42", NEXT_RUN)
source = source.replace("SEED = 42\n", "SEED = 43\n")
source = source.replace("seed 42", "seed 43")
source = source.replace("Seed 42", "Seed 43")
source = source.replace("seed-42", "seed-43")

compiled_script = compile(source, str(target_path), "exec")

def load_helper(module_name, filename):
    path = PROJECT_ROOT / "scripts" / filename
    assert path.is_file(), f"Missing helper: {path}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

core = load_helper("wanda_core_s50_seed43", "pruning_core.py")
adapter = load_helper("wanda_adapter_s50_seed43", "qwen_block_adapter.py")

ActivationStats = core.ActivationStats
pruning_mask = core.pruning_mask
clone_tree = adapter.clone_tree
trees_equal = adapter.trees_equal
unpack_block_call = adapter.unpack_block_call
run_decoder_block = adapter.run_decoder_block

# Release the previous model and references to its layers.
for variable_name in [
    "model", "loaded_model", "blocks", "block", "layer",
    "module", "modules", "current_modules", "current_weight",
    "weight", "eligible_layers", "projection", "projections",
    "statistics", "stats", "inps", "outs", "shared_kwargs",
    "outputs", "output", "forward_output", "warmup",
]:
    globals().pop(variable_name, None)

gc.collect()
torch.cuda.empty_cache()

MODEL_ID = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
CACHE_DIR = PROJECT_ROOT / "model_cache"

print("Reloading the original dense Qwen2.5-0.5B...", flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    cache_dir=str(CACHE_DIR),
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    cache_dir=str(CACHE_DIR),
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
)
model.eval()
model.requires_grad_(False)

assert sum(p.numel() for p in model.parameters()) == 494032768
assert next(model.parameters()).device == torch.device("cuda:0")
assert next(model.parameters()).dtype == torch.float16
assert not hasattr(model, "_compression_run_id")

target_path.write_text(source, encoding="utf-8")

print("Seed-43 calibration hash verified.")
print("Starting Wanda 50%, seed 43...", flush=True)

# The implementation checks eligible weights are dense before pruning.
exec(compiled_script, globals())

assert model._compression_run_id == "wanda_s50_seed43"

finished = json.loads(
    (
        PROJECT_ROOT / "results/qwen2_5_0_5b"
        / "wanda_s50_seed43/pruning_report.json"
    ).read_text(encoding="utf-8")
)
assert finished["status"] == "completed"
assert finished["calibration_seed"] == 43
assert finished["requested_eligible_sparsity"] == 0.50

print("\nWANDA 50%, SEED 43 COMPLETE")
print("Keep this model loaded for evaluation.")


# %% EVALUATION — Wanda 50%, calibration seed 43

from pathlib import Path
import json

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
EXPECTED_RUN = "wanda_s50_seed43"

source_path = (
    PROJECT_ROOT / "scripts/wanda_s50_seed42_evaluation_cell.py"
)
target_path = (
    PROJECT_ROOT / "scripts" / f"{EXPECTED_RUN}_evaluation_cell.py"
)
pruning_report_path = (
    PROJECT_ROOT / "results/qwen2_5_0_5b"
    / EXPECTED_RUN / "pruning_report.json"
)

assert "model" in globals() and "tokenizer" in globals()
assert getattr(model, "_compression_run_id", None) == EXPECTED_RUN, (
    "The loaded model is not Wanda 50%, seed 43."
)
assert source_path.is_file(), f"Missing evaluator: {source_path}"
assert pruning_report_path.is_file(), (
    f"Missing pruning report: {pruning_report_path}"
)

pruning_report = json.loads(
    pruning_report_path.read_text(encoding="utf-8")
)
assert pruning_report["status"] == "completed"
assert pruning_report["run_id"] == EXPECTED_RUN
assert pruning_report["calibration_seed"] == 43
assert pruning_report["requested_eligible_sparsity"] == 0.50

# Adapt the saved evaluator without changing its scoring functions.
source = source_path.read_text(encoding="utf-8")

assert source.count('RUN_ID = "wanda_s50_seed42"') == 1
assert source.count('assert report["calibration_seed"] == 42') == 1
assert source.count(
    'assert report["requested_eligible_sparsity"] == 0.50'
) == 1
assert "input_hist_raw" not in source, (
    "Unexpected notebook-history saving block in the evaluator."
)

source = source.replace("wanda_s50_seed42", EXPECTED_RUN)
source = source.replace(
    'assert report["calibration_seed"] == 42',
    'assert report["calibration_seed"] == 43',
)
source = source.replace("seed 42", "seed 43")
source = source.replace("SEED 42", "SEED 43")

compiled_script = compile(source, str(target_path), "exec")
target_path.write_text(source, encoding="utf-8")

print("Verified loaded run:", EXPECTED_RUN)
print("Evaluation script saved:", target_path)
print("Starting all four benchmarks...", flush=True)

exec(compiled_script, globals())


# %% NEW EXPERIMENT — Wanda 50%, calibration seed 44

from pathlib import Path
import gc
import hashlib
import importlib.util
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
NEXT_RUN = "wanda_s50_seed44"

source_path = PROJECT_ROOT / "scripts/wanda_s50_seed43_cell.py"
target_path = PROJECT_ROOT / "scripts" / f"{NEXT_RUN}_cell.py"
next_report_path = (
    PROJECT_ROOT / "results/qwen2_5_0_5b"
    / NEXT_RUN / "pruning_report.json"
)
next_mask_path = (
    PROJECT_ROOT / "data/pruning_masks"
    / f"qwen2_5_0_5b_{NEXT_RUN}.npz"
)

assert torch.cuda.is_available(), "Enable the GPU before continuing."
assert source_path.is_file(), f"Missing implementation: {source_path}"
assert not next_report_path.exists(), (
    "This experiment already has a pruning report."
)
assert not next_mask_path.exists(), (
    "This experiment already has a saved mask."
)

# Verify the original seed-44 calibration data.
calibration_path = PROJECT_ROOT / "data/calibration/c4_seed_44.json"
expected_hash = (
    "9d7d578c15df1ebb046b05114702ab696c292"
    "c8dabc39169125db75955faa778"
)
assert calibration_path.is_file()
assert hashlib.sha256(calibration_path.read_bytes()).hexdigest() == expected_hash

# Change the seed and run identifier, leaving the algorithm unchanged.
source = source_path.read_text(encoding="utf-8")
assert source.count('RUN_ID = "wanda_s50_seed43"') == 1
assert source.count("SEED = 43\n") == 1
assert source.count("SPARSITY = 0.50") == 1
assert "input_hist_raw" not in source

source = source.replace("wanda_s50_seed43", NEXT_RUN)
source = source.replace("SEED = 43\n", "SEED = 44\n")
source = source.replace("seed 43", "seed 44")
source = source.replace("Seed 43", "Seed 44")
source = source.replace("seed-43", "seed-44")

compiled_script = compile(source, str(target_path), "exec")

def load_helper(module_name, filename):
    path = PROJECT_ROOT / "scripts" / filename
    assert path.is_file(), f"Missing helper: {path}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

core = load_helper("wanda_core_s50_seed44", "pruning_core.py")
adapter = load_helper("wanda_adapter_s50_seed44", "qwen_block_adapter.py")

ActivationStats = core.ActivationStats
pruning_mask = core.pruning_mask
clone_tree = adapter.clone_tree
trees_equal = adapter.trees_equal
unpack_block_call = adapter.unpack_block_call
run_decoder_block = adapter.run_decoder_block

# Release the previous model and references to its layers.
for variable_name in [
    "model", "loaded_model", "blocks", "block", "layer",
    "module", "modules", "current_modules", "current_weight",
    "weight", "eligible_layers", "projection", "projections",
    "statistics", "stats", "inps", "outs", "shared_kwargs",
    "outputs", "output", "forward_output", "warmup",
]:
    globals().pop(variable_name, None)

gc.collect()
torch.cuda.empty_cache()

MODEL_ID = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
CACHE_DIR = PROJECT_ROOT / "model_cache"

print("Reloading the original dense Qwen2.5-0.5B...", flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    cache_dir=str(CACHE_DIR),
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    cache_dir=str(CACHE_DIR),
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
)
model.eval()
model.requires_grad_(False)

assert sum(p.numel() for p in model.parameters()) == 494032768
assert next(model.parameters()).device == torch.device("cuda:0")
assert next(model.parameters()).dtype == torch.float16
assert not hasattr(model, "_compression_run_id")

target_path.write_text(source, encoding="utf-8")

print("Seed-44 calibration hash verified.")
print("Starting Wanda 50%, seed 44...", flush=True)

# The implementation checks eligible weights are dense before pruning.
exec(compiled_script, globals())

assert model._compression_run_id == "wanda_s50_seed44"

finished = json.loads(
    (
        PROJECT_ROOT / "results/qwen2_5_0_5b"
        / "wanda_s50_seed44/pruning_report.json"
    ).read_text(encoding="utf-8")
)
assert finished["status"] == "completed"
assert finished["calibration_seed"] == 44
assert finished["requested_eligible_sparsity"] == 0.50

print("\nWANDA 50%, SEED 44 COMPLETE")
print("Keep this model loaded for evaluation.")


# %% EVALUATION — Wanda 50%, calibration seed 44

from pathlib import Path
import json

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
EXPECTED_RUN = "wanda_s50_seed44"

source_path = (
    PROJECT_ROOT / "scripts/wanda_s50_seed43_evaluation_cell.py"
)
target_path = (
    PROJECT_ROOT / "scripts" / f"{EXPECTED_RUN}_evaluation_cell.py"
)
pruning_report_path = (
    PROJECT_ROOT / "results/qwen2_5_0_5b"
    / EXPECTED_RUN / "pruning_report.json"
)

assert "model" in globals() and "tokenizer" in globals()
assert getattr(model, "_compression_run_id", None) == EXPECTED_RUN, (
    "The loaded model is not Wanda 50%, seed 44."
)
assert source_path.is_file(), f"Missing evaluator: {source_path}"
assert pruning_report_path.is_file(), (
    f"Missing pruning report: {pruning_report_path}"
)

pruning_report = json.loads(
    pruning_report_path.read_text(encoding="utf-8")
)
assert pruning_report["status"] == "completed"
assert pruning_report["run_id"] == EXPECTED_RUN
assert pruning_report["calibration_seed"] == 44
assert pruning_report["requested_eligible_sparsity"] == 0.50

# Adapt the saved evaluator without changing its scoring functions.
source = source_path.read_text(encoding="utf-8")

assert source.count('RUN_ID = "wanda_s50_seed43"') == 1
assert source.count('assert report["calibration_seed"] == 43') == 1
assert source.count(
    'assert report["requested_eligible_sparsity"] == 0.50'
) == 1
assert "input_hist_raw" not in source, (
    "Unexpected notebook-history saving block in the evaluator."
)

source = source.replace("wanda_s50_seed43", EXPECTED_RUN)
source = source.replace(
    'assert report["calibration_seed"] == 43',
    'assert report["calibration_seed"] == 44',
)
source = source.replace("seed 43", "seed 44")
source = source.replace("SEED 43", "SEED 44")

compiled_script = compile(source, str(target_path), "exec")
target_path.write_text(source, encoding="utf-8")

print("Verified loaded run:", EXPECTED_RUN)
print("Evaluation script saved:", target_path)
print("Starting all four benchmarks...", flush=True)

exec(compiled_script, globals())


# %% ANALYSIS — Wanda 50% paired analyses and all-sparsity summary

from pathlib import Path
import json

import numpy as np
import pandas as pd

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
RESULTS_ROOT = PROJECT_ROOT / "results/qwen2_5_0_5b"
SUMMARY_DIR = RESULTS_ROOT / "summaries"
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44]
TASKS = {
    "ARC-Easy": "arc_easy_test",
    "ARC-Challenge": "arc_challenge_test",
    "HellaSwag": "hellaswag_validation_2000",
}

def read_result(path):
    assert path.is_file(), f"Missing result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))

def save_json(path, payload):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)

def check_compatible(baseline, result, run_id):
    assert result["run_spec"]["method"] == run_id
    for field in ["model", "dataset_sha256", "protocol"]:
        assert baseline["run_spec"][field] == result["run_spec"][field], (
            f"{run_id}: mismatched {field}"
        )

(PROJECT_ROOT / "scripts/wanda_s50_analysis_cell.py").write_text(
    get_ipython().history_manager.input_hist_raw[-1],
    encoding="utf-8",
)

# 1. Paired analyses: each 50% run versus the dense baseline.
all_paired = []

for seed in SEEDS:
    run_id = f"wanda_s50_seed{seed}"
    run_dir = RESULTS_ROOT / run_id
    rng = np.random.default_rng(2026)
    paired_rows = []

    for task, dataset_key in TASKS.items():
        baseline = read_result(
            RESULTS_ROOT / f"fp16_{dataset_key}.json"
        )
        result = read_result(run_dir / f"{dataset_key}.json")
        check_compatible(baseline, result, run_id)

        before_records = baseline["records"]
        after_records = result["records"]
        assert len(before_records) == len(after_records)
        assert len(before_records) == baseline["summary"]["examples"]
        assert len(after_records) == result["summary"]["examples"]

        for index, (before, after) in enumerate(
            zip(before_records, after_records)
        ):
            assert before["row_index"] == after["row_index"] == index
            assert before["source_id"] == after["source_id"]
            assert before["gold_index"] == after["gold_index"]

        for label, correctness_key, metric in [
            ("Raw accuracy", "raw_correct", "accuracy"),
            (
                "Character-normalized accuracy",
                "normalized_correct",
                "accuracy_char_normalized",
            ),
        ]:
            before = np.array(
                [r[correctness_key] for r in before_records], dtype=bool
            )
            after = np.array(
                [r[correctness_key] for r in after_records], dtype=bool
            )
            assert np.isclose(before.mean(), baseline["summary"][metric])
            assert np.isclose(after.mean(), result["summary"][metric])

            n = len(before)
            improved = int((~before & after).sum())
            worsened = int((before & ~after).sum())
            both_correct = int((before & after).sum())
            both_wrong = int((~before & ~after).sum())

            probabilities = np.array([
                worsened, both_correct + both_wrong, improved,
            ], dtype=float) / n

            draws = rng.multinomial(n, probabilities, size=10_000)
            changes = 100.0 * (draws[:, 2] - draws[:, 0]) / n
            lower, upper = np.quantile(changes, [0.025, 0.975])

            paired_rows.append({
                "run_id": run_id,
                "seed": seed,
                "task": task,
                "metric": label,
                "examples": n,
                "change_percentage_points":
                    100.0 * (improved - worsened) / n,
                "ci95_lower_pp": float(lower),
                "ci95_upper_pp": float(upper),
                "improved_questions": improved,
                "worsened_questions": worsened,
                "both_correct": both_correct,
                "both_wrong": both_wrong,
            })

    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(run_dir / "paired_accuracy_analysis.csv", index=False)
    save_json(run_dir / "paired_accuracy_analysis.json", {
        "run_id": run_id,
        "method": "paired example-level percentile bootstrap",
        "bootstrap_seed": 2026,
        "bootstrap_draws": 10_000,
        "confidence_level": 0.95,
        "multiple_comparison_adjustment": False,
        "note": (
            "Intervals describe example-level uncertainty for a fixed "
            "pruning run, not calibration-seed uncertainty."
        ),
        "results": paired_rows,
    })
    all_paired.extend(paired_rows)

    print(f"\n{run_id} — PAIRED ANALYSIS")
    print(paired_df[[
        "task", "metric", "change_percentage_points",
        "ci95_lower_pp", "ci95_upper_pp",
        "improved_questions", "worsened_questions",
    ]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

pd.DataFrame(all_paired).to_csv(
    SUMMARY_DIR / "wanda_s50_all_seeds_paired_analysis.csv",
    index=False,
)

# 2. Summarize all three sparsity levels directly from source results.
metric_specs = [("WikiText-2", "wikitext2_test", "perplexity", 1.0)]
for task, dataset_key in TASKS.items():
    metric_specs.extend([
        (task, dataset_key, "accuracy", 100.0),
        (task, dataset_key, "accuracy_char_normalized", 100.0),
    ])

all_summary_rows = []

for sparsity in [20, 30, 50]:
    rows = []

    for task, dataset_key, metric, scale in metric_specs:
        baseline = read_result(
            RESULTS_ROOT / f"fp16_{dataset_key}.json"
        )
        baseline_value = baseline["summary"][metric] * scale
        values = []

        for seed in SEEDS:
            run_id = f"wanda_s{sparsity}_seed{seed}"
            result = read_result(
                RESULTS_ROOT / run_id / f"{dataset_key}.json"
            )
            check_compatible(baseline, result, run_id)

            if metric == "perplexity":
                assert (
                    result["summary"]["scored_tokens"]
                    == baseline["summary"]["scored_tokens"]
                )

            values.append(result["summary"][metric] * scale)

        mean = float(np.mean(values))
        rows.append({
            "requested_sparsity_percent": sparsity,
            "task": task,
            "metric": metric,
            "baseline": baseline_value,
            "seed_42": values[0],
            "seed_43": values[1],
            "seed_44": values[2],
            "seed_mean": mean,
            "seed_sample_sd": float(np.std(values, ddof=1)),
            "mean_change": mean - baseline_value,
        })

    all_summary_rows.extend(rows)

    if sparsity == 50:
        summary50 = pd.DataFrame(rows)
        summary50.to_csv(
            SUMMARY_DIR / "wanda_s50_three_seed_summary.csv",
            index=False,
        )
        save_json(
            SUMMARY_DIR / "wanda_s50_three_seed_summary.json",
            {
                "seeds": SEEDS,
                "standard_deviation": "sample SD, ddof=1",
                "accuracy_units": "percent; changes in percentage points",
                "perplexity_units": "perplexity; changes in absolute units",
                "note": (
                    "Seed SD describes only these three calibration "
                    "draws from the fixed C4 pool."
                ),
                "results": rows,
            },
        )

all_summary = pd.DataFrame(all_summary_rows)
all_summary.to_csv(
    SUMMARY_DIR / "wanda_all_sparsities_three_seed_summary.csv",
    index=False,
)

print("\nWANDA 50% — THREE-SEED SUMMARY")
print(summary50[[
    "task", "metric", "baseline", "seed_mean",
    "seed_sample_sd", "mean_change",
]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# 3. Compact descriptive comparison.
comparison_rows = []
for task, dataset_key, metric, scale in metric_specs:
    subset = all_summary[
        (all_summary["task"] == task)
        & (all_summary["metric"] == metric)
    ]
    comparison_row = {
        "task": task,
        "metric": metric,
        "baseline": float(subset.iloc[0]["baseline"]),
    }
    for sparsity in [20, 30, 50]:
        row = subset[
            subset["requested_sparsity_percent"] == sparsity
        ].iloc[0]
        comparison_row[f"wanda{sparsity}_mean"] = float(row["seed_mean"])
        comparison_row[f"wanda{sparsity}_sd"] = float(row["seed_sample_sd"])
    comparison_rows.append(comparison_row)

comparison = pd.DataFrame(comparison_rows)
comparison_path = (
    SUMMARY_DIR / "wanda_s20_s30_s50_comparison.csv"
)
comparison.to_csv(comparison_path, index=False)

print("\nDENSE VS WANDA 20%, 30%, 50%")
print(comparison.to_string(
    index=False, float_format=lambda x: f"{x:.4f}"
))

ppl = summary50[summary50["metric"] == "perplexity"].iloc[0]
print(
    "\n50% mean perplexity increase: "
    f"{100 * (ppl['seed_mean'] / ppl['baseline'] - 1):.4f}%"
)
print("\nSaved summaries to:", SUMMARY_DIR)
print("ALL WANDA ANALYSES COMPLETE")
print("Confidence intervals are unadjusted for multiple comparisons.")
print("Cross-sparsity comparisons are descriptive.")


# %% CREATE AND VERIFY A FRESH PROJECT BACKUP

from pathlib import Path
from datetime import datetime, timezone
import zipfile

from IPython.display import display, FileLink

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
assert PROJECT_ROOT.is_dir(), "Project folder not found."

timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
zip_path = Path("/kaggle/working") / f"wanda_progress_{timestamp}.zip"

# Include experiment evidence; exclude downloaded model caches.
folders = [
    "environment", "configs", "data",
    "results", "scripts", "logs", "figures",
]

files = sorted({
    path
    for folder in folders
    if (PROJECT_ROOT / folder).exists()
    for path in (PROJECT_ROOT / folder).rglob("*")
    if path.is_file()
})

assert files, "No project files found; backup was not created."

# Ensure all 40 completed benchmark results are present.
benchmarks = [
    "wikitext2_test",
    "arc_easy_test",
    "arc_challenge_test",
    "hellaswag_validation_2000",
]
runs = ["fp16"] + [
    f"wanda_s{sparsity}_seed{seed}"
    for sparsity in [20, 30, 50]
    for seed in [42, 43, 44]
]

for run_id in runs:
    for benchmark in benchmarks:
        path = (
            PROJECT_ROOT / "results/qwen2_5_0_5b"
            / f"fp16_{benchmark}.json"
            if run_id == "fp16"
            else PROJECT_ROOT / "results/qwen2_5_0_5b"
            / run_id / f"{benchmark}.json"
        )
        assert path.is_file(), f"Missing completed result: {path}"

print(f"Creating backup of {len(files)} files...", flush=True)

with zipfile.ZipFile(
    zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
) as archive:
    for path in files:
        archive.write(path, arcname=path.relative_to(PROJECT_ROOT))

with zipfile.ZipFile(zip_path) as archive:
    assert archive.testzip() is None, "Backup integrity check failed."
    assert len(archive.namelist()) == len(files)

print("\nBACKUP VERIFIED")
print("All 40 completed benchmark result files are included.")
print(f"Size: {zip_path.stat().st_size / 1024**2:.2f} MiB")
print("Filename:", zip_path.name)
print("Location:", zip_path)

display(FileLink(str(zip_path)))


# %% RESUME — Find, restore, and verify the latest complete Wanda backup

from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
import hashlib
import json
import shutil
import zipfile

INPUT_ROOT = Path("/kaggle/input")
PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
PRESERVED = Path("/kaggle/working") / f"before_restore_{timestamp}"

benchmarks = [
    "wikitext2_test",
    "arc_easy_test",
    "arc_challenge_test",
    "hellaswag_validation_2000",
]
runs = ["fp16"] + [
    f"wanda_s{sparsity}_seed{seed}"
    for sparsity in [20, 30, 50]
    for seed in [42, 43, 44]
]

required = []
for run_id in runs:
    for benchmark in benchmarks:
        relative = (
            f"results/qwen2_5_0_5b/fp16_{benchmark}.json"
            if run_id == "fp16"
            else f"results/qwen2_5_0_5b/{run_id}/{benchmark}.json"
        )
        required.append(relative)

required += [
    "scripts/pruning_core.py",
    "scripts/qwen_block_adapter.py",
    "scripts/wanda_s50_seed42_evaluation_cell.py",
    "configs/qwen2_5_0_5b_revision.json",
    "configs/calibration_manifest.json",
    "results/qwen2_5_0_5b/summaries/wanda_s50_three_seed_summary.csv",
]

for seed in [42, 43, 44]:
    required.append(f"data/calibration/c4_seed_{seed}.json")
    for sparsity in [20, 30, 50]:
        run_id = f"wanda_s{sparsity}_seed{seed}"
        required.extend([
            f"data/pruning_masks/qwen2_5_0_5b_{run_id}.npz",
            f"results/qwen2_5_0_5b/{run_id}/pruning_report.json",
        ])

assert INPUT_ROOT.is_dir(), "No Kaggle input folder found."

# Find complete extracted backups.
candidates = []
for baseline in sorted(INPUT_ROOT.rglob("fp16_wikitext2_test.json")):
    root = baseline.parent.parent.parent
    if all((root / relative).is_file() for relative in required):
        candidates.append(("folder", root, ""))

# Find complete backups still stored as ZIPs.
for archive_path in sorted(INPUT_ROOT.rglob("*.zip")):
    try:
        with zipfile.ZipFile(archive_path) as archive:
            names = set(archive.namelist())
            marker = "results/qwen2_5_0_5b/fp16_wikitext2_test.json"
            prefixes = {
                name[:-len(marker)]
                for name in names
                if name.endswith(marker)
            }
            for prefix in sorted(prefixes):
                if all(prefix + relative in names for relative in required):
                    candidates.append(("zip", archive_path, prefix))
    except zipfile.BadZipFile:
        print("Skipping unreadable ZIP:", archive_path)

if len(candidates) != 1:
    print("\nComplete backup candidates:")
    for candidate in candidates:
        print(" ", candidate)
    raise RuntimeError(
        f"Found {len(candidates)} complete backups; expected one. "
        "Check the candidates listed above. No files were restored."
    )

kind, source, prefix = candidates[0]
print("Complete backup found:", source)
print("Format:", kind)

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def destination_for(relative):
    relative = PurePosixPath(relative)
    assert not relative.is_absolute() and ".." not in relative.parts, (
        f"Unsafe path: {relative}"
    )
    return PROJECT_ROOT.joinpath(*relative.parts)

def preserve_existing(destination, relative):
    if destination.exists():
        assert destination.is_file(), f"Unexpected directory: {destination}"
        preserved_file = PRESERVED / relative
        preserved_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(destination, preserved_file)

restored = 0
unchanged = 0

if kind == "folder":
    files = sorted(path for path in source.rglob("*") if path.is_file())
    print(f"Checking and restoring {len(files)} files...", flush=True)

    for source_file in files:
        relative = source_file.relative_to(source).as_posix()
        destination = destination_for(relative)
        expected_hash = sha256_file(source_file)

        if destination.is_file() and sha256_file(destination) == expected_hash:
            unchanged += 1
            continue

        preserve_existing(destination, relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_file, destination)
        assert sha256_file(destination) == expected_hash, (
            f"Copy verification failed: {relative}"
        )
        restored += 1

else:
    with zipfile.ZipFile(source) as archive:
        assert archive.testzip() is None, "ZIP integrity check failed."
        entries = [
            entry for entry in archive.infolist()
            if not entry.is_dir() and entry.filename.startswith(prefix)
        ]
        print(f"Checking and restoring {len(entries)} files...", flush=True)

        for entry in entries:
            relative = entry.filename[len(prefix):]
            destination = destination_for(relative)
            data = archive.read(entry)
            expected_hash = hashlib.sha256(data).hexdigest()

            if destination.is_file() and sha256_file(destination) == expected_hash:
                unchanged += 1
                continue

            preserve_existing(destination, relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            assert sha256_file(destination) == expected_hash, (
                f"Copy verification failed: {relative}"
            )
            restored += 1

print("\nRESTORED EVALUATIONS")
for run_id in runs:
    for benchmark in benchmarks:
        relative = (
            f"results/qwen2_5_0_5b/fp16_{benchmark}.json"
            if run_id == "fp16"
            else f"results/qwen2_5_0_5b/{run_id}/{benchmark}.json"
        )
        result = json.loads(
            (PROJECT_ROOT / relative).read_text(encoding="utf-8")
        )
        assert result["run_spec"]["method"] == run_id
        assert "summary" in result

    print(f"  {run_id}: 4/4 result files verified")

# Check whether magnitude pruning had already started.
print("\nMAGNITUDE PROGRESS")
for sparsity in [20, 30, 50]:
    run_id = f"magnitude_s{sparsity}"
    run_dir = PROJECT_ROOT / "results/qwen2_5_0_5b" / run_id
    report_exists = (run_dir / "pruning_report.json").is_file()
    mask_exists = (
        PROJECT_ROOT / "data/pruning_masks"
        / f"qwen2_5_0_5b_{run_id}.npz"
    ).is_file()
    completed = sum(
        (run_dir / f"{benchmark}.json").is_file()
        for benchmark in benchmarks
    )
    print(
        f"  {run_id}: report={report_exists}, mask={mask_exists}, "
        f"evaluations={completed}/4"
    )

print(f"\nFiles restored: {restored}")
print(f"Identical files retained: {unchanged}")
if PRESERVED.exists():
    print("Previous file versions preserved at:", PRESERVED)

print("\nRESTORATION COMPLETE")
print("All 40 completed baseline/Wanda evaluation files are verified.")
print("No model was loaded and no experiments were rerun.")


# %% MAGNITUDE PRUNING — 20%, Qwen2.5-0.5B
# No calibration data or seed is needed.

from pathlib import Path
import gc
import hashlib
import importlib.util
import json
import time

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
RUN_ID = "magnitude_s20"
SPARSITY = 0.20

RUN_DIR = PROJECT_ROOT / "results/qwen2_5_0_5b" / RUN_ID
MASK_DIR = PROJECT_ROOT / "data/pruning_masks"
report_path = RUN_DIR / "pruning_report.json"
mask_path = MASK_DIR / f"qwen2_5_0_5b_{RUN_ID}.npz"

assert torch.cuda.is_available(), "Enable the GPU before continuing."
assert not report_path.exists(), "This run already has a pruning report."
assert not mask_path.exists(), "This run already has a saved mask."

# Load the previously validated scoring and masking implementation.
core_path = PROJECT_ROOT / "scripts/pruning_core.py"
assert core_path.is_file()
module_spec = importlib.util.spec_from_file_location(
    "magnitude_pruning_core", core_path
)
core = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(core)
pruning_mask = core.pruning_mask

MODEL_ID = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"

model_record = json.loads(
    (PROJECT_ROOT / "configs/qwen2_5_0_5b_revision.json")
    .read_text(encoding="utf-8")
)
assert model_record["model_id"] == MODEL_ID
assert model_record["revision"] == REVISION

# Release any previous model references.
for variable_name in [
    "model", "loaded_model", "blocks", "block", "layer",
    "module", "modules", "current_modules", "current_weight",
    "weight", "eligible", "eligible_layers", "projection", "projections",
    "statistics", "stats", "inps", "outs", "shared_kwargs",
    "outputs", "output", "forward_output", "warmup",
]:
    globals().pop(variable_name, None)

gc.collect()
torch.cuda.empty_cache()

print("GPU:", torch.cuda.get_device_name(0))
print("Loading the original dense Qwen2.5-0.5B...", flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    cache_dir=str(PROJECT_ROOT / "model_cache"),
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    cache_dir=str(PROJECT_ROOT / "model_cache"),
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
)
model.eval()
model.requires_grad_(False)

assert sum(p.numel() for p in model.parameters()) == 494032768
assert next(model.parameters()).device == torch.device("cuda:0")
assert next(model.parameters()).dtype == torch.float16

TARGETS = {
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
}
eligible = {
    name: module
    for name, module in model.named_modules()
    if isinstance(module, nn.Linear)
    and name.startswith("model.layers.")
    and name.rsplit(".", 1)[-1] in TARGETS
}
assert len(eligible) == 168

eligible_count = sum(module.weight.numel() for module in eligible.values())
assert eligible_count == 357826560

initial_zeros = 0
for name, module in eligible.items():
    zeros = int((module.weight == 0).sum().item())
    assert zeros / module.weight.numel() < 0.001, (
        f"Unexpected existing sparsity: {name}"
    )
    initial_zeros += zeros

# Match Wanda's layer scope and number of selected weights.
wanda_report = json.loads(
    (
        PROJECT_ROOT / "results/qwen2_5_0_5b"
        / "wanda_s20_seed42/pruning_report.json"
    ).read_text(encoding="utf-8")
)
wanda_layers = {item["name"]: item for item in wanda_report["layers"]}
assert set(eligible) == set(wanda_layers)

for name, module in eligible.items():
    expected_selected = (
        module.out_features * int(module.in_features * SPARSITY)
    )
    assert list(module.weight.shape) == wanda_layers[name]["shape"]
    assert expected_selected == wanda_layers[name]["selected_count"]

RUN_DIR.mkdir(parents=True, exist_ok=True)
MASK_DIR.mkdir(parents=True, exist_ok=True)

script_path = PROJECT_ROOT / "scripts" / f"{RUN_ID}_cell.py"
script_path.write_text(
    get_ipython().history_manager.input_hist_raw[-1],
    encoding="utf-8",
)

packed_masks = {}
layer_reports = []

torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats(0)
started = time.perf_counter()

print("Applying row-wise magnitude pruning...", flush=True)

with torch.inference_mode():
    for index, (name, module) in enumerate(eligible.items(), start=1):
        # Without activation information, the score is |weight|.
        mask = pruning_mask(
            module.weight,
            SPARSITY,
            activation_scale=None,
        )

        expected_per_row = int(module.in_features * SPARSITY)
        assert torch.all(mask.sum(dim=1) == expected_per_row)
        selected_count = int(mask.sum().item())
        assert selected_count == wanda_layers[name]["selected_count"]

        packed_masks[name] = np.packbits(
            mask.cpu().numpy().reshape(-1),
            bitorder="little",
        )
        module.weight.masked_fill_(mask, 0)

        layer_reports.append({
            "name": name,
            "shape": list(module.weight.shape),
            "weights": module.weight.numel(),
            "selected_count": selected_count,
            "actual_zero_count": int((module.weight == 0).sum().item()),
        })
        del mask

        if index % 42 == 0:
            print(f"  {index}/168 linear layers pruned", flush=True)

torch.cuda.synchronize()
pruning_seconds = time.perf_counter() - started
peak_allocated = torch.cuda.max_memory_allocated(0) / 1024**3

np.savez_compressed(mask_path, **packed_masks)
with np.load(mask_path, allow_pickle=False) as saved:
    assert set(saved.files) == set(packed_masks)
    for name, packed in packed_masks.items():
        assert np.array_equal(saved[name], packed)

selected_total = sum(item["selected_count"] for item in layer_reports)
zero_total = sum(item["actual_zero_count"] for item in layer_reports)

report = {
    "status": "completed",
    "run_id": RUN_ID,
    "model": model_record,
    "method": "row-wise magnitude pruning",
    "score": "absolute weight magnitude",
    "requested_eligible_sparsity": SPARSITY,
    "selected_mask_fraction": selected_total / eligible_count,
    "actual_eligible_zero_fraction": zero_total / eligible_count,
    "initial_eligible_zero_count": initial_zeros,
    "eligible_weights": eligible_count,
    "calibration_seed": None,
    "calibration_sha256": None,
    "calibration_sequences": 0,
    "pruning_seconds": pruning_seconds,
    "pruning_peak_allocated_GiB": peak_allocated,
    "mask_path": str(mask_path),
    "mask_sha256": hashlib.sha256(mask_path.read_bytes()).hexdigest(),
    "mask_bitorder": "little",
    "implementation_sha256": hashlib.sha256(core_path.read_bytes()).hexdigest(),
    "matched_wanda_scope_and_per_row_counts": True,
    "layers": layer_reports,
}

temporary = report_path.with_suffix(".json.tmp")
temporary.write_text(
    json.dumps(report, indent=2, allow_nan=False),
    encoding="utf-8",
)
temporary.replace(report_path)

model._compression_run_id = RUN_ID

del eligible, module, packed_masks
gc.collect()
torch.cuda.empty_cache()

print("\nMAGNITUDE 20% PRUNING COMPLETE")
print("Run:", RUN_ID)
print(f"Selected mask fraction: {selected_total / eligible_count:.6%}")
print(f"Actual eligible-weight sparsity: {zero_total / eligible_count:.6%}")
print(f"Pruning time: {pruning_seconds:.2f} seconds")
print(f"Peak allocated GPU memory: {peak_allocated:.3f} GiB")
print("Masks saved:", mask_path)
print("Report saved:", report_path)
print("Keep this model loaded for evaluation.")


# %% EVALUATION — Magnitude pruning 20%, Qwen2.5-0.5B

from pathlib import Path
import json

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
EXPECTED_RUN = "magnitude_s20"

source_path = (
    PROJECT_ROOT / "scripts/wanda_s50_seed42_evaluation_cell.py"
)
target_path = (
    PROJECT_ROOT / "scripts" / f"{EXPECTED_RUN}_evaluation_cell.py"
)
pruning_report_path = (
    PROJECT_ROOT / "results/qwen2_5_0_5b"
    / EXPECTED_RUN / "pruning_report.json"
)

assert "model" in globals() and "tokenizer" in globals()
assert getattr(model, "_compression_run_id", None) == EXPECTED_RUN, (
    "The loaded model is not magnitude-pruned at 20%."
)
assert source_path.is_file(), f"Missing evaluator: {source_path}"
assert pruning_report_path.is_file(), (
    f"Missing pruning report: {pruning_report_path}"
)

pruning_report = json.loads(
    pruning_report_path.read_text(encoding="utf-8")
)
assert pruning_report["status"] == "completed"
assert pruning_report["run_id"] == EXPECTED_RUN
assert pruning_report["method"] == "row-wise magnitude pruning"
assert pruning_report["requested_eligible_sparsity"] == 0.20
assert pruning_report["calibration_seed"] is None
assert pruning_report["calibration_sha256"] is None
assert pruning_report["matched_wanda_scope_and_per_row_counts"] is True

# Reuse exactly the same evaluation and scoring functions.
source = source_path.read_text(encoding="utf-8")

assert source.count('RUN_ID = "wanda_s50_seed42"') == 1
assert source.count('assert report["calibration_seed"] == 42') == 1
assert source.count(
    'assert report["requested_eligible_sparsity"] == 0.50'
) == 1
assert "input_hist_raw" not in source, (
    "Unexpected notebook-history saving block in the evaluator."
)

source = source.replace(
    'RUN_ID = "wanda_s50_seed42"',
    'RUN_ID = "magnitude_s20"',
)
source = source.replace(
    'assert report["calibration_seed"] == 42',
    'assert report["calibration_seed"] is None\n'
    'assert report["calibration_sha256"] is None\n'
    'assert report["method"] == "row-wise magnitude pruning"',
)
source = source.replace(
    'assert report["requested_eligible_sparsity"] == 0.50',
    'assert report["requested_eligible_sparsity"] == 0.20',
)
source = source.replace(
    "# EVALUATION — Wanda 50%, seed 42 on all four benchmarks",
    "# EVALUATION — Magnitude 20% on all four benchmarks",
)
source = source.replace(
    "WANDA 50%, SEED 42 — ALL FOUR BENCHMARKS COMPLETE",
    "MAGNITUDE 20% — ALL FOUR BENCHMARKS COMPLETE",
)

compiled_script = compile(source, str(target_path), "exec")
target_path.write_text(source, encoding="utf-8")

print("Verified loaded run:", EXPECTED_RUN)
print("Evaluation script saved:", target_path)
print("Starting all four benchmarks...", flush=True)

exec(compiled_script, globals())


# %% NEW EXPERIMENT — Magnitude pruning 30%, Qwen2.5-0.5B

from pathlib import Path
import json

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
NEXT_RUN = "magnitude_s30"

source_path = PROJECT_ROOT / "scripts/magnitude_s20_cell.py"
target_path = PROJECT_ROOT / "scripts" / f"{NEXT_RUN}_cell.py"

next_report_path = (
    PROJECT_ROOT / "results/qwen2_5_0_5b"
    / NEXT_RUN / "pruning_report.json"
)
next_mask_path = (
    PROJECT_ROOT / "data/pruning_masks"
    / f"qwen2_5_0_5b_{NEXT_RUN}.npz"
)

assert source_path.is_file(), f"Missing implementation: {source_path}"
assert not next_report_path.exists(), (
    "Magnitude 30% already has a pruning report."
)
assert not next_mask_path.exists(), (
    "Magnitude 30% already has a saved mask."
)

source = source_path.read_text(encoding="utf-8")

assert source.count('RUN_ID = "magnitude_s20"') == 1
assert source.count("SPARSITY = 0.20") == 1
assert source.count("wanda_s20_seed42/pruning_report.json") == 1

# Remove notebook-history saving so the adapted implementation
# itself is saved, rather than this wrapper cell.
history_block = '''script_path.write_text(
    get_ipython().history_manager.input_hist_raw[-1],
    encoding="utf-8",
)
'''
assert source.count(history_block) == 1, (
    "Saved implementation differs from the expected version. "
    "No model weights have been changed."
)
source = source.replace(history_block, "")

# Change sparsity and the matching Wanda reference.
source = source.replace("magnitude_s20", NEXT_RUN)
source = source.replace("SPARSITY = 0.20", "SPARSITY = 0.30")
source = source.replace(
    "wanda_s20_seed42/pruning_report.json",
    "wanda_s30_seed42/pruning_report.json",
)
source = source.replace("20%", "30%")

compiled_script = compile(source, str(target_path), "exec")
target_path.write_text(source, encoding="utf-8")

print("Starting magnitude 30% from original dense weights...", flush=True)

# This script reloads the model, verifies dense weights,
# and applies row-wise magnitude pruning.
exec(compiled_script, globals())

assert model._compression_run_id == "magnitude_s30"

finished = json.loads(
    (
        PROJECT_ROOT / "results/qwen2_5_0_5b"
        / "magnitude_s30/pruning_report.json"
    ).read_text(encoding="utf-8")
)
assert finished["status"] == "completed"
assert finished["requested_eligible_sparsity"] == 0.30
assert finished["calibration_seed"] is None
assert finished["matched_wanda_scope_and_per_row_counts"] is True

print("\nMAGNITUDE 30% READY FOR EVALUATION")
print("Keep this model loaded.")


# %% BACKUP — 44 evaluations complete; magnitude 30% evaluation pending

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import zipfile

from IPython.display import display, FileLink

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
assert PROJECT_ROOT.is_dir(), "Project folder not found."

benchmarks = [
    "wikitext2_test",
    "arc_easy_test",
    "arc_challenge_test",
    "hellaswag_validation_2000",
]
completed_runs = ["fp16"] + [
    f"wanda_s{sparsity}_seed{seed}"
    for sparsity in [20, 30, 50]
    for seed in [42, 43, 44]
] + ["magnitude_s20"]

# Verify all 44 completed result files.
for run_id in completed_runs:
    for benchmark in benchmarks:
        path = (
            PROJECT_ROOT / "results/qwen2_5_0_5b"
            / f"fp16_{benchmark}.json"
            if run_id == "fp16"
            else PROJECT_ROOT / "results/qwen2_5_0_5b"
            / run_id / f"{benchmark}.json"
        )
        assert path.is_file(), f"Missing completed result: {path}"
        result = json.loads(path.read_text(encoding="utf-8"))
        assert result["run_spec"]["method"] == run_id
        assert "summary" in result

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

# Verify the saved magnitude-30% state needed after restarting.
report_path = (
    PROJECT_ROOT / "results/qwen2_5_0_5b"
    / "magnitude_s30/pruning_report.json"
)
mask_path = (
    PROJECT_ROOT / "data/pruning_masks"
    / "qwen2_5_0_5b_magnitude_s30.npz"
)
assert report_path.is_file(), f"Missing report: {report_path}"
assert mask_path.is_file(), f"Missing mask: {mask_path}"

report = json.loads(report_path.read_text(encoding="utf-8"))
assert report["status"] == "completed"
assert report["run_id"] == "magnitude_s30"
assert report["requested_eligible_sparsity"] == 0.30
assert sha256_file(mask_path) == report["mask_sha256"]

for relative in [
    "configs/qwen2_5_0_5b_revision.json",
    "scripts/pruning_core.py",
    "scripts/magnitude_s30_cell.py",
    "scripts/magnitude_s20_evaluation_cell.py",
]:
    assert (PROJECT_ROOT / relative).is_file(), f"Missing: {relative}"

# Save an explicit restart note inside the backup.
resume_path = PROJECT_ROOT / "configs/resume_checkpoint.json"
resume_path.write_text(
    json.dumps({
        "verified_completed_evaluations": 44,
        "completed_runs": completed_runs,
        "next_run": "magnitude_s30",
        "pruning_completed": True,
        "next_action": (
            "Restore backup, load pinned original dense model, "
            "apply saved magnitude_s30 mask, then evaluate all four benchmarks."
        ),
        "mask_relative_path": str(mask_path.relative_to(PROJECT_ROOT)),
        "mask_sha256": report["mask_sha256"],
        "model": report["model"],
    }, indent=2),
    encoding="utf-8",
)

# Include experiment evidence; exclude model caches.
folders = [
    "environment", "configs", "data",
    "results", "scripts", "logs", "figures",
]
files = sorted({
    path
    for folder in folders
    if (PROJECT_ROOT / folder).exists()
    for path in (PROJECT_ROOT / folder).rglob("*")
    if path.is_file()
})
assert files, "No files found to back up."

timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
zip_path = Path("/kaggle/working") / f"wanda_progress_{timestamp}.zip"

print("Verified: 44 completed benchmark evaluations.")
print("Verified: magnitude 30% pruning report and mask.")
print(f"Creating ZIP containing {len(files)} project files...", flush=True)

file_hashes = {}
with zipfile.ZipFile(
    zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
) as archive:
    for path in files:
        relative = path.relative_to(PROJECT_ROOT).as_posix()
        file_hashes[relative] = sha256_file(path)
        archive.write(path, arcname=relative)

    archive.writestr(
        "backup_file_hashes.json",
        json.dumps(file_hashes, indent=2),
    )

# Verify every archived project file against its original hash.
print("Verifying ZIP contents...", flush=True)
with zipfile.ZipFile(zip_path) as archive:
    assert len(archive.namelist()) == len(files) + 1
    for relative, expected_hash in file_hashes.items():
        digest = hashlib.sha256()
        with archive.open(relative) as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        assert digest.hexdigest() == expected_hash, (
            f"Backup verification failed: {relative}"
        )

print("\nBACKUP VERIFIED")
print(f"Project files: {len(files)}")
print(f"Size: {zip_path.stat().st_size / 1024**2:.2f} MiB")
print("Filename:", zip_path.name)
print("Next step after restart: restore magnitude 30% and evaluate.")
display(FileLink(str(zip_path)))


# %% RESTORE — Verify the backup with 44 evaluations and the magnitude 30% mask

from pathlib import Path
from contextlib import ExitStack
import hashlib
import json
import shutil
import tempfile
import zipfile

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
RESULTS_ROOT = PROJECT_ROOT / "results/qwen2_5_0_5b"
DATASET_NAME = "wanda-backup-magnitude30-pruned"
RUN_ID = "magnitude_s30"

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

mounts = [
    p for p in Path("/kaggle/input").rglob(DATASET_NAME)
    if p.is_dir()
]
assert len(mounts) == 1, (
    f"Expected one attached dataset named {DATASET_NAME}; found {mounts}. "
    "Attach the dataset to this notebook and rerun this cell."
)
mount = mounts[0]

with ExitStack() as stack:
    # Kaggle can expose the upload as a folder or as the original ZIP.
    manifests = list(mount.rglob("backup_file_hashes.json"))
    if manifests:
        assert len(manifests) == 1, f"Multiple backup manifests: {manifests}"
        manifest_path = manifests[0]
        hashes = read_json(manifest_path)
        source_root = manifest_path.parent

        def open_source(relative):
            return (source_root / relative).open("rb")
    else:
        archives = list(mount.rglob("*.zip"))
        assert len(archives) == 1, f"Expected one backup ZIP; found {archives}"
        archive = stack.enter_context(zipfile.ZipFile(archives[0]))
        names = [
            n for n in archive.namelist()
            if Path(n).name == "backup_file_hashes.json"
        ]
        assert len(names) == 1, "Missing or ambiguous backup hash manifest."
        prefix = names[0][:-len("backup_file_hashes.json")]
        hashes = json.loads(archive.read(names[0]))

        def open_source(relative):
            return archive.open(prefix + relative)

    assert "configs/resume_checkpoint.json" in hashes
    restored = 0
    for relative, expected in hashes.items():
        rel = Path(relative)
        assert not rel.is_absolute() and ".." not in rel.parts
        dest = PROJECT_ROOT / rel

        if dest.exists():
            assert dest.is_file() and file_hash(dest) == expected, (
                f"Working copy differs from the backup: {relative}. "
                "Stopped to preserve the existing copy."
            )
            continue

        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
            tmp = Path(out.name)
        try:
            with open_source(relative) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out)
            assert file_hash(tmp) == expected, f"Hash mismatch: {relative}"
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
        restored += 1

checkpoint = read_json(PROJECT_ROOT / "configs/resume_checkpoint.json")
assert checkpoint["next_run"] == RUN_ID and checkpoint["pruning_completed"]

benchmarks = [
    "wikitext2_test", "arc_easy_test",
    "arc_challenge_test", "hellaswag_validation_2000",
]
completed_runs = ["fp16", "magnitude_s20"] + [
    f"wanda_s{s}_seed{k}" for s in (20, 30, 50) for k in (42, 43, 44)
]
for run in completed_runs:
    for benchmark in benchmarks:
        path = (
            RESULTS_ROOT / f"fp16_{benchmark}.json" if run == "fp16"
            else RESULTS_ROOT / run / f"{benchmark}.json"
        )
        result = read_json(path)
        assert result["run_spec"]["method"] == run and "summary" in result

report = read_json(RESULTS_ROOT / RUN_ID / "pruning_report.json")
mask_path = PROJECT_ROOT / checkpoint["mask_relative_path"]
assert file_hash(mask_path) == report["mask_sha256"] == checkpoint["mask_sha256"]
assert report["run_id"] == RUN_ID and report["status"] == "completed"
assert report["requested_eligible_sparsity"] == 0.30

print(f"Backup verified: {len(hashes)} project files, {restored} copied.")
print("44/44 previous benchmark results verified.")
print("Magnitude 30% mask verified. Ready for Cell 2.")


# %% CELL 1 — Resume the interrupted restore from the extracted Kaggle dataset

from pathlib import Path
import hashlib
import json
import shutil
import tempfile

SOURCE = Path("/kaggle/input/datasets/omaritani10/wanda-backup-magnitude30-pruned")
PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
RESULTS_ROOT = PROJECT_ROOT / "results/qwen2_5_0_5b"
RUN_ID = "magnitude_s30"

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

hashes = read_json(SOURCE / "backup_file_hashes.json")
restored = retained = skipped = 0

for relative, expected_hash in hashes.items():
    rel = Path(relative)
    assert not rel.is_absolute() and ".." not in rel.parts

    if "__pycache__" in rel.parts or rel.suffix == ".pyc":
        skipped += 1
        continue

    src = SOURCE / rel
    dest = PROJECT_ROOT / rel

    # Reuse files copied successfully by the interrupted cell.
    if dest.exists():
        assert dest.is_file() and file_hash(dest) == expected_hash, (
            f"Existing working file differs from the backup: {relative}"
        )
        retained += 1
        continue

    assert src.is_file(), f"Missing non-cache backup file: {relative}"
    dest.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
        tmp = Path(out.name)
    try:
        with src.open("rb") as inp, tmp.open("wb") as out:
            shutil.copyfileobj(inp, out)
        assert file_hash(tmp) == expected_hash, f"Hash mismatch: {relative}"
        tmp.replace(dest)
        restored += 1
    finally:
        tmp.unlink(missing_ok=True)

# Verify the completed runs.
benchmarks = [
    "wikitext2_test", "arc_easy_test",
    "arc_challenge_test", "hellaswag_validation_2000",
]
runs = ["fp16", "magnitude_s20"] + [
    f"wanda_s{s}_seed{k}" for s in (20, 30, 50) for k in (42, 43, 44)
]

for run in runs:
    for benchmark in benchmarks:
        path = (
            RESULTS_ROOT / f"fp16_{benchmark}.json" if run == "fp16"
            else RESULTS_ROOT / run / f"{benchmark}.json"
        )
        result = read_json(path)
        assert result["run_spec"]["method"] == run and "summary" in result, path

# Set up the exact variables used by Cell 2.
checkpoint = read_json(PROJECT_ROOT / "configs/resume_checkpoint.json")
report = read_json(RESULTS_ROOT / RUN_ID / "pruning_report.json")
mask_path = PROJECT_ROOT / checkpoint["mask_relative_path"]

assert checkpoint["next_run"] == RUN_ID and checkpoint["pruning_completed"]
assert report["run_id"] == RUN_ID and report["status"] == "completed"
assert report["requested_eligible_sparsity"] == 0.30
assert file_hash(mask_path) == report["mask_sha256"] == checkpoint["mask_sha256"]
assert (PROJECT_ROOT / "scripts/magnitude_s20_evaluation_cell.py").is_file()

print(f"Verified {retained} previously restored files and restored {restored} more.")
print(f"Skipped {skipped} Python cache files.")
print("44/44 previous benchmark results verified.")
print("Magnitude 30% mask verified. Ready for Cell 2.")


# %% EVALUATION — Reload the dense model, apply the saved magnitude 30% mask and evaluate

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

assert torch.cuda.is_available(), "Enable the T4 GPU before running Cell 2."

record = report["model"]
assert record["model_id"] == "Qwen/Qwen2.5-0.5B"
assert record["revision"] == "060db6499f32faf8b98477b0a26969ef7d8b9987"
assert report["mask_bitorder"] == "little"

# Prepare the evaluator before loading the model. The backup may contain
# only the 20% evaluator because we stopped before evaluating 30%.
scripts = PROJECT_ROOT / "scripts"
template = (scripts / "magnitude_s20_evaluation_cell.py").read_text("utf-8")
old_run = 'RUN_ID = "magnitude_s20"'
old_check = 'assert report["requested_eligible_sparsity"] == 0.20'
assert template.count(old_run) == 1 and template.count(old_check) == 1
source = (
    template.replace(old_run, 'RUN_ID = "magnitude_s30"')
    .replace(old_check, 'assert report["requested_eligible_sparsity"] == 0.30')
    .replace("20%", "30%")
)
evaluator_path = scripts / "magnitude_s30_evaluation_cell.py"
evaluator_code = compile(source, str(evaluator_path), "exec")
evaluator_path.write_text(source, encoding="utf-8")

print("Loading the original Qwen2.5-0.5B weights...", flush=True)
load_options = {
    "revision": record["revision"],
    "cache_dir": str(PROJECT_ROOT / "model_cache"),
}
tokenizer = AutoTokenizer.from_pretrained(record["model_id"], **load_options)
model = AutoModelForCausalLM.from_pretrained(
    record["model_id"],
    **load_options,
    dtype=torch.float16,
    device_map={"": "cuda:0"},
    attn_implementation="sdpa",
)
model.eval()
model.requires_grad_(False)

layers = {item["name"]: item for item in report["layers"]}
assert len(layers) == 168
selected_total = 0
eligible_total = 0

with torch.inference_mode(), np.load(mask_path, allow_pickle=False) as masks:
    assert set(masks.files) == set(layers)
    for name, info in layers.items():
        weight = model.get_submodule(name).weight
        assert list(weight.shape) == info["shape"]
        packed = masks[name]
        assert packed.dtype == np.uint8
        assert packed.size == (weight.numel() + 7) // 8

        bits = np.unpackbits(packed, count=weight.numel(), bitorder="little")
        mask = torch.from_numpy(bits.reshape(info["shape"])).to(
            device=weight.device, dtype=torch.bool
        )
        selected = int(mask.sum().item())
        assert selected == info["selected_count"], name
        weight.masked_fill_(mask, 0)
        assert int((weight == 0).sum().item()) == info["actual_zero_count"], name
        selected_total += selected
        eligible_total += weight.numel()

assert eligible_total == report["eligible_weights"]
assert abs(selected_total / eligible_total - report["selected_mask_fraction"]) < 1e-12
model._compression_run_id = RUN_ID
del weight, mask, bits, packed

print(f"Saved mask applied and verified across {len(layers)} layers.")
print(f"Selected eligible weights: {selected_total / eligible_total:.6%}")
print("Starting magnitude 30% evaluation...", flush=True)
exec(evaluator_code, globals())


# %% MAGNITUDE PRUNING — 50%, Qwen2.5-0.5B

from pathlib import Path
import json

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
scripts_dir = PROJECT_ROOT / "scripts"
results_dir = PROJECT_ROOT / "results/qwen2_5_0_5b"

next_run = "magnitude_s50"
source_path = scripts_dir / "magnitude_s30_cell.py"
target_path = scripts_dir / f"{next_run}_cell.py"
next_report_path = results_dir / next_run / "pruning_report.json"
next_mask_path = (
    PROJECT_ROOT / "data/pruning_masks"
    / f"qwen2_5_0_5b_{next_run}.npz"
)

assert source_path.is_file(), f"Missing pruning script: {source_path}"
assert not next_report_path.exists(), f"Report already exists: {next_report_path}"
assert not next_mask_path.exists(), f"Mask already exists: {next_mask_path}"
assert (results_dir / "wanda_s50_seed42/pruning_report.json").is_file()

source = source_path.read_text(encoding="utf-8")
changes = [
    ('RUN_ID = "magnitude_s30"', 'RUN_ID = "magnitude_s50"'),
    ("SPARSITY = 0.30", "SPARSITY = 0.50"),
    (
        "wanda_s30_seed42/pruning_report.json",
        "wanda_s50_seed42/pruning_report.json",
    ),
]

for old, new in changes:
    assert source.count(old) == 1, f"Unexpected source script near: {old}"
    source = source.replace(old, new)

assert "input_hist_raw" not in source
source = source.replace("30%", "50%")
compiled_script = compile(source, str(target_path), "exec")
target_path.write_text(source, encoding="utf-8")

print("Starting magnitude 50% from the original dense weights...", flush=True)
exec(compiled_script, globals())

finished = json.loads(next_report_path.read_text(encoding="utf-8"))
assert model._compression_run_id == finished["run_id"] == "magnitude_s50"
assert finished["status"] == "completed"
assert finished["calibration_seed"] is None
assert finished["matched_wanda_scope_and_per_row_counts"] is True
assert finished["selected_mask_fraction"] == 0.50

print("\nMagnitude 50% is ready. Keep this model loaded for evaluation.")


# %% EVALUATION — Magnitude 50%, Qwen2.5-0.5B

from pathlib import Path
import json

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
expected_run = "magnitude_s50"
scripts_dir = PROJECT_ROOT / "scripts"
run_dir = PROJECT_ROOT / "results/qwen2_5_0_5b" / expected_run

assert "model" in globals() and "tokenizer" in globals(), (
    "The model and tokenizer must be loaded in this session."
)
assert getattr(model, "_compression_run_id", None) == expected_run, (
    "The loaded model does not match magnitude_s50."
)

pruning_report = json.loads(
    (run_dir / "pruning_report.json").read_text(encoding="utf-8")
)
assert pruning_report["run_id"] == expected_run
assert pruning_report["status"] == "completed"
assert pruning_report["method"] == "row-wise magnitude pruning"
assert pruning_report["requested_eligible_sparsity"] == 0.50
assert pruning_report["selected_mask_fraction"] == 0.50
assert pruning_report["actual_eligible_zero_fraction"] == 0.50
assert pruning_report["calibration_seed"] is None
assert pruning_report["matched_wanda_scope_and_per_row_counts"] is True

# Reuse the working 30% evaluator, changing only the run and sparsity.
template_path = scripts_dir / "magnitude_s30_evaluation_cell.py"
target_path = scripts_dir / f"{expected_run}_evaluation_cell.py"
source = template_path.read_text(encoding="utf-8")

for old, new in [
    ('RUN_ID = "magnitude_s30"', 'RUN_ID = "magnitude_s50"'),
    (
        'assert report["requested_eligible_sparsity"] == 0.30',
        'assert report["requested_eligible_sparsity"] == 0.50',
    ),
]:
    assert source.count(old) == 1, f"Unexpected evaluator contents near: {old}"
    source = source.replace(old, new)

source = source.replace("30%", "50%")
code = compile(source, str(target_path), "exec")
target_path.write_text(source, encoding="utf-8")

print("Verified loaded model:", expected_run)
print("Starting all four benchmarks...", flush=True)
exec(code, globals())


# %% ANALYSIS — Direct comparison of Wanda and magnitude on Qwen2.5-0.5B

from pathlib import Path
import json
import math
import numpy as np
import pandas as pd

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
RESULTS = PROJECT_ROOT / "results/qwen2_5_0_5b"
OUT = RESULTS / "summaries"
OUT.mkdir(parents=True, exist_ok=True)

TASKS = {
    "ARC-Easy": "arc_easy_test",
    "ARC-Challenge": "arc_challenge_test",
    "HellaSwag": "hellaswag_validation_2000",
}
SEEDS = [42, 43, 44]
DRAWS = 10_000
rng = np.random.default_rng(2026)

def load_result(run, dataset):
    path = (
        RESULTS / f"fp16_{dataset}.json"
        if run == "fp16"
        else RESULTS / run / f"{dataset}.json"
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["run_spec"]["method"] == run, path
    assert data["run_spec"]["dataset"] == dataset, path
    return data

def check_protocol(reference, other):
    for key in ["model", "dataset_sha256", "protocol"]:
        assert reference["run_spec"][key] == other["run_spec"][key], key

def row_keys(result):
    return [
        (r["row_index"], r["source_id"], r["gold_index"])
        for r in result["records"]
    ]

def correctness(result, flag, metric):
    values = np.array([r[flag] for r in result["records"]], dtype=np.int8)
    assert len(values) == result["summary"]["examples"]
    assert np.isclose(values.mean(), result["summary"][metric])
    return values

accuracy_rows = []
ppl_rows = []

for sparsity in [20, 30, 50]:
    mag_run = f"magnitude_s{sparsity}"
    wanda_runs = [f"wanda_s{sparsity}_seed{s}" for s in SEEDS]

    # Verify that all perplexities use the same scoring windows and token counts.
    dataset = "wikitext2_test"
    dense = load_result("fp16", dataset)
    mag = load_result(mag_run, dataset)
    wanda = [load_result(run, dataset) for run in wanda_runs]

    def window_keys(result):
        return [(w["begin"], w["end"], w["scored_tokens"])
                for w in result["windows"]]

    for result in [dense, mag, *wanda]:
        check_protocol(dense, result)
        assert window_keys(result) == window_keys(dense)
        windows = result["windows"]
        tokens = sum(w["scored_tokens"] for w in windows)
        assert tokens == result["summary"]["scored_tokens"] == 299077
        mean_loss = sum(w["nll_sum"] for w in windows) / tokens
        assert math.isclose(
            math.exp(mean_loss), result["summary"]["perplexity"], rel_tol=1e-8
        )

    wanda_ppl = [r["summary"]["perplexity"] for r in wanda]
    ppl_rows.append({
        "sparsity_percent": sparsity,
        "dense_ppl": dense["summary"]["perplexity"],
        "magnitude_ppl": mag["summary"]["perplexity"],
        "wanda_mean_ppl": np.mean(wanda_ppl),
        "wanda_seed_sample_sd": np.std(wanda_ppl, ddof=1),
        "magnitude_to_wanda_ppl_ratio":
            mag["summary"]["perplexity"] / np.mean(wanda_ppl),
    })

    for task, dataset in TASKS.items():
        dense = load_result("fp16", dataset)
        mag = load_result(mag_run, dataset)
        wanda = [load_result(run, dataset) for run in wanda_runs]
        keys = row_keys(dense)

        for result in [mag, *wanda]:
            check_protocol(dense, result)
            assert row_keys(result) == keys, f"Question mismatch: {task}"

        for metric, flag in [
            ("accuracy", "raw_correct"),
            ("accuracy_char_normalized", "normalized_correct"),
        ]:
            dense_correct = correctness(dense, flag, metric)
            mag_correct = correctness(mag, flag, metric)
            wanda_correct = np.stack([
                correctness(r, flag, metric) for r in wanda
            ])

            # Integer units of one-third avoid rounding per-question differences.
            # +3 means all Wanda seeds got it right and magnitude got it wrong.
            thirds = wanda_correct.sum(axis=0) - 3 * mag_correct
            values, counts = np.unique(thirds, return_counts=True)
            n = len(thirds)

            # Resample the observed paired differences with replacement.
            draws = rng.multinomial(n, counts / n, size=DRAWS)
            bootstrap_pp = (draws @ values) * (100.0 / (3 * n))
            lo, hi = np.quantile(bootstrap_pp, [0.025, 0.975])

            accuracy_rows.append({
                "sparsity_percent": sparsity,
                "task": task,
                "metric": metric,
                "examples": n,
                "dense_accuracy_pct": 100 * dense_correct.mean(),
                "magnitude_accuracy_pct": 100 * mag_correct.mean(),
                "wanda_mean_accuracy_pct": 100 * wanda_correct.mean(),
                "wanda_minus_magnitude_pp": 100 * thirds.mean() / 3,
                "ci95_lower_pp": lo,
                "ci95_upper_pp": hi,
            })

accuracy_table = pd.DataFrame(accuracy_rows)
ppl_table = pd.DataFrame(ppl_rows)
accuracy_table.to_csv(OUT / "wanda_vs_magnitude_paired_accuracy.csv", index=False)
ppl_table.to_csv(OUT / "wanda_vs_magnitude_perplexity.csv", index=False)

print("WIKITEXT-2 PERPLEXITY")
print(ppl_table.round(4).to_string(index=False))

print("\nPAIRED ACCURACY — positive differences favor Wanda")
print(accuracy_table[[
    "sparsity_percent", "task", "metric", "wanda_minus_magnitude_pp",
    "ci95_lower_pp", "ci95_upper_pp",
]].round(3).to_string(index=False))

print("\nIntervals are example-level, conditional on seeds 42/43/44,")
print("and unadjusted for multiple comparisons.")
print("Saved both comparison tables to:", OUT)


# %% BACKUP — Qwen2.5-0.5B dense, Wanda, and magnitude evaluations complete

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import zipfile
from IPython.display import display, FileLink

root = Path("/kaggle/working/wanda_qwen_final")
results = root / "results/qwen2_5_0_5b"

runs = (
    ["fp16"]
    + [f"wanda_s{s}_seed{k}" for s in (20, 30, 50) for k in (42, 43, 44)]
    + [f"magnitude_s{s}" for s in (20, 30, 50)]
)
benchmarks = (
    "wikitext2_test", "arc_easy_test",
    "arc_challenge_test", "hellaswag_validation_2000",
)

verified = 0
for run in runs:
    for task in benchmarks:
        path = (
            results / f"fp16_{task}.json" if run == "fp16"
            else results / run / f"{task}.json"
        )
        result = json.loads(path.read_text(encoding="utf-8"))
        assert result["run_spec"]["method"] == run, path
        assert result["run_spec"]["dataset"] == task, path
        assert result["summary"], path
        verified += 1

assert verified == 52
for filename in (
    "wanda_vs_magnitude_paired_accuracy.csv",
    "wanda_vs_magnitude_perplexity.csv",
):
    path = results / "summaries" / filename
    assert path.is_file() and path.stat().st_size > 0, path

checkpoint = {
    "model": "Qwen/Qwen2.5-0.5B",
    "verified_completed_evaluations": verified,
    "completed_runs": runs,
    "next_action": "Validate GPTQ 4-bit compatibility on the Kaggle T4.",
}
(root / "configs/resume_checkpoint.json").write_text(
    json.dumps(checkpoint, indent=2), encoding="utf-8"
)

folders = ("environment", "configs", "data", "results", "scripts", "logs", "figures")
files = sorted(
    p for folder in folders for p in (root / folder).rglob("*")
    if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
)

stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
destination = Path("/kaggle/working") / f"wanda_progress_{stamp}.zip"
temporary = destination.with_suffix(".zip.tmp")
hashes = {}

print(f"Verified {verified} evaluations. Archiving {len(files)} files...", flush=True)
try:
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for path in files:
            name = path.relative_to(root).as_posix()
            with path.open("rb") as handle:
                hashes[name] = hashlib.file_digest(handle, "sha256").hexdigest()
            z.write(path, name)
        z.writestr("backup_file_hashes.json", json.dumps(hashes, indent=2))

    with zipfile.ZipFile(temporary) as z:
        manifest = json.loads(z.read("backup_file_hashes.json"))
        assert manifest == hashes
        for name, expected in manifest.items():
            with z.open(name) as handle:
                assert hashlib.file_digest(handle, "sha256").hexdigest() == expected, name

    temporary.replace(destination)
finally:
    temporary.unlink(missing_ok=True)

print("BACKUP VERIFIED — 52 evaluations and both comparison tables")
print(f"{destination.name} ({destination.stat().st_size / 1024**2:.1f} MiB)")
display(FileLink(str(destination)))


# %% GPTQ STEP 1 — Check the Kaggle environment and published package files

from pathlib import Path
from importlib import metadata
from urllib.request import Request, urlopen
import json
import platform
import shutil
import sys

import torch
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename, InvalidWheelFilename

PROJECT_ROOT = Path("/kaggle/working/wanda_qwen_final")
report_path = PROJECT_ROOT / "environment/gptq_preflight.json"
report_path.parent.mkdir(parents=True, exist_ok=True)

def installed_version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None

def fetch_json(url):
    request = Request(url, headers={"User-Agent": "qwen-kaggle-preflight"})
    with urlopen(request, timeout=20) as response:
        return json.load(response)

supported_tags = set(sys_tags())

def matching_wheels(names):
    matches = []
    for name in names:
        if not name.endswith(".whl"):
            continue
        try:
            _, _, _, wheel_tags = parse_wheel_filename(name)
        except InvalidWheelFilename:
            continue
        if supported_tags.intersection(wheel_tags):
            matches.append(name)
    return sorted(matches)

report = {
    "python": sys.version.split()[0],
    "architecture": platform.machine(),
    "packages": {
        name: installed_version(name)
        for name in ["torch", "transformers", "accelerate", "gptqmodel", "optimum"]
    },
    "torch_cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "compute_capability": (
        list(torch.cuda.get_device_capability(0))
        if torch.cuda.is_available() else None
    ),
    "nvcc_path": shutil.which("nvcc"),
    "free_disk_GiB": round(shutil.disk_usage(PROJECT_ROOT).free / 1024**3, 2),
}

# PyPI and GitHub may distribute different files for the same release.
try:
    pypi = fetch_json("https://pypi.org/pypi/gptqmodel/json")
    info = pypi["info"]
    names = [item["filename"] for item in pypi["urls"]]
    report["pypi"] = {
        "release": info["version"],
        "requires_python": info.get("requires_python"),
        "declared_torch_or_transformers_requirements": [
            req for req in (info.get("requires_dist") or [])
            if req.lower().startswith(("torch", "transformers"))
        ],
        "matching_python_platform_wheels": matching_wheels(names),
        "source_archive_available": any(
            item["packagetype"] == "sdist" for item in pypi["urls"]
        ),
    }
except Exception as exc:
    report["pypi_lookup_error"] = f"{type(exc).__name__}: {exc}"

try:
    release = fetch_json(
        "https://api.github.com/repos/ModelCloud/GPTQModel/releases/latest"
    )
    names = [asset["name"] for asset in release.get("assets", [])]
    report["github"] = {
        "release": release["tag_name"],
        "matching_python_platform_wheels": matching_wheels(names),
    }
except Exception as exc:
    report["github_lookup_error"] = f"{type(exc).__name__}: {exc}"

report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
print("\nReport saved:", report_path)


# %% GPTQ PILOT — One original Qwen layer on the T4, using existing PyTorch

from pathlib import Path
import gc
import json
import math

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

ROOT = Path("/kaggle/working/wanda_qwen_final")
assert torch.cuda.is_available(), "Enable the T4 GPU before running this cell."

@torch.inference_mode()
def run_gptq_layer_pilot():
    device = torch.device("cuda:0")
    model_info = json.loads(
        (ROOT / "configs/qwen2_5_0_5b_revision.json").read_text()
    )
    samples = json.loads(
        (ROOT / "data/calibration/c4_seed_42.json").read_text()
    )

    # Load the pinned dense checkpoint on CPU. Only the pilot tensors use GPU.
    dense = AutoModelForCausalLM.from_pretrained(
        model_info["model_id"],
        revision=model_info["revision"],
        cache_dir=str(ROOT / "model_cache"),
        local_files_only=True,
        dtype=torch.float16,
        device_map={"": "cpu"},
        attn_implementation="sdpa",
    ).eval()

    # For block 0, q_proj receives the normalized token embeddings.
    ids = torch.tensor([row["input_ids"][:256] for row in samples[:3]])
    block = dense.model.layers[0]
    x = block.input_layernorm(dense.model.embed_tokens(ids)).to(
        device=device, dtype=torch.float32
    )
    weight = block.self_attn.q_proj.weight.to(device=device, dtype=torch.float32)
    del block, dense
    gc.collect()

    calibration = x[:2].reshape(-1, x.shape[-1])
    held_out = x[2]
    rows, cols = weight.shape
    group_size = 128
    assert cols % group_size == 0 and cols % 2 == 0

    # One fixed asymmetric 4-bit grid per output row and group of 128 inputs.
    # Include zero in each grid. Use identical grids for the rounding control.
    groups = weight.reshape(rows, -1, group_size)
    lower = groups.amin(dim=2).clamp(max=0)
    upper = groups.amax(dim=2).clamp(min=0)
    scale = ((upper - lower) / 15).clamp_min(1e-12)
    zero = (-lower / scale).round().clamp(0, 15)

    # Estimate the input Hessian and damp its diagonal before factorization.
    hessian = (2.0 / len(calibration)) * (calibration.T @ calibration)
    damping = 0.01 * hessian.diagonal().mean()
    hessian.diagonal().add_(damping)
    chol = torch.linalg.cholesky(hessian)
    inverse = torch.cholesky_inverse(chol)
    factor = torch.linalg.cholesky(inverse, upper=True)

    # GPTQ column updates. Process 128 columns at a time and propagate the
    # accumulated error to all remaining columns after each block.
    work = weight.clone()
    codes = torch.empty((rows, cols), device=device, dtype=torch.uint8)
    for start in range(0, cols, group_size):
        end = start + group_size
        group = start // group_size
        local = work[:, start:end].clone()
        errors = torch.empty_like(local)
        s, z = scale[:, group], zero[:, group]

        for j in range(group_size):
            col = start + j
            current = local[:, j]
            code = (current / s + z).round().clamp(0, 15)
            quantized = (code - z) * s
            codes[:, col] = code.to(torch.uint8)
            error = (current - quantized) / factor[col, col]
            errors[:, j] = error
            if j + 1 < group_size:
                local[:, j + 1:] -= error[:, None] * factor[col, col + 1:end]

        if end < cols:
            work[:, end:] -= errors @ factor[start:end, end:]

    # Store two 4-bit codes in each byte and verify the round trip.
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    decoded = torch.empty_like(codes)
    decoded[:, 0::2] = packed & 15
    decoded[:, 1::2] = packed >> 4
    assert torch.equal(decoded, codes)
    assert packed.numel() * 2 == weight.numel()

    def reconstruct(integer_codes):
        grouped = integer_codes.reshape(rows, -1, group_size).float()
        return ((grouped - zero[..., None]) * scale[..., None]).reshape_as(weight)

    gptq_weight = reconstruct(decoded)
    rounding_codes = (groups / scale[..., None] + zero[..., None]).round().clamp(0, 15)
    rounding_weight = reconstruct(rounding_codes)

    # Compare layer outputs on a different document from the two used above.
    reference = F.linear(held_out, weight)
    def relative_output_error(candidate):
        difference = F.linear(held_out, candidate) - reference
        return (difference.norm() / reference.norm()).item()

    gptq_error = relative_output_error(gptq_weight)
    rounding_error = relative_output_error(rounding_weight)
    assert math.isfinite(gptq_error) and math.isfinite(rounding_error)

    return {
        "status": "pilot_passed",
        "model": model_info,
        "layer": "model.layers.0.self_attn.q_proj",
        "shape": [rows, cols],
        "gpu": torch.cuda.get_device_name(0),
        "bits": 4,
        "group_size": group_size,
        "damping_fraction": 0.01,
        "calibration_tokens": len(calibration),
        "held_out_tokens": len(held_out),
        "packed_code_bytes_excluding_scales_and_zeros": packed.numel(),
        "packing_round_trip_exact": True,
        "gptq_relative_output_error": gptq_error,
        "round_to_nearest_relative_output_error": rounding_error,
    }

pilot_report = run_gptq_layer_pilot()
pilot_path = ROOT / "results/gptq_4bit_layer_pilot.json"
pilot_path.parent.mkdir(parents=True, exist_ok=True)
pilot_path.write_text(json.dumps(pilot_report, indent=2), encoding="utf-8")
print(json.dumps(pilot_report, indent=2))
print("Saved:", pilot_path)


# %% FULL GPTQ — Qwen2.5-0.5B, 4-bit, calibration seed 42

from pathlib import Path
import gc
import hashlib
import importlib.util
import json
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/kaggle/working/wanda_qwen_final")
RUN_ID = "gptq_w4_seed42"
RUN = ROOT / "results/qwen2_5_0_5b" / RUN_ID
PACK = ROOT / "data/quantized" / RUN_ID
RUN.mkdir(parents=True, exist_ok=True)
PACK.mkdir(parents=True, exist_ok=True)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def save_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)

assert torch.cuda.is_available(), "Enable the GPU before running this cell."
assert not (RUN / "quantization_report.json").exists(), (
    "This configuration already has a final report. Use its packed blocks for evaluation."
)
device = torch.device("cuda:0")
record = read_json(ROOT / "configs/qwen2_5_0_5b_revision.json")
assert record == {
    "model_id": "Qwen/Qwen2.5-0.5B",
    "revision": "060db6499f32faf8b98477b0a26969ef7d8b9987",
}
cal_path = ROOT / "data/calibration/c4_seed_42.json"
cal_hash = sha(cal_path)
assert cal_hash == "3cd26f5c111319900449d36d7cdc5e0107b0642665dd3bd2c9c64ae93fc73254"
samples = read_json(cal_path)
assert len(samples) == 128 and all(len(s["input_ids"]) == 2048 for s in samples)

# Save the implementation and bind resumable checkpoints to this exact cell.
cell_source = get_ipython().history_manager.input_hist_raw[-1]
implementation_hash = hashlib.sha256(cell_source.encode()).hexdigest()
adapter_path = ROOT / "scripts/qwen_block_adapter.py"
spec = {
    "run_id": RUN_ID, "model": record, "seed": 42,
    "calibration_sha256": cal_hash, "sequences": 128, "sequence_length": 2048,
    "bits": 4, "group_size": 128, "block_size": 128, "damping_fraction": 0.01,
    "grid": "static asymmetric min/max per output row and input group, includes zero",
    "activation_order": False, "scale_dtype": "float32", "zero_point_dtype": "uint8",
    "evaluation_weight_dtype": "float16", "implementation_sha256": implementation_hash,
    "adapter_sha256": sha(adapter_path), "torch": str(torch.__version__),
}
spec_path = PACK / "spec.json"
if spec_path.exists():
    assert read_json(spec_path) == spec, "Checkpoint settings differ."
else:
    save_json(spec_path, spec)
(ROOT / "scripts" / f"{RUN_ID}_cell.py").write_text(cell_source, encoding="utf-8")

loader = importlib.util.spec_from_file_location("gptq_qwen_adapter", adapter_path)
adapter = importlib.util.module_from_spec(loader)
loader.loader.exec_module(adapter)

# Release the previous model before loading the dense checkpoint.
for key in ("model", "loaded_model", "blocks", "block", "module", "layer",
            "weight", "projections", "eligible", "outputs", "inps", "outs"):
    globals().pop(key, None)
gc.collect()
torch.cuda.empty_cache()

opts = dict(revision=record["revision"], cache_dir=str(ROOT / "model_cache"))
tokenizer = AutoTokenizer.from_pretrained(record["model_id"], **opts)
model = AutoModelForCausalLM.from_pretrained(
    record["model_id"], **opts, dtype=torch.float16,
    device_map={"": "cuda:0"}, attn_implementation="sdpa",
).eval()
model.requires_grad_(False)
assert sum(p.numel() for p in model.parameters()) == 494032768

# These projections share inputs within each group. Process the groups in
# forward order so downstream calibration sees the upstream quantization.
groups = [
    ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    ("self_attn.o_proj",),
    ("mlp.gate_proj", "mlp.up_proj"),
    ("mlp.down_proj",),
]
names = [name for group in groups for name in group]

def unpack(entry):
    packed = entry["packed"].to(device)
    scales = entry["scales"].to(device)
    zeros = entry["zeros"].to(device)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1)
    grouped = codes.reshape(scales.shape[0], scales.shape[1], 128)
    return ((grouped.float() - zeros[..., None]) * scales[..., None]).flatten(1).half()

@torch.inference_mode()
def quantize_projection(layer, factor):
    work = layer.weight.detach().float().clone()
    rows, cols = work.shape
    assert cols % 128 == 0
    grouped = work.reshape(rows, -1, 128)
    low = grouped.amin(2).clamp(max=0)
    high = grouped.amax(2).clamp(min=0)
    scales = ((high - low) / 15).clamp_min(1e-12)
    zeros = (-low / scales).round().clamp(0, 15).to(torch.uint8)
    packed = torch.empty((rows, cols // 2), dtype=torch.uint8, device=device)

    for start in range(0, cols, 128):
        end = start + 128
        local = work[:, start:end].clone()
        errors = torch.empty_like(local)
        codes = torch.empty_like(local, dtype=torch.uint8)
        s = scales[:, start // 128]
        z = zeros[:, start // 128].float()
        for j in range(128):
            i = start + j
            w = local[:, j]
            q = (w / s + z).round().clamp(0, 15)
            codes[:, j] = q
            error = (w - (q - z) * s) / factor[i, i]
            errors[:, j] = error
            if j < 127:
                local[:, j + 1:] -= error[:, None] * factor[i, i + 1:end]
        packed[:, start // 2:end // 2] = codes[:, 0::2] | (codes[:, 1::2] << 4)
        if end < cols:
            work[:, end:] -= errors @ factor[start:end, end:]

    entry = {"packed": packed.cpu(), "scales": scales.cpu(), "zeros": zeros.cpu()}
    reconstructed = unpack(entry)
    assert torch.isfinite(reconstructed).all()
    layer.weight.copy_(reconstructed)
    return entry

@torch.inference_mode()
def run_full_gptq():
    blocks = model.model.layers
    inputs = torch.empty((128, 2048, model.config.hidden_size),
                         device=device, dtype=torch.float16)
    next_inputs = torch.empty_like(inputs)
    kwargs = None

    class Captured(Exception):
        pass

    def capture(module, args, kw):
        nonlocal kwargs
        hidden, other = adapter.unpack_block_call(args, kw)
        if kwargs is None:
            kwargs = adapter.clone_tree(other)
        else:
            assert adapter.trees_equal(kwargs, other)
        inputs[index].copy_(hidden[0])
        raise Captured

    print("Capturing calibration inputs...", flush=True)
    hook = blocks[0].register_forward_pre_hook(capture, with_kwargs=True)
    try:
        for index, sample in enumerate(samples):
            ids = torch.tensor([sample["input_ids"]], device=device)
            try:
                model.model(input_ids=ids, use_cache=False)
            except Captured:
                pass
            else:
                raise RuntimeError("Calibration capture did not trigger.")
    finally:
        hook.remove()

    total_weights = 0
    artifacts = []
    for index, block in enumerate(blocks):
        started = time.perf_counter()
        path = PACK / f"block_{index:02d}.pt"
        receipt = PACK / f"block_{index:02d}.json"
        resumed = receipt.exists()

        if resumed:
            meta = read_json(receipt)
            assert meta["index"] == index and sha(path) == meta["sha256"]
        else:
            entries = {}
            for group in groups:
                first = block.get_submodule(group[0])
                width = first.in_features
                hessian = torch.zeros((width, width), device=device, dtype=torch.float32)
                token_count = 0

                def accumulate(module, args):
                    nonlocal token_count
                    x = args[0].reshape(-1, width).float()
                    hessian.addmm_(x.T, x)
                    token_count += x.shape[0]

                handle = first.register_forward_pre_hook(accumulate)
                try:
                    for seq in inputs:
                        adapter.run_decoder_block(block, seq.unsqueeze(0), kwargs)
                finally:
                    handle.remove()

                assert token_count == 128 * 2048
                hessian.mul_(2.0 / token_count)
                damp = 0.01 * hessian.diagonal().mean()
                hessian.diagonal().add_(damp)
                inverse = torch.cholesky_inverse(torch.linalg.cholesky(hessian))
                factor = torch.linalg.cholesky(inverse, upper=True)
                del inverse, hessian

                for name in group:
                    entries[name] = quantize_projection(block.get_submodule(name), factor)
                del factor

            tmp = path.with_suffix(".pt.tmp")
            torch.save(entries, tmp)
            tmp.replace(path)
            del entries

        # Verify the saved representation before committing the block receipt.
        disk = torch.load(path, map_location="cpu", weights_only=True)
        assert set(disk) == set(names)
        for name in names:
            weight = block.get_submodule(name).weight
            restored = unpack(disk[name])
            assert restored.shape == weight.shape and torch.isfinite(restored).all()
            if resumed:
                weight.copy_(restored)
            else:
                assert torch.equal(restored, weight), f"Reload mismatch: {index}/{name}"
            total_weights += weight.numel()
        del disk, restored

        for j, seq in enumerate(inputs):
            out = adapter.run_decoder_block(block, seq.unsqueeze(0), kwargs)
            next_inputs[j].copy_(out[0])
        assert torch.isfinite(next_inputs).all(), f"Nonfinite output at block {index}"
        inputs, next_inputs = next_inputs, inputs
        if not resumed:
            meta = {"index": index, "path": path.name, "sha256": sha(path)}
            save_json(receipt, meta)
        artifacts.append(meta)
        print(f"Block {index+1:02d}/{len(blocks)} "
              f"{'restored' if resumed else 'quantized and verified'} | "
              f"{time.perf_counter()-started:.1f} s", flush=True)

    assert len(blocks) == 24 and total_weights == 357826560
    return total_weights, artifacts

torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats(0)
start = time.perf_counter()
count, artifacts = run_full_gptq()
torch.cuda.synchronize()
report = {
    **spec, "status": "completed", "quantized_projections": 168,
    "quantized_weights": count, "blocks": artifacts,
    "packed_block_files_bytes": sum((PACK / a["path"]).stat().st_size for a in artifacts),
    "this_execution_seconds_including_checkpoint_io": time.perf_counter() - start,
    "this_execution_peak_allocated_GiB": torch.cuda.max_memory_allocated(0) / 1024**3,
}
save_json(RUN / "quantization_report.json", report)
model._compression_run_id = RUN_ID
gc.collect()
torch.cuda.empty_cache()
print("\nGPTQ SEED 42 READY FOR EVALUATION")
print("Packed blocks:", PACK)
print("Report:", RUN / "quantization_report.json")


# %% EVALUATION — Qwen2.5-0.5B, GPTQ 4-bit, seed 42

from pathlib import Path
import hashlib
import json

ROOT = Path("/kaggle/working/wanda_qwen_final")
EXPECTED_RUN = "gptq_w4_seed42"
run_folder = ROOT / "results/qwen2_5_0_5b" / EXPECTED_RUN
packed_folder = ROOT / "data/quantized" / EXPECTED_RUN
report_file = run_folder / "quantization_report.json"

assert "model" in globals() and "tokenizer" in globals(), (
    "Run this cell in the session containing the loaded GPTQ model."
)
assert getattr(model, "_compression_run_id", None) == EXPECTED_RUN, (
    "The loaded model does not match GPTQ seed 42."
)

qreport = json.loads(report_file.read_text(encoding="utf-8"))
assert qreport["status"] == "completed"
assert qreport["run_id"] == EXPECTED_RUN
assert (qreport["bits"], qreport["group_size"], qreport["seed"]) == (4, 128, 42)
assert qreport["quantized_projections"] == 168
assert qreport["quantized_weights"] == 357826560
assert sorted(item["index"] for item in qreport["blocks"]) == list(range(24))

for item in qreport["blocks"]:
    path = packed_folder / item["path"]
    with path.open("rb") as handle:
        actual_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    assert actual_hash == item["sha256"], f"Packed block hash mismatch: {path.name}"

# Adapt the run checks and provenance fields of the existing evaluator.
template = ROOT / "scripts/magnitude_s50_evaluation_cell.py"
target = ROOT / "scripts" / f"{EXPECTED_RUN}_evaluation_cell.py"
source = template.read_text(encoding="utf-8")

old_run = 'RUN_ID = "magnitude_s50"'
assert source.count(old_run) == 1, "Unexpected evaluator run identifier."
source = source.replace(old_run, f'RUN_ID = "{EXPECTED_RUN}"')

start = source.index('report = read_json(RUN_DIR / "pruning_report.json")')
end = source.index("def load_dataset_and_spec(", start)
gptq_checks = '''report = read_json(RUN_DIR / "quantization_report.json")
assert report["run_id"] == RUN_ID and report["status"] == "completed"
assert report["bits"] == 4 and report["group_size"] == 128 and report["seed"] == 42
assert report["evaluation_weight_dtype"] == "float16"

'''
source = source[:start] + gptq_checks + source[end:]

old_field = '    spec["pruning_mask_sha256"] = report["mask_sha256"]'
assert source.count(old_field) == 1, "Unexpected evaluator provenance fields."
source = source.replace(old_field, '''    spec["quantization"] = {
        "method": "GPTQ",
        "bits": report["bits"],
        "group_size": report["group_size"],
        "seed": report["seed"],
        "implementation_sha256": report["implementation_sha256"],
        "block_sha256": [b["sha256"] for b in report["blocks"]],
        "evaluation_weight_dtype": report["evaluation_weight_dtype"],
    }''')
assert 'spec["calibration_sha256"] = report["calibration_sha256"]' in source

source = source.replace(
    "MAGNITUDE 50% — ALL FOUR BENCHMARKS COMPLETE",
    "GPTQ 4-BIT SEED 42 — ALL FOUR BENCHMARKS COMPLETE",
)
source = source.replace(
    "# EVALUATION — Magnitude 50% on all four benchmarks",
    "# EVALUATION — GPTQ 4-bit seed 42 on all four benchmarks",
)

code = compile(source, str(target), "exec")
target.write_text(source, encoding="utf-8")
print("Verified all 24 packed blocks. Starting GPTQ seed-42 evaluation.", flush=True)
exec(code, globals())


# %% GPTQ 4-bit — Qwen2.5-0.5B, calibration seed 43

from pathlib import Path
import hashlib
import json

project = Path("/kaggle/working/wanda_qwen_final")
scripts = project / "scripts"
source_script = scripts / "gptq_w4_seed42_cell.py"
target_script = scripts / "gptq_w4_seed43_cell.py"
result_root = project / "results/qwen2_5_0_5b"
previous_report = result_root / "gptq_w4_seed42/quantization_report.json"
new_report = result_root / "gptq_w4_seed43/quantization_report.json"

assert source_script.is_file(), f"Missing seed-42 implementation: {source_script}"
assert not new_report.exists(), (
    "Seed 43 already has a completed quantization report. "
    "Use its saved blocks for evaluation."
)

# Verify that the template is exactly the implementation used for seed 42.
template = source_script.read_text(encoding="utf-8")
previous = json.loads(previous_report.read_text(encoding="utf-8"))
assert previous["status"] == "completed" and previous["seed"] == 42
assert hashlib.sha256(template.encode()).hexdigest() == previous["implementation_sha256"]

old_hash = "3cd26f5c111319900449d36d7cdc5e0107b0642665dd3bd2c9c64ae93fc73254"
new_hash = "24b65876bab5097afa8708ec0fb47261d603c08a059dec3c8c89f5b0c57e3f9f"
calibration_file = project / "data/calibration/c4_seed_43.json"
assert hashlib.sha256(calibration_file.read_bytes()).hexdigest() == new_hash

# Make the adapted script hash its own file so interrupted runs can resume
# with an exact record of the code that generated their blocks.
changes = [
    ('RUN_ID = "gptq_w4_seed42"', 'RUN_ID = "gptq_w4_seed43"'),
    ('"data/calibration/c4_seed_42.json"', '"data/calibration/c4_seed_43.json"'),
    (old_hash, new_hash),
    ('"seed": 42', '"seed": 43'),
    (
        "cell_source = get_ipython().history_manager.input_hist_raw[-1]",
        'cell_source = (ROOT / "scripts" / f"{RUN_ID}_cell.py").read_text(encoding="utf-8")',
    ),
    (
        '(ROOT / "scripts" / f"{RUN_ID}_cell.py").write_text(cell_source, encoding="utf-8")',
        '# The launcher saved this exact script before execution.',
    ),
]

adapted = template
for old, new in changes:
    assert adapted.count(old) == 1, f"Unexpected seed-42 script near: {old}"
    adapted = adapted.replace(old, new)

adapted = adapted.replace("calibration seed 42", "calibration seed 43")
adapted = adapted.replace("GPTQ SEED 42 READY", "GPTQ SEED 43 READY")
program = compile(adapted, str(target_script), "exec")

if target_script.exists():
    assert target_script.read_text(encoding="utf-8") == adapted, (
        "An existing seed-43 implementation differs. Stopped before loading the model."
    )
else:
    target_script.write_text(adapted, encoding="utf-8")

print("Seed-42 implementation and seed-43 calibration data verified.", flush=True)
print("Starting GPTQ 4-bit, seed 43...", flush=True)
exec(program, globals())

finished = json.loads(new_report.read_text(encoding="utf-8"))
assert finished["run_id"] == "gptq_w4_seed43"
assert finished["status"] == "completed" and finished["seed"] == 43
assert finished["calibration_sha256"] == new_hash
assert finished["quantized_projections"] == 168
assert len(finished["blocks"]) == 24
assert model._compression_run_id == "gptq_w4_seed43"
print("Seed 43 verified. Keep the model loaded for evaluation.")


# %% EVALUATION — Qwen2.5-0.5B, GPTQ 4-bit, calibration seed 43

from pathlib import Path
import hashlib
import json

project = Path("/kaggle/working/wanda_qwen_final")
expected_run = "gptq_w4_seed43"
run_folder = project / "results/qwen2_5_0_5b" / expected_run
packed_folder = project / "data/quantized" / expected_run

assert "model" in globals() and "tokenizer" in globals(), (
    "Run this cell in the session containing the loaded seed-43 model."
)
assert getattr(model, "_compression_run_id", None) == expected_run, (
    "The loaded model does not match GPTQ seed 43."
)

qreport = json.loads((run_folder / "quantization_report.json").read_text())
assert qreport["status"] == "completed" and qreport["run_id"] == expected_run
assert (qreport["bits"], qreport["group_size"], qreport["seed"]) == (4, 128, 43)
assert qreport["evaluation_weight_dtype"] == "float16"
assert qreport["quantized_projections"] == 168
assert qreport["calibration_sha256"] == (
    "24b65876bab5097afa8708ec0fb47261d603c08a059dec3c8c89f5b0c57e3f9f"
)
assert sorted(b["index"] for b in qreport["blocks"]) == list(range(24))

for block_info in qreport["blocks"]:
    path = packed_folder / block_info["path"]
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    assert digest == block_info["sha256"], f"Packed block hash mismatch: {path}"

# Reuse the seed-42 evaluator, changing the run ID, seed check, and labels.
scripts = project / "scripts"
source = (scripts / "gptq_w4_seed42_evaluation_cell.py").read_text(encoding="utf-8")
target = scripts / f"{expected_run}_evaluation_cell.py"

for old, new in [
    ('RUN_ID = "gptq_w4_seed42"', 'RUN_ID = "gptq_w4_seed43"'),
    ('report["seed"] == 42', 'report["seed"] == 43'),
]:
    assert source.count(old) == 1, f"Unexpected evaluator contents near: {old}"
    source = source.replace(old, new)

source = source.replace("seed 42", "seed 43").replace("SEED 42", "SEED 43")
program = compile(source, str(target), "exec")
target.write_text(source, encoding="utf-8")

print("Verified all 24 packed blocks. Starting seed-43 evaluation...", flush=True)
exec(program, globals())


# %% GPTQ 4-bit — Qwen2.5-0.5B, calibration seed 44

from pathlib import Path
import hashlib
import json

project = Path("/kaggle/working/wanda_qwen_final")
scripts = project / "scripts"
result_root = project / "results/qwen2_5_0_5b"

source_script = scripts / "gptq_w4_seed43_cell.py"
target_script = scripts / "gptq_w4_seed44_cell.py"
previous_report = result_root / "gptq_w4_seed43/quantization_report.json"
new_report = result_root / "gptq_w4_seed44/quantization_report.json"

assert not new_report.exists(), (
    "Seed 44 already has a completed quantization report. "
    "Use its saved blocks for evaluation."
)

# Start from the exact implementation that produced the seed-43 results.
template = source_script.read_text(encoding="utf-8")
previous = json.loads(previous_report.read_text(encoding="utf-8"))
assert previous["status"] == "completed" and previous["seed"] == 43
assert hashlib.sha256(template.encode()).hexdigest() == previous["implementation_sha256"]

old_hash = previous["calibration_sha256"]
new_hash = "9d7d578c15df1ebb046b05114702ab696c292c8dabc39169125db75955faa778"
calibration_file = project / "data/calibration/c4_seed_44.json"
assert hashlib.sha256(calibration_file.read_bytes()).hexdigest() == new_hash

adapted = template
for old, new in [
    ('RUN_ID = "gptq_w4_seed43"', 'RUN_ID = "gptq_w4_seed44"'),
    ('"data/calibration/c4_seed_43.json"', '"data/calibration/c4_seed_44.json"'),
    ('"seed": 43', '"seed": 44'),
    (old_hash, new_hash),
]:
    assert adapted.count(old) == 1, f"Unexpected seed-43 script near: {old}"
    adapted = adapted.replace(old, new)

adapted = adapted.replace("calibration seed 43", "calibration seed 44")
adapted = adapted.replace("GPTQ SEED 43 READY", "GPTQ SEED 44 READY")
program = compile(adapted, str(target_script), "exec")

if target_script.exists():
    assert target_script.read_text(encoding="utf-8") == adapted, (
        "The saved seed-44 script differs from this version."
    )
else:
    target_script.write_text(adapted, encoding="utf-8")

print("Seed-43 implementation and seed-44 calibration data verified.", flush=True)
print("Starting GPTQ 4-bit from the original dense weights...", flush=True)
exec(program, globals())

finished = json.loads(new_report.read_text(encoding="utf-8"))
assert finished["run_id"] == "gptq_w4_seed44"
assert finished["status"] == "completed" and finished["seed"] == 44
assert finished["calibration_sha256"] == new_hash
assert finished["quantized_projections"] == 168
assert len(finished["blocks"]) == 24
assert model._compression_run_id == "gptq_w4_seed44"
print("Seed 44 verified. Keep the model loaded for evaluation.")


# %% EVALUATION — Qwen2.5-0.5B, GPTQ 4-bit, calibration seed 44

from pathlib import Path
import hashlib
import json

project = Path("/kaggle/working/wanda_qwen_final")
expected_run = "gptq_w4_seed44"
run_folder = project / "results/qwen2_5_0_5b" / expected_run
packed_folder = project / "data/quantized" / expected_run

assert "model" in globals() and "tokenizer" in globals(), (
    "Run this cell in the session containing the loaded seed-44 model."
)
assert getattr(model, "_compression_run_id", None) == expected_run, (
    "The loaded model does not match GPTQ seed 44."
)

qreport = json.loads(
    (run_folder / "quantization_report.json").read_text(encoding="utf-8")
)
assert qreport["status"] == "completed" and qreport["run_id"] == expected_run
assert (qreport["bits"], qreport["group_size"], qreport["seed"]) == (4, 128, 44)
assert qreport["evaluation_weight_dtype"] == "float16"
assert qreport["quantized_projections"] == 168
assert qreport["quantized_weights"] == 357826560
assert qreport["calibration_sha256"] == (
    "9d7d578c15df1ebb046b05114702ab696c292c8dabc39169125db75955faa778"
)
assert sorted(block["index"] for block in qreport["blocks"]) == list(range(24))

for block in qreport["blocks"]:
    path = packed_folder / block["path"]
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    assert digest == block["sha256"], f"Packed block hash mismatch: {path}"

# Reuse the seed-43 evaluator with the seed-44 run ID and report check.
scripts = project / "scripts"
source = (scripts / "gptq_w4_seed43_evaluation_cell.py").read_text(encoding="utf-8")
target = scripts / f"{expected_run}_evaluation_cell.py"

for old, new in [
    ('RUN_ID = "gptq_w4_seed43"', 'RUN_ID = "gptq_w4_seed44"'),
    ('report["seed"] == 43', 'report["seed"] == 44'),
]:
    assert source.count(old) == 1, f"Unexpected evaluator contents near: {old}"
    source = source.replace(old, new)

source = source.replace("seed 43", "seed 44").replace("SEED 43", "SEED 44")
program = compile(source, str(target), "exec")
target.write_text(source, encoding="utf-8")

print("Verified all 24 packed blocks. Starting seed-44 evaluation...", flush=True)
exec(program, globals())


# %% FINISH Qwen2.5-0.5B — summarize GPTQ and back up all 64 evaluations

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd
from IPython.display import display, FileLink

root = Path("/kaggle/working/wanda_qwen_final")
results = root / "results/qwen2_5_0_5b"
out = results / "summaries"
out.mkdir(parents=True, exist_ok=True)

seeds = [42, 43, 44]
tasks = {
    "WikiText-2": "wikitext2_test",
    "ARC-Easy": "arc_easy_test",
    "ARC-Challenge": "arc_challenge_test",
    "HellaSwag": "hellaswag_validation_2000",
}
runs = (
    ["fp16"]
    + [f"wanda_s{s}_seed{k}" for s in (20, 30, 50) for k in seeds]
    + [f"magnitude_s{s}" for s in (20, 30, 50)]
    + [f"gptq_w4_seed{k}" for k in seeds]
)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)

def load_result(run, task):
    path = (
        results / f"fp16_{task}.json" if run == "fp16"
        else results / run / f"{task}.json"
    )
    data = read_json(path)
    assert data["run_spec"]["method"] == run, path
    assert data["run_spec"]["dataset"] == task, path
    assert data["summary"], path
    return data

def sha256_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

# Verify every configuration against the corresponding dense evaluation.
count = 0
for task in tasks.values():
    baseline = load_result("fp16", task)
    for run in runs:
        data = load_result(run, task)
        for key in ("model", "dataset_sha256", "protocol"):
            assert data["run_spec"][key] == baseline["run_spec"][key], (run, task, key)
        if task == "wikitext2_test":
            assert data["summary"]["scored_tokens"] == 299077
        else:
            assert len(data["records"]) == baseline["summary"]["examples"]
        count += 1
assert count == 64
print("Verified all 64 evaluation files.", flush=True)

# Verify the packed blocks and their association with the GPTQ evaluations.
for seed in seeds:
    run = f"gptq_w4_seed{seed}"
    report = read_json(results / run / "quantization_report.json")
    assert (report["status"], report["seed"], report["bits"]) == ("completed", seed, 4)
    assert sorted(b["index"] for b in report["blocks"]) == list(range(24))
    hashes = [b["sha256"] for b in report["blocks"]]
    for block in report["blocks"]:
        path = root / "data/quantized" / run / block["path"]
        assert sha256_file(path) == block["sha256"], path
    for task in tasks.values():
        spec = load_result(run, task)["run_spec"]
        assert spec["quantization"]["block_sha256"] == hashes
        assert spec["calibration_sha256"] == report["calibration_sha256"]
print("Verified 72 packed blocks across three GPTQ seeds.", flush=True)

# Summarize quality and pair each question across dense and all three GPTQ seeds.
rng = np.random.default_rng(2026)
rows = []
paired = []

for task_name, task in tasks.items():
    base = load_result("fp16", task)
    quant = [load_result(f"gptq_w4_seed{s}", task) for s in seeds]
    metrics = (
        [("perplexity", None)] if task == "wikitext2_test" else
        [("accuracy", "raw_correct"), ("accuracy_char_normalized", "normalized_correct")]
    )

    for metric, flag in metrics:
        scale = 1 if flag is None else 100
        base_value = scale * base["summary"][metric]
        values = np.array([scale * q["summary"][metric] for q in quant])
        rows.append({
            "task": task_name, "metric": metric, "dense": base_value,
            "seed42": values[0], "seed43": values[1], "seed44": values[2],
            "gptq_mean": values.mean(), "seed_sample_sd": values.std(ddof=1),
            "mean_change": values.mean() - base_value,
        })
        if flag is None:
            continue

        def question_keys(data):
            return [(r["row_index"], r["source_id"], r["gold_index"])
                    for r in data["records"]]

        keys = question_keys(base)
        assert all(question_keys(q) == keys for q in quant), task
        before = np.array([r[flag] for r in base["records"]], dtype=int)
        after = np.array([[r[flag] for r in q["records"]] for q in quant], dtype=int)
        assert np.isclose(before.mean() * 100, base_value)
        assert np.allclose(after.mean(axis=1) * 100, values)

        # Differences in thirds of a correct answer, resampled by question.
        diff = after.sum(axis=0) - 3 * before
        outcomes, counts = np.unique(diff, return_counts=True)
        n = len(diff)
        draws = rng.multinomial(n, counts / n, size=10_000)
        lo, hi = np.quantile((draws @ outcomes) * 100 / (3*n), [0.025, 0.975])
        paired.append({
            "task": task_name, "metric": metric, "examples": n,
            "gptq_minus_dense_pp": diff.mean() * 100 / 3,
            "ci95_lower_pp": lo, "ci95_upper_pp": hi,
        })

summary = pd.DataFrame(rows)
intervals = pd.DataFrame(paired)
summary.to_csv(out / "gptq_w4_three_seed_summary.csv", index=False)
intervals.to_csv(out / "gptq_w4_vs_dense_paired_accuracy.csv", index=False)
write_json(out / "gptq_w4_analysis_settings.json", {
    "seeds": seeds, "seed_sd_ddof": 1, "bootstrap_draws": 10000,
    "bootstrap_seed": 2026, "confidence_level": 0.95,
    "resampling_unit": "question, paired across dense and all three fixed GPTQ seeds",
    "multiple_comparison_adjustment": False,
    "evaluation_path": "packed 4-bit projection weights reconstructed in FP16",
})

print("\nGPTQ THREE-SEED SUMMARY")
print(summary.round(4).to_string(index=False))
print("\nGPTQ MINUS DENSE — PAIRED ACCURACY")
print(intervals.round(3).to_string(index=False))

# Update the restart note and preserve the analysis code.
write_json(root / "configs/resume_checkpoint.json", {
    "completed_model": "Qwen/Qwen2.5-0.5B",
    "verified_completed_evaluations": count,
    "completed_runs": runs,
    "next_model": "Qwen/Qwen2.5-1.5B",
    "next_action": "Pin the 1.5B model revision and validate dense FP16 loading.",
})
(root / "scripts/finish_qwen05b_quality.py").write_text(
    get_ipython().history_manager.input_hist_raw[-1], encoding="utf-8"
)

folders = ["environment", "configs", "data", "results", "scripts", "logs", "figures"]
files = sorted(
    p for folder in folders for p in (root / folder).rglob("*")
    if p.is_file() and "__pycache__" not in p.parts
    and p.suffix not in {".pyc", ".tmp"}
)

stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
zip_path = root.parent / f"wanda_progress_{stamp}.zip"
tmp_zip = zip_path.with_suffix(".zip.tmp")
print(f"\nArchiving {len(files)} files, including all GPTQ blocks...", flush=True)

try:
    manifest = {}
    with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for p in files:
            name = p.relative_to(root).as_posix()
            manifest[name] = sha256_file(p)
            z.write(p, name)
        z.writestr("backup_file_hashes.json", json.dumps(manifest, indent=2))

    with zipfile.ZipFile(tmp_zip) as z:
        assert json.loads(z.read("backup_file_hashes.json")) == manifest
        for name, expected in manifest.items():
            with z.open(name) as handle:
                assert hashlib.file_digest(handle, "sha256").hexdigest() == expected, name
    tmp_zip.replace(zip_path)
finally:
    tmp_zip.unlink(missing_ok=True)

print("\nBACKUP VERIFIED — Qwen2.5-0.5B quality evaluations complete")
print(f"{zip_path.name} ({zip_path.stat().st_size / 1024**2:.1f} MiB)")
display(FileLink(str(zip_path)))
