import os
import json
import time
import random
import hashlib
import platform
import subprocess

from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
import torch
import jiwer
import nemo

from omegaconf import OmegaConf
from nemo.collections.asr.models import EncDecRNNTBPEModel


# ==========================================
# 1. EXPERIMENT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

EXP = ROOT / "experiments" / "EXP-001_baseline"

MODEL = (
    ROOT / "checkpoints" / "pretrained"
    / "stt_en_fastconformer_transducer_large.nemo"
)

MANIFEST = ROOT / "data" / "manifests" / "test-other.json"

BATCH_SIZE = 16
NUM_WORKERS = 4
SEED = 42

TARGET_WER = 3.79
EXPECTED_SAMPLES = 2939

EXPECTED_SHA256 = (
    "859fcd9d4d2e995b459f06e33fbf41d2"
    "feccc150029980f72bd0b9c7d41bca63"
)

RUN_ID = os.environ.get(
    "SLURM_JOB_ID",
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

RESULTS = EXP / "results" / RUN_ID
PREDICTIONS = EXP / "predictions" / RUN_ID

RESULTS.mkdir(parents=True, exist_ok=False)
PREDICTIONS.mkdir(parents=True, exist_ok=False)


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70, flush=True)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def count_parameters(module):
    return sum(p.numel() for p in module.parameters())


def normalize(text):
    return " ".join(text.lower().split())


def get_text(prediction):
    if isinstance(prediction, str):
        return prediction
    if hasattr(prediction, "text"):
        return prediction.text
    raise TypeError(f"Unexpected prediction: {type(prediction)}")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def transcribe(model, paths):
    with torch.inference_mode():
        output = model.transcribe(
            audio=paths,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            return_hypotheses=False,
            verbose=True,
        )

    if isinstance(output, tuple):
        output = output[0]

    texts = [get_text(item) for item in output]

    if len(texts) != len(paths):
        raise RuntimeError(
            f"Predictions: {len(texts)}, expected: {len(paths)}"
        )

    return texts


def main():

    # ==========================================
    # 2. ENVIRONMENT AND CUDA
    # ==========================================

    section("01. ENVIRONMENT AND CUDA")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)

    test = torch.ones((256, 256), device=device)
    assert (test @ test)[0, 0].item() == 256
    del test

    torch.cuda.synchronize()

    environment = {
        "run_id": RUN_ID,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchaudio": version("torchaudio"),
        "nemo": nemo.__version__,
        "lightning": version("lightning"),
        "jiwer": version("jiwer"),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": props.name,
        "gpu_memory_gib": round(props.total_memory / 1024**3, 2),
        "gpu_count": torch.cuda.device_count(),
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
    }

    commit_file = ROOT / "configs" / "nemo_commit.txt"

    environment["nemo_commit"] = (
        commit_file.read_text().strip()
        if commit_file.is_file()
        else "unknown"
    )

    print(json.dumps(environment, indent=2))
    print("CUDA COMPUTATION OK", flush=True)

    save_json(environment, RESULTS / "environment.json")

    # ==========================================
    # 3. DATASET
    # ==========================================

    section("02. DATASET VALIDATION")

    with open(MANIFEST, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    assert len(records) == EXPECTED_SAMPLES

    paths = [item["audio_filepath"] for item in records]
    references = [normalize(item["text"]) for item in records]

    assert len(set(paths)) == len(paths)
    assert all(references)
    assert all(float(item["duration"]) > 0 for item in records)

    missing = [path for path in paths if not Path(path).is_file()]

    if missing:
        raise FileNotFoundError(
            f"Missing audio files: {len(missing)}; first: {missing[0]}"
        )

    duration = sum(float(item["duration"]) for item in records)

    print("Dataset: LibriSpeech test-other")
    print("Samples:", len(records))
    print("Duration hours:", round(duration / 3600, 4))
    print("Missing files:", len(missing))
    print("DATASET OK", flush=True)

    # ==========================================
    # 4. MODEL RESTORATION
    # ==========================================

    section("03. MODEL RESTORATION")

    checkpoint_hash = sha256(MODEL)

    if checkpoint_hash != EXPECTED_SHA256:
        raise RuntimeError("Checkpoint SHA256 mismatch")

    print("Checkpoint SHA256 OK")

    start = time.perf_counter()

    model = EncDecRNNTBPEModel.restore_from(
        restore_path=str(MODEL),
        map_location=device,
        strict=True,
    )

    model = model.to(device)
    model.eval()
    model.freeze()

    torch.cuda.synchronize()

    load_time = time.perf_counter() - start

    print("Model:", type(model).__name__)
    print("Device:", next(model.parameters()).device)
    print("Model loading time:", round(load_time, 3), "s")
    print("MODEL RESTORED OK", flush=True)

    OmegaConf.save(
        config=model.cfg,
        f=str(RESULTS / "restored_config.yaml"),
    )

    # ==========================================
    # 5. ARCHITECTURE
    # ==========================================

    section("04. MODEL ARCHITECTURE")

    architecture = {
        "total": count_parameters(model),
        "encoder": count_parameters(model.encoder),
        "predictor": count_parameters(model.decoder),
        "joint": count_parameters(model.joint),
        "encoder_class": type(model.encoder).__name__,
        "predictor_class": type(model.decoder).__name__,
        "joint_class": type(model.joint).__name__,
        "tokenizer_vocab_size": model.tokenizer.vocab_size,
        "checkpoint_sha256": checkpoint_hash,
        "manifest_sha256": sha256(MANIFEST),
        "script_sha256": sha256(Path(__file__)),
    }

    for key, value in architecture.items():
        print(f"{key}: {value}")

    save_json(architecture, RESULTS / "architecture.json")

    # ==========================================
    # 6. DECODING
    # ==========================================

    section("05. DECODING CONFIGURATION")

    decoding_cfg = OmegaConf.create(
        OmegaConf.to_container(model.cfg.decoding, resolve=True)
    )

    decoding_cfg.strategy = "greedy_batch"
    decoding_cfg.greedy.max_symbols = 10

    model.change_decoding_strategy(
        decoding_cfg=decoding_cfg
    )

    print(OmegaConf.to_yaml(model.cfg.decoding))

    OmegaConf.save(
        config=model.cfg.decoding,
        f=str(RESULTS / "decoding.yaml"),
    )

    # ==========================================
    # 7. SMOKE TEST AND WARMUP
    # ==========================================

    section("06. SMOKE TEST")

    smoke_predictions = transcribe(
        model,
        paths[:BATCH_SIZE]
    )

    for i in range(3):
        print(f"\nExample {i + 1}")
        print("REF:", references[i])
        print("HYP:", smoke_predictions[i])

    if not any(text.strip() for text in smoke_predictions):
        raise RuntimeError("All smoke predictions are empty")

    print("\nSMOKE TEST PASSED", flush=True)

    # ==========================================
    # 8. FULL INFERENCE
    # ==========================================

    section("07. FULL INFERENCE")

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    predictions = transcribe(model, paths)

    torch.cuda.synchronize()

    inference_time = time.perf_counter() - start

    peak_allocated = torch.cuda.max_memory_allocated() / 1024**3
    peak_reserved = torch.cuda.max_memory_reserved() / 1024**3

    print("Predictions:", len(predictions))
    print("Inference time:", round(inference_time, 3), "s")
    print("INFERENCE COMPLETE", flush=True)

    # ==========================================
    # 9. SAVE PREDICTIONS
    # ==========================================

    section("08. SAVE PREDICTIONS")

    prediction_path = PREDICTIONS / "test-other.jsonl"

    with open(prediction_path, "w", encoding="utf-8") as f:
        for record, prediction in zip(records, predictions):

            row = {
                "audio_filepath": record["audio_filepath"],
                "duration": record["duration"],
                "reference": record["text"],
                "hypothesis": prediction,
            }

            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("Saved:", prediction_path, flush=True)

    # ==========================================
    # 10. METRICS
    # ==========================================

    section("09. METRICS")

    hypotheses = [normalize(text) for text in predictions]

    word_metrics = jiwer.process_words(
        references,
        hypotheses,
    )

    character_metrics = jiwer.process_characters(
        references,
        hypotheses,
    )

    wer = word_metrics.wer * 100
    cer = character_metrics.cer * 100

    metrics = {
        "experiment": "EXP-001",
        "run_id": RUN_ID,
        "paper_table": 5,
        "dataset": "LibriSpeech test-other",
        "samples": len(records),
        "audio_duration_sec": duration,
        "audio_duration_hours": duration / 3600,
        "decoding": "greedy_batch",
        "max_symbols": 10,
        "normalization": "lowercase and collapse whitespace",
        "wer_percent": wer,
        "cer_percent": cer,
        "paper_wer_percent": TARGET_WER,
        "delta_wer_pp": wer - TARGET_WER,
        "substitutions": word_metrics.substitutions,
        "deletions": word_metrics.deletions,
        "insertions": word_metrics.insertions,
        "hits": word_metrics.hits,
        "reference_words": (
            word_metrics.hits
            + word_metrics.substitutions
            + word_metrics.deletions
        ),
        "empty_predictions": sum(not h for h in hypotheses),
        "model_loading_sec": load_time,
        "inference_sec": inference_time,
        "rtf": inference_time / duration,
        "audio_seconds_per_second": duration / inference_time,
        "utterances_per_second": len(records) / inference_time,
        "peak_gpu_allocated_gib": peak_allocated,
        "peak_gpu_reserved_gib": peak_reserved,
    }

    save_json(metrics, RESULTS / "metrics.json")

    print(json.dumps(metrics, indent=2))

    # ==========================================
    # 11. FINAL REPORT
    # ==========================================

    section("10. FINAL REPORT")

    print(f"Paper WER:       {TARGET_WER:.2f}%")
    print(f"Our WER:         {wer:.4f}%")
    print(f"Delta WER:       {wer - TARGET_WER:+.4f} pp")
    print(f"CER:             {cer:.4f}%")
    print(f"RTF:             {inference_time / duration:.5f}")
    print(f"Throughput:      {duration / inference_time:.2f}x")
    print(f"Peak GPU memory: {peak_allocated:.3f} GiB")
    print(f"Results:         {RESULTS}")

    print("\nEXPERIMENT COMPLETED SUCCESSFULLY", flush=True)


if __name__ == "__main__":
    main()
