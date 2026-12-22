import argparse
import json
import itertools

from pathlib import Path
from collections import Counter

import numpy as np
import soundfile as sf


parser = argparse.ArgumentParser()
parser.add_argument("--data-root", type=Path, required=True)
args = parser.parse_args()

ROOT = Path(__file__).resolve().parents[1]
DATA = args.data_root.resolve()

OUTPUT = ROOT / "data" / "manifests"
REPORT = ROOT / "experiments" / "EXP-003_training_ls" / "results"

OUTPUT.mkdir(parents=True, exist_ok=True)
REPORT.mkdir(parents=True, exist_ok=True)

SPLITS = {
    "train-clean-100": 28539,
    "train-clean-360": 104014,
    "train-other-500": 148688,
    "dev-clean": 2703,
    "dev-other": 2864,
    "test-clean": 2620,
    "test-other": 2939,
}


def save_manifest(records, name):
    path = OUTPUT / f"{name}.json"
    temporary = path.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    temporary.replace(path)


def prepare_split(split, expected):

    print(f"\n===== {split} =====", flush=True)

    folder = DATA / split

    if not folder.is_dir():
        raise FileNotFoundError(folder)

    transcripts = {}
    records = []
    speakers = set()
    seen = set()

    for file in sorted(folder.glob("*/*/*.trans.txt")):

        for line in file.read_text(encoding="utf-8").splitlines():

            if not line.strip():
                continue

            uid, text = line.strip().split(maxsplit=1)

            if uid in transcripts:
                raise ValueError(f"Duplicate transcript: {uid}")

            transcripts[uid] = text.lower()

    print("Transcripts:", len(transcripts), flush=True)

    for index, audio in enumerate(
        sorted(folder.glob("*/*/*.flac")), 1
    ):

        uid = audio.stem

        if uid not in transcripts:
            raise ValueError(f"Missing transcript: {uid}")

        if uid in seen:
            raise ValueError(f"Duplicate audio: {uid}")

        info = sf.info(str(audio))

        if info.samplerate != 16000:
            raise ValueError(f"Invalid sample rate: {uid}")

        if info.channels != 1 or info.frames <= 0:
            raise ValueError(f"Invalid metadata: {uid}")

        records.append({
            "audio_filepath": str(audio),
            "duration": info.frames / info.samplerate,
            "text": transcripts[uid],
        })

        seen.add(uid)
        speakers.add(uid.split("-")[0])

        if index % 10000 == 0:
            print(f"Processed: {index}/{expected}", flush=True)

    if seen != set(transcripts):
        raise ValueError("Unmatched audio and transcripts")

    if len(records) != expected:
        raise ValueError(
            f"{split}: expected {expected}, got {len(records)}"
        )

    durations = np.array([r["duration"] for r in records])

    stats = {
        "samples": len(records),
        "speakers": len(speakers),
        "hours": float(durations.sum() / 3600),
        "mean_sec": float(durations.mean()),
        "median_sec": float(np.median(durations)),
        "min_sec": float(durations.min()),
        "max_sec": float(durations.max()),
        "p95_sec": float(np.percentile(durations, 95)),
        "p99_sec": float(np.percentile(durations, 99)),
    }

    print(json.dumps(stats, indent=2), flush=True)

    # Preserve the manifests used by EXP-001 and EXP-002.
    if not split.startswith("test-"):
        save_manifest(records, split)
    else:
        existing = OUTPUT / f"{split}.json"

        with existing.open(encoding="utf-8") as f:
            previous = [json.loads(line) for line in f if line.strip()]

        if previous != records:
            raise ValueError(f"Test manifest mismatch: {split}")

    print("VALIDATION OK", flush=True)

    return records, speakers, stats


all_records = {}
all_speakers = {}
report = {"splits": {}}

for split, expected in SPLITS.items():

    records, speakers, stats = prepare_split(split, expected)

    all_records[split] = records
    all_speakers[split] = speakers
    report["splits"][split] = stats


print("\n===== SPEAKER OVERLAP =====", flush=True)

for left, right in itertools.combinations(SPLITS, 2):

    overlap = all_speakers[left] & all_speakers[right]

    print(f"{left} vs {right}: {len(overlap)}", flush=True)

    if overlap:
        raise ValueError(
            f"Speaker overlap: {left} / {right}: {sorted(overlap)}"
        )


print("\n===== MERGED DATASETS =====", flush=True)

train = (
    all_records["train-clean-100"]
    + all_records["train-clean-360"]
    + all_records["train-other-500"]
)

dev = (
    all_records["dev-clean"]
    + all_records["dev-other"]
)

train_speakers = set().union(
    *(v for k, v in all_speakers.items()
      if k.startswith("train-"))
)

all_ids = [
    Path(r["audio_filepath"]).stem
    for records in all_records.values()
    for r in records
]

duplicates = [
    uid for uid, count in Counter(all_ids).items()
    if count > 1
]

if duplicates:
    raise ValueError(f"Duplicate utterance IDs: {duplicates[:10]}")

if len(train) != 281241:
    raise ValueError("Unexpected train size")

if len(dev) != 5567:
    raise ValueError("Unexpected dev size")

save_manifest(train, "train-960")
save_manifest(dev, "dev-all")

durations = np.array([r["duration"] for r in train])

report["train_960"] = {
    "samples": len(train),
    "speakers": len(train_speakers),
    "hours": float(durations.sum() / 3600),
}

report["speaker_overlap"] = 0

print("Train samples:", len(train))
print("Train speakers:", len(train_speakers))
print("Train hours:", round(durations.sum() / 3600, 3))
print("Dev samples:", len(dev))
print("Total samples:", len(all_ids))


print("\n===== DURATION FILTER ANALYSIS =====", flush=True)

report["duration_filters"] = {}

for limit in [16.7, 20.0, 25.0, 30.0]:

    mask = (durations >= 0.1) & (durations <= limit)

    result = {
        "remaining_samples": int(mask.sum()),
        "removed_samples": int((~mask).sum()),
        "remaining_hours": float(durations[mask].sum() / 3600),
        "removed_hours": float(durations[~mask].sum() / 3600),
        "retained_percent": float(mask.mean() * 100),
    }

    report["duration_filters"][str(limit)] = result

    print(f"\nMax duration: {limit} sec")
    print(json.dumps(result, indent=2), flush=True)


with (REPORT / "dataset_audit.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(report, f, indent=2)

print("\nALL CHECKS PASSED")
print("DATASET PREPARATION COMPLETE", flush=True)
