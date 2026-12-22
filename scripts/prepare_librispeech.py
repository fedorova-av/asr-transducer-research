import argparse
import json
from pathlib import Path

import soundfile as sf

parser = argparse.ArgumentParser()
parser.add_argument("--data-root", type=Path, required=True)
args = parser.parse_args()
DATA_ROOT = args.data_root.resolve()
if not DATA_ROOT.is_dir():
    raise FileNotFoundError(f"Dataset not found: {DATA_ROOT}")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "manifests"

SPLITS = {
    "test-clean": 2620,
    "test-other": 2939,
}


def prepare_split(split, expected_count):
    root = DATA_ROOT / split
    output = OUTPUT_DIR / f"{split}.json"

    transcripts = {}
    records = []
    speakers = set()
    seen = set()

    for file in sorted(root.glob("*/*/*.trans.txt")):
        for line in file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue

            uid, text = line.strip().split(maxsplit=1)

            if uid in transcripts:
                raise ValueError(f"Duplicate transcript: {uid}")

            transcripts[uid] = text.lower()

    for audio in sorted(root.glob("*/*/*.flac")):
        uid = audio.stem

        if uid not in transcripts:
            raise ValueError(f"Missing transcript: {uid}")

        if uid in seen:
            raise ValueError(f"Duplicate audio: {uid}")

        info = sf.info(str(audio))

        if info.samplerate != 16000:
            raise ValueError(f"Invalid sample rate: {uid}")

        if info.channels != 1 or info.frames <= 0:
            raise ValueError(f"Invalid audio metadata: {uid}")

        records.append({
            "audio_filepath": str(audio),
            "duration": info.frames / info.samplerate,
            "text": transcripts[uid],
        })

        seen.add(uid)
        speakers.add(uid.split("-")[0])

    if seen != set(transcripts):
        raise ValueError("Unmatched audio and transcripts")

    if len(records) != expected_count:
        raise ValueError(
            f"{split}: expected {expected_count}, got {len(records)}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    temporary = output.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    temporary.replace(output)

    durations = [r["duration"] for r in records]

    print(f"\n===== {split} =====")
    print(f"Audio files:    {len(records)}")
    print(f"Transcripts:    {len(transcripts)}")
    print(f"Speakers:       {len(speakers)}")
    print(f"Total hours:    {sum(durations) / 3600:.3f}")
    print(f"Mean duration:  {sum(durations) / len(records):.3f} sec")
    print(f"Min duration:   {min(durations):.3f} sec")
    print(f"Max duration:   {max(durations):.3f} sec")
    print(f"Manifest:       {output}")
    print("Validation:     OK")

    return speakers


if __name__ == "__main__":
    groups = [
        prepare_split(split, count)
        for split, count in SPLITS.items()
    ]

    overlap = groups[0] & groups[1]
    print(f"\nSpeaker overlap: {len(overlap)}")
    print("DONE")
