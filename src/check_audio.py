"""
Audio dataset sanity-check utility.

Purpose:
    Scan the three raw audio folders (leak / no_leak / noise), count WAV files,
    and report sample rate, channel count, bit-depth subtype, and duration
    statistics. This script is read-only and does not modify any data.

How to run:
    python src/check_audio.py

Expected dataset layout:
    data/leak/*.wav
    data/no_leak/*.wav
    data/noise/*.wav
"""

from collections import Counter
from pathlib import Path

import soundfile as sf


DATASET_DIR = Path(__file__).resolve().parents[1] / "data"

FOLDERS = {
    "leak": DATASET_DIR / "leak",
    "no_leak": DATASET_DIR / "no_leak",
    "noise": DATASET_DIR / "noise",
}


def find_wav_files(folder: Path) -> list[Path]:
    """
    Purpose:
        Recursively find all WAV files under a folder.

    Parameters:
        folder: Directory to search.

    Returns:
        A list of Path objects for files ending with .wav (case-insensitive).

    Note:
        The recursive search is tolerant of nested folders and .WAV/.wav casing.
    """
    return [
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() == ".wav"
    ]


def inspect_folder(category: str, folder: Path) -> None:
    """
    Purpose:
        Print a human-readable summary for one dataset category folder.

    Parameters:
        category: Display name (e.g., "leak").
        folder: Folder path to inspect.

    Returns:
        None. Results are printed to stdout.
    """
    print("\n" + "=" * 60)
    print(f"Category: {category}")
    print(f"Directory: {folder}")

    if not folder.exists():
        print("Status: directory does not exist")
        return

    wav_files = find_wav_files(folder)
    print(f"WAV file count: {len(wav_files)}")

    if not wav_files:
        print("No WAV files found.")
        return

    sample_rates = Counter()
    channel_counts = Counter()
    subtypes = Counter()
    durations = []
    failed_files = []

    for wav_path in wav_files:
        try:
            info = sf.info(wav_path)

            sample_rates[info.samplerate] += 1
            channel_counts[info.channels] += 1
            subtypes[info.subtype] += 1
            durations.append(info.duration)

        except Exception as exc:
            failed_files.append((wav_path, str(exc)))

    print(f"Successfully read: {len(durations)}")
    print(f"Failed to read: {len(failed_files)}")
    print(f"Sample rate distribution: {dict(sample_rates)}")
    print(f"Channel count distribution: {dict(channel_counts)}")
    print(f"Subtype distribution: {dict(subtypes)}")

    if durations:
        total_seconds = sum(durations)

        print(f"Minimum duration: {min(durations):.3f} s")
        print(f"Maximum duration: {max(durations):.3f} s")
        print(f"Average duration: {total_seconds / len(durations):.3f} s")
        print(f"Total duration: {total_seconds / 3600:.3f} h")

    if failed_files:
        print("\nFirst 10 unreadable files:")

        for path, error in failed_files[:10]:
            print(f"- {path}")
            print(f"  Reason: {error}")


def main() -> None:
    """Run the dataset sanity check for all configured categories."""
    print(f"Dataset root: {DATASET_DIR}")

    for category, folder in FOLDERS.items():
        inspect_folder(category, folder)


if __name__ == "__main__":
    main()
