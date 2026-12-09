"""
Handcrafted acoustic feature extraction (212-dimensional).

Purpose:
    Read each WAV file from data/leak, data/no_leak, and data/noise, extract a
    fixed-length 212-dimensional feature vector per clip, and save the full
    feature matrix and metadata for downstream training/evaluation.

Key protocol (must remain unchanged):
    - Sample rate: 8000 Hz
    - Expected clip length: 1 second (8000 samples)
    - STFT: n_fft=256, win_length=256, hop_length=80, Hann window, center=False
    - Mel bands: 40 (20-4000 Hz)
    - MFCC: 20 coefficients (+ delta + delta2), each summarized by mean/std
    - Log-Mel: 40 bands summarized by mean/std
    - Extra features: centroid, bandwidth, rolloff(0.85), flatness, ZCR, RMS
    - Total features: 212
    - DC offset is removed; peak normalization is NOT applied (to preserve
      amplitude/energy differences relevant to leak detection).

How to run:
    python src/extract_features.py
"""

from pathlib import Path
from typing import List, Tuple

import librosa
import numpy as np
import pandas as pd


# ============================================================
# Path configuration
# ============================================================

# This script: <repo>/src/extract_features.py
# Project root: <repo>
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Raw audio directory: <repo>/data
DATA_ROOT = PROJECT_ROOT / "data"

# Feature output directory: <repo>/features
OUTPUT_ROOT = PROJECT_ROOT / "features"


# ============================================================
# Binary label configuration
# ============================================================

# leak    -> 1 (leak)
# no_leak -> 0 (non-leak)
# noise   -> 0 (environmental noise, grouped with non-leak)
CLASS_TO_LABEL = {
    "leak": 1,
    "no_leak": 0,
    "noise": 0,
}

LABEL_NAMES = {
    0: "no_leak",
    1: "leak",
}


# ============================================================
# Audio and feature parameters
# ============================================================

EXPECTED_SAMPLE_RATE = 8000

# At 8000 Hz: 256 samples ~= 32 ms, 80 samples ~= 10 ms
N_FFT = 256
WIN_LENGTH = 256
HOP_LENGTH = 80

# Number of Mel bands
N_MELS = 40

# Number of MFCC coefficients
N_MFCC = 20

# Frequency range (Hz)
FMIN = 20.0
FMAX = 4000.0


def summarize_feature(
    feature: np.ndarray,
    prefix: str,
) -> Tuple[List[float], List[str]]:
    """
    Convert a time-series feature matrix into a fixed-length vector.

    For each channel, compute:
    1. Mean over time
    2. Standard deviation over time
    """
    feature = np.asarray(feature, dtype=np.float32)

    if feature.ndim == 1:
        feature = feature.reshape(1, -1)

    values: List[float] = []
    names: List[str] = []

    channel_count = feature.shape[0]

    for channel_index in range(channel_count):
        channel = feature[channel_index]

        if channel_count == 1:
            base_name = prefix
        else:
            base_name = f"{prefix}_{channel_index + 1:02d}"

        mean_value = float(np.mean(channel))
        std_value = float(np.std(channel))

        values.extend(
            [
                mean_value,
                std_value,
            ]
        )

        names.extend(
            [
                f"{base_name}_mean",
                f"{base_name}_std",
            ]
        )

    return values, names


def calculate_delta(
    feature: np.ndarray,
    order: int,
) -> np.ndarray:
    """
    Compute first- or second-order delta features for MFCCs.
    """
    frame_count = feature.shape[1]

    if frame_count < 3:
        return np.zeros_like(feature)

    width = min(9, frame_count)

    # librosa requires width to be odd
    if width % 2 == 0:
        width -= 1

    if width < 3:
        return np.zeros_like(feature)

    return librosa.feature.delta(
        feature,
        order=order,
        width=width,
        mode="nearest",
    )


def extract_features(
    wav_path: Path,
) -> Tuple[np.ndarray, List[str]]:
    """
    Extract a fixed-length 212-dimensional feature vector from one WAV file.

    Feature layout:
        MFCC (20 x mean/std)        = 40
        MFCC delta (20 x mean/std)  = 40
        MFCC delta2 (20 x mean/std) = 40
        Log-Mel (40 x mean/std)     = 80
        Spectral centroid mean/std  = 2
        Spectral bandwidth mean/std = 2
        Spectral rolloff mean/std   = 2
        Spectral flatness mean/std  = 2
        Zero-crossing rate mean/std = 2
        RMS energy mean/std         = 2
        Total                       = 212
    """

    # sr=None keeps original sample rate; mono=True mixes to mono
    y, sample_rate = librosa.load(
        wav_path,
        sr=None,
        mono=True,
        dtype=np.float32,
    )

    if y.size == 0:
        raise ValueError("Audio is empty")

    if sample_rate != EXPECTED_SAMPLE_RATE:
        raise ValueError(
            f"Unexpected sample rate: expected {EXPECTED_SAMPLE_RATE} Hz, "
            f"got {sample_rate} Hz"
        )

    if not np.all(np.isfinite(y)):
        raise ValueError("Audio contains NaN or infinite values")

    # Remove DC offset. Do not peak-normalize (preserves energy differences).
    y = y - np.mean(y)

    # ========================================================
    # Short-time Fourier transform (STFT)
    # ========================================================

    stft = librosa.stft(
        y=y,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window="hann",
        center=False,
    )

    magnitude = np.abs(stft)
    power = magnitude ** 2

    # ========================================================
    # Log-Mel spectrogram
    # ========================================================

    mel_power = librosa.feature.melspectrogram(
        S=power,
        sr=sample_rate,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
    )

    log_mel = librosa.power_to_db(
        mel_power,
        ref=1.0,
        top_db=80.0,
    )

    # ========================================================
    # MFCC and delta features
    # ========================================================

    mfcc = librosa.feature.mfcc(
        S=log_mel,
        n_mfcc=N_MFCC,
        dct_type=2,
        norm="ortho",
    )

    mfcc_delta = calculate_delta(
        mfcc,
        order=1,
    )

    mfcc_delta2 = calculate_delta(
        mfcc,
        order=2,
    )

    # ========================================================
    # Spectral features
    # ========================================================

    spectral_centroid = librosa.feature.spectral_centroid(
        S=magnitude,
        sr=sample_rate,
    )

    spectral_bandwidth = librosa.feature.spectral_bandwidth(
        S=magnitude,
        sr=sample_rate,
    )

    spectral_rolloff = librosa.feature.spectral_rolloff(
        S=magnitude,
        sr=sample_rate,
        roll_percent=0.85,
    )

    spectral_flatness = librosa.feature.spectral_flatness(
        S=magnitude,
    )

    # ========================================================
    # Time-domain features
    # ========================================================

    zero_crossing_rate = librosa.feature.zero_crossing_rate(
        y,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH,
        center=False,
    )

    rms = librosa.feature.rms(
        y=y,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH,
        center=False,
    )

    # ========================================================
    # Convert to fixed-length vector
    # ========================================================

    feature_values: List[float] = []
    feature_names: List[str] = []

    feature_groups = [
        ("mfcc", mfcc),
        ("mfcc_delta", mfcc_delta),
        ("mfcc_delta2", mfcc_delta2),
        ("log_mel", log_mel),
        ("spectral_centroid", spectral_centroid),
        ("spectral_bandwidth", spectral_bandwidth),
        ("spectral_rolloff", spectral_rolloff),
        ("spectral_flatness", spectral_flatness),
        ("zero_crossing_rate", zero_crossing_rate),
        ("rms", rms),
    ]

    for prefix, feature in feature_groups:
        values, names = summarize_feature(
            feature,
            prefix,
        )

        feature_values.extend(values)
        feature_names.extend(names)

    vector = np.asarray(
        feature_values,
        dtype=np.float32,
    )

    vector = np.nan_to_num(
        vector,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    if vector.shape[0] != 212:
        raise ValueError(
            f"Unexpected feature dimension: expected 212, got {vector.shape[0]}"
        )

    return vector, feature_names


def collect_wav_files(
    class_directory: Path,
) -> List[Path]:
    """
    Recursively collect WAV files under a class directory.
    """
    wav_files = [
        path
        for path in class_directory.rglob("*")
        if path.is_file() and path.suffix.lower() == ".wav"
    ]

    return sorted(wav_files)


def main() -> None:
    print("=" * 70)
    print("WAV binary feature extraction")
    print("=" * 70)

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Data directory: {DATA_ROOT}")
    print(f"Output directory: {OUTPUT_ROOT}")

    if not DATA_ROOT.exists():
        raise FileNotFoundError(f"Data directory not found: {DATA_ROOT}")

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_vectors: List[np.ndarray] = []
    metadata_rows = []
    csv_rows = []
    failed_rows = []

    reference_feature_names: List[str] | None = None

    total_discovered = 0
    total_success = 0

    # ========================================================
    # Iterate over source folders: leak, no_leak, noise
    # ========================================================

    for source_class, label_id in CLASS_TO_LABEL.items():
        class_directory = DATA_ROOT / source_class

        if not class_directory.exists():
            raise FileNotFoundError(f"Class directory not found: {class_directory}")

        wav_files = collect_wav_files(
            class_directory
        )

        total_discovered += len(wav_files)

        label_name = LABEL_NAMES[label_id]

        print()
        print("-" * 70)
        print(f"Source class: {source_class}")
        print(f"Binary label: {label_id} ({label_name})")
        print(f"WAV file count: {len(wav_files)}")
        print("-" * 70)

        for index, wav_path in enumerate(
            wav_files,
            start=1,
        ):
            try:
                vector, feature_names = extract_features(
                    wav_path
                )

                if reference_feature_names is None:
                    reference_feature_names = feature_names

                elif feature_names != reference_feature_names:
                    raise ValueError("Feature names are inconsistent across files")

                relative_path = wav_path.relative_to(
                    PROJECT_ROOT
                )

                all_vectors.append(vector)

                metadata_rows.append(
                    {
                        "file_path": str(relative_path),
                        "file_name": wav_path.name,
                        "source_class": source_class,
                        "label": label_name,
                        "label_id": label_id,
                    }
                )

                feature_dictionary = {
                    name: float(value)
                    for name, value in zip(
                        feature_names,
                        vector,
                    )
                }

                csv_rows.append(
                    {
                        "file_path": str(relative_path),
                        "file_name": wav_path.name,
                        "source_class": source_class,
                        "label": label_name,
                        "label_id": label_id,
                        **feature_dictionary,
                    }
                )

                total_success += 1

            except Exception as error:
                failed_rows.append(
                    {
                        "file_path": str(wav_path),
                        "source_class": source_class,
                        "label_id": label_id,
                        "error": str(error),
                    }
                )

            if (
                index % 50 == 0
                or index == len(wav_files)
            ):
                print(
                    f"\rProcessed: {index}/{len(wav_files)}",
                    end="",
                    flush=True,
                )

        print()

    if not all_vectors:
        raise RuntimeError("No audio features were extracted successfully")

    if reference_feature_names is None:
        raise RuntimeError("No feature names were generated")

    # ========================================================
    # Build feature matrix and label array
    # ========================================================

    X = np.vstack(
        all_vectors
    ).astype(np.float32)

    y = np.asarray(
        [
            row["label_id"]
            for row in metadata_rows
        ],
        dtype=np.int64,
    )

    # ========================================================
    # Save NumPy arrays
    # ========================================================

    np.save(
        OUTPUT_ROOT / "X.npy",
        X,
    )

    np.save(
        OUTPUT_ROOT / "y.npy",
        y,
    )

    # ========================================================
    # Save full feature CSV
    # ========================================================

    feature_dataframe = pd.DataFrame(
        csv_rows
    )

    feature_dataframe.to_csv(
        OUTPUT_ROOT / "features.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # ========================================================
    # Save metadata (file-to-label mapping)
    # ========================================================

    metadata_dataframe = pd.DataFrame(
        metadata_rows
    )

    metadata_dataframe.to_csv(
        OUTPUT_ROOT / "metadata.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # ========================================================
    # Save binary label definition
    # ========================================================

    label_dataframe = pd.DataFrame(
        [
            {
                "label_id": label_id,
                "label": label_name,
            }
            for label_id, label_name in LABEL_NAMES.items()
        ]
    )

    label_dataframe.to_csv(
        OUTPUT_ROOT / "label_map.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # ========================================================
    # Save source-folder to binary-label mapping
    # ========================================================

    source_class_dataframe = pd.DataFrame(
        [
            {
                "source_class": source_class,
                "label_id": label_id,
                "label": LABEL_NAMES[label_id],
            }
            for source_class, label_id in CLASS_TO_LABEL.items()
        ]
    )

    source_class_dataframe.to_csv(
        OUTPUT_ROOT / "source_class_map.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # ========================================================
    # Save feature names
    # ========================================================

    with open(
        OUTPUT_ROOT / "feature_names.txt",
        "w",
        encoding="utf-8",
    ) as file:
        for feature_name in reference_feature_names:
            file.write(feature_name + "\n")

    # ========================================================
    # Save failed file log (if any)
    # ========================================================

    failure_path = OUTPUT_ROOT / "failed_files.csv"

    if failed_rows:
        pd.DataFrame(
            failed_rows
        ).to_csv(
            failure_path,
            index=False,
            encoding="utf-8-sig",
        )
    else:
        failure_path.unlink(
            missing_ok=True
        )

    # ========================================================
    # Print summary
    # ========================================================

    print()
    print("=" * 70)
    print("Feature extraction complete")
    print("=" * 70)

    print(f"Files discovered: {total_discovered}")
    print(f"Files processed successfully: {total_success}")
    print(f"Files failed: {len(failed_rows)}")

    print()
    print(f"Feature matrix X: {X.shape}")
    print(f"Label array y: {y.shape}")
    print(f"Feature dtype: {X.dtype}")
    print(f"Label dtype: {y.dtype}")

    print()
    print("Binary label counts:")

    unique_labels, counts = np.unique(
        y,
        return_counts=True,
    )

    for label_id, count in zip(
        unique_labels,
        counts,
    ):
        label_id = int(label_id)
        label_name = LABEL_NAMES[label_id]

        print(
            f"  {label_name} ({label_id}): {count}"
        )

    print()
    print("Output files:")
    print(f"  {OUTPUT_ROOT / 'X.npy'}")
    print(f"  {OUTPUT_ROOT / 'y.npy'}")
    print(f"  {OUTPUT_ROOT / 'features.csv'}")
    print(f"  {OUTPUT_ROOT / 'metadata.csv'}")
    print(f"  {OUTPUT_ROOT / 'label_map.csv'}")
    print(f"  {OUTPUT_ROOT / 'source_class_map.csv'}")
    print(f"  {OUTPUT_ROOT / 'feature_names.txt'}")

    if failed_rows:
        print(f"  {failure_path}")

    print()
    print("First 10 feature names:")

    for name in reference_feature_names[:10]:
        print(f"  {name}")

    print()
    print("Label definition:")
    print("  0 = no_leak (non-leak)")
    print("  1 = leak")
    print()
    print("Source class merge rule:")
    print("  leak    -> 1")
    print("  no_leak -> 0")
    print("  noise   -> 0")


if __name__ == "__main__":
    main()
