"""
Acoustic Leak Fingerprint — Streamlit Frontend

A clean, professional web UI for leak detection using the original
trained RBF-SVM + 1D CNN fusion model from the Acoustic Leak Fingerprint project.

Run:  streamlit run app.py   (from repo root)
"""

import sys
import importlib.util
import tempfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure the repo's `src/` folder is on the Python path so that the original
# feature-extraction and model-definition code can be imported without
# altering the shipped source files.
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import joblib
import torch
import numpy as np
import soundfile as sf
import librosa
import matplotlib.pyplot as plt
import streamlit as st

# ---------------------------------------------------------------------------
# Load the original project modules (read-only — we never modify these files)
# ---------------------------------------------------------------------------
# extract_features.extract_features(wav_path) -> (vector_212, names_list)
spec_fe = importlib.util.spec_from_file_location(
    "extract_features", str(_SRC_DIR / "extract_features.py")
)
ef = importlib.util.module_from_spec(spec_fe)
spec_fe.loader.exec_module(ef)

# model_selection_oof.CNN1D, load_one_waveform, etc.
spec_mso = importlib.util.spec_from_file_location(
    "model_selection_oof", str(_SRC_DIR / "model_selection_oof.py")
)
exp11 = importlib.util.module_from_spec(spec_mso)
spec_mso.loader.exec_module(exp11)

CNN1D = exp11.CNN1D
load_one_waveform = exp11.load_one_waveform

# Constants from the original pipeline
TARGET_SR = int(exp11.SAMPLE_RATE)          # 8000 Hz
TARGET_SAMPLES = int(exp11.NUM_SAMPLES)      # 8000 samples (1 second)

# ---------------------------------------------------------------------------
# Model paths (expected inside `model/` next to this script)
# ---------------------------------------------------------------------------
MODEL_DIR = Path(__file__).resolve().parent / "model"

SVM_PATH = MODEL_DIR / "rbf_svm_full_train.joblib"
CALIBRATOR_PATH = MODEL_DIR / "rbf_svm_platt_calibrator_training_oof.joblib"
CNN1D_PATH = MODEL_DIR / "cnn1d_full_train_final.pt"

# ---------------------------------------------------------------------------
# Load models once (cached by Streamlit)
# ---------------------------------------------------------------------------
@st.cache_resource
def _load_models():
    svm = joblib.load(SVM_PATH)
    calibrator = joblib.load(CALIBRATOR_PATH)
    ckpt = torch.load(CNN1D_PATH, map_location="cpu")
    cnn = CNN1D()
    cnn.load_state_dict(ckpt["state_dict"])
    cnn.eval()
    return svm, calibrator, cnn


svm, calibrator, cnn = _load_models()

# ---------------------------------------------------------------------------
# Helper functions — mirror the original frozen_verification.py logic
# ---------------------------------------------------------------------------
SVM_WEIGHT = 0.55
CNN1D_WEIGHT = 0.45
FUSION_THRESHOLD = 0.520


def prepare_audio_for_inference(src_path: Path, target_sr: int = TARGET_SR, target_samples: int = TARGET_SAMPLES) -> tuple[Path, dict]:
    """
    Prepare an uploaded audio file for the original inference pipeline.

    - Reads the file with librosa (supports WAV/MP3 and other formats).
    - Converts to mono.
    - Resamples to 8000 Hz when the input sample rate differs.
    - Preserves the original duration by resampling the full waveform (no trimming).
    - Pads or crops to exactly 1 second (8000 samples) to match the training clips.
    - Writes a temporary 8 kHz mono WAV and returns its path plus metadata.

    This does NOT change feature definitions, model weights, fusion weights, or threshold.
    """
    if not src_path.exists():
        raise FileNotFoundError(f"Audio file not found: {src_path}")

    # librosa.load handles WAV/MP3/FLAC etc., converts to mono, and can resample.
    # We load at native sr first to know the original rate, then resample if needed.
    try:
        y, orig_sr = librosa.load(str(src_path), sr=None, mono=True, dtype=np.float32)
    except Exception as e:
        raise ValueError(f"Could not read audio file '{src_path.name}': {e}") from e

    if y.size == 0:
        raise ValueError("Audio file is empty or contains no samples.")

    if not np.all(np.isfinite(y)):
        raise ValueError("Audio contains NaN or infinite values.")

    orig_duration = float(y.size) / float(orig_sr)

    # Resample to exactly 8000 Hz if needed (preserves duration).
    if orig_sr != target_sr:
        y = librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr)
        y = np.asarray(y, dtype=np.float32)

    # Match the fixed 1-second clip length used during training.
    if y.size < target_samples:
        y = np.pad(y, (0, target_samples - y.size), mode="constant")
    elif y.size > target_samples:
        y = y[:target_samples]

    # Write a clean 8 kHz mono WAV for the original pipeline functions.
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()
    sf.write(tmp_path, y, target_sr, subtype="PCM_16")

    meta = {
        "original_sr": int(orig_sr),
        "target_sr": int(target_sr),
        "original_duration_sec": orig_duration,
        "processed_duration_sec": float(len(y)) / float(target_sr),
        "original_samples": int(y.size) if orig_sr == target_sr else None,
        "resampled": bool(orig_sr != target_sr),
    }
    return tmp_path, meta


def compute_svm_probability(audio_path: Path) -> float:
    """Return the calibrated SVM probability for one WAV file."""
    vec, _ = ef.extract_features(audio_path)          # shape (212,)
    scaler = svm.named_steps["scaler"]
    clf = svm.named_steps["classifier"]
    Xs = scaler.transform(vec.reshape(1, -1))
    score = float(np.asarray(clf.decision_function(Xs), dtype=np.float64))
    prob = float(calibrator.predict_proba(np.asarray(score).reshape(-1, 1))[:, 1][0])
    return prob


def compute_cnn1d_probability(audio_path: Path) -> float:
    """Return the 1D-CNN probability for one WAV file."""
    waveform = load_one_waveform(audio_path)          # torch.Tensor [1, 8000]
    x = waveform.unsqueeze(1).to(torch.device("cpu"))  # [1, 1, 8000]
    with torch.no_grad():
        logits = cnn(x)
        prob = float(torch.sigmoid(logits).float().cpu().numpy()[0])
    return prob


def compute_fusion(svm_prob: float, cnn_prob: float) -> tuple[float, str]:
    """Fuse the two probabilities with the original weights and threshold."""
    final = SVM_WEIGHT * svm_prob + CNN1D_WEIGHT * cnn_prob
    label = "LEAK" if final >= FUSION_THRESHOLD else "NO LEAK"
    return final, label


# ---------------------------------------------------------------------------
# Streamlit app
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="Acoustic Leak Detector",
        page_icon="🔊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("🔊 Acoustic Leak Detection")
    st.caption(
        "Original research pipeline — pretrained RBF-SVM + 1D CNN fusion, "
        "τ = 0.520"
    )

    st.sidebar.header("ℹ️ About")
    st.sidebar.info(
        "This app runs the **original** trained models from the *Acoustic Leak "
        "Fingerprint* project. No source files are modified; only the three "
        "model artefacts in `model/` are loaded and used for inference."
    )

    st.sidebar.header("📁 Upload audio")
    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=["wav", "mp3"],
        help="Upload a WAV or MP3 file. If the sample rate is not 8 kHz, "
        "the app will resample it to 8 kHz before prediction (original "
        "pipeline requires 8000 Hz).",
    )

    if uploaded_file is not None:
        # ------------------------------------------------------------------
        # Save uploaded bytes to a temporary file (preserve original suffix
        # so librosa can detect format like .mp3).
        # ------------------------------------------------------------------
        suffix = Path(uploaded_file.name).suffix.lower() or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(uploaded_file.getbuffer())
            raw_path = Path(tmp.name)

        prepared_path = None
        try:
            # ------------------------------------------------------------------
            # 1️⃣  Prepare audio: mono + resample to 8000 Hz + fixed length
            # ------------------------------------------------------------------
            prepared_path, meta = prepare_audio_for_inference(raw_path)

            st.subheader("📡 Uploaded audio")
            st.write(f"**File:** `{uploaded_file.name}`")
            if meta["resampled"]:
                st.info(
                    f"Input sample rate was {meta['original_sr']} Hz — "
                    f"resampled to {meta['target_sr']} Hz for inference "
                    f"(original duration {meta['original_duration_sec']:.3f} s preserved)."
                )
            else:
                st.caption(f"Sample rate: {meta['original_sr']} Hz (matches pipeline).")

            # Play the prepared (8 kHz) audio
            st.audio(str(prepared_path), format="audio/wav")

            # Waveform plot of the prepared signal
            fig, ax = plt.subplots(figsize=(6, 2))
            data, sr = sf.read(prepared_path, dtype="float32")
            if data.ndim == 2:
                data = np.mean(data, axis=1)
            time_axis = np.linspace(0, len(data) / sr, len(data))
            ax.plot(time_axis, data, color="#0066cc")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Amplitude")
            ax.set_title("Waveform (prepared, 8 kHz mono)")
            st.pyplot(fig, clear_figure=True)

            # ------------------------------------------------------------------
            # 2️⃣  Run predictions on the prepared 8 kHz WAV
            # ------------------------------------------------------------------
            st.subheader("🔍 Prediction results")
            with st.spinner("Computing predictions …"):
                svm_prob = compute_svm_probability(prepared_path)
                cnn_prob = compute_cnn1d_probability(prepared_path)
                final_prob, label = compute_fusion(svm_prob, cnn_prob)

            # ------------------------------------------------------------------
            # 3️⃣  Display the results
            # ------------------------------------------------------------------
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("SVM probability", f"{svm_prob:.4f}")
            with col2:
                st.metric("CNN1D probability", f"{cnn_prob:.4f}")
            with col3:
                st.metric("Final fused probability", f"{final_prob:.4f}")

            if label == "LEAK":
                st.error(f"🔴 **Prediction: {label}**")
            else:
                st.success(f"🟢 **Prediction: {label}**")

            st.caption(
                f"Fusion rule: 0.55 × SVM + 0.45 × CNN1D  •  "
                f"Decision threshold: 0.520"
            )

        except Exception as e:
            st.error(f"❌ Error processing the audio file: {e}")
        finally:
            # Clean up temporary files
            for p in (raw_path, prepared_path):
                try:
                    if p is not None:
                        Path(p).unlink(missing_ok=True)
                except Exception:
                    pass


if __name__ == "__main__":
    main()
