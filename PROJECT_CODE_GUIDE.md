# Project Code Guide

## 1. What this project does

This repository implements the paper **"The Acoustic Fingerprint of Pipeline Leaks: Spectral–Physical Characterization and Group-Aware Calibrated Fusion for Small-Sample Leak Detection"** (Ziming Yang, submitted to ICASSP 2026).

The goal is **binary leak detection** from short acoustic recordings:
- `leak` (label `1`) = water/gas pipeline leak sound
- `no_leak` (label `0`) = non-leak sounds (includes `no_leak` and `noise` source folders)

The project is not just a classifier. It is a full research pipeline:
1. Build a fixed 212-dimensional handcrafted acoustic feature set from 1-second 8 kHz clips.
2. Create a **group-isolated** train/verification split (to avoid leakage from sliced clips of the same recording).
3. Analyze the acoustic signature (spectral/physical evidence) of leaks.
4. Select models using **training-only, group-aware out-of-fold (OOF)** evaluation.
5. Search heterogeneous fusion pairs and calibration settings (training-only).
6. Run repeated stability selection (training-only).
7. Freeze one selected protocol and evaluate it once on the fixed 200-clip verification partition.
8. Run post-freeze audits/generalization/robustness analyses (LOCO, LORO, SNR degradation, wav2vec2 baseline, calibration/fairness/negative-source/RMS audits).

## 2. How acoustic leak detection works (simple view)

A leak creates turbulent/pressure-related vibration and sound. In the recordings, leak clips tend to have different energy distribution across frequency bands and different time-frequency statistics than normal/noise clips.

The project detects this using two complementary branches:
- **Handcrafted-feature branch (RBF-SVM):** uses engineered acoustic statistics (MFCCs, log-Mel energies, spectral descriptors, RMS/ZCR). This is interpretable and strong on small data.
- **Waveform deep branch (1D CNN):** learns patterns directly from the raw 1-second waveform.
- **Calibrated fusion:** combines the two probabilities with fixed weights (`0.55 * SVM + 0.45 * CNN1D`) and a fixed threshold (`0.520`).

"Group-aware" means slices from the same original recording are never split across train/test (or across OOF folds), preventing optimistic leakage.

## 3. Repository layout

```text
acoustic-leak-fingerprint/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── prompt.md                        (task instructions; not part of research pipeline)
├── src/                             Main reproducible pipeline scripts
│   ├── check_audio.py
│   ├── extract_features.py
│   ├── make_group_split.py
│   ├── acoustic_signature.py
│   ├── band_share_contrast.py
│   ├── model_selection_oof.py       (core shared ML/deep-model definitions + OOF selection)
│   ├── fusion_pair_search.py
│   ├── stability_selection.py
│   ├── frozen_verification.py       (ONLY script that reads fixed test partition for final verification)
│   ├── fusion_pairs_verification.py
│   ├── verification_comparison_stats.py
│   ├── leave_one_condition_out.py
│   ├── leave_one_condition_out_extra.py
│   ├── leave_one_region_out.py
│   ├── snr_degradation.py
│   ├── wav2vec2_baseline.py
│   ├── w2v2_finetune_verify.py
│   ├── w2v2_verification_stats.py
│   ├── audit_calibration.py
│   ├── audit_threshold_fairness.py
│   ├── audit_negative_sources.py
│   ├── rms_audit.py
│   ├── fig_pipeline.py
│   └── fig_robustness.py
├── extras/                          Tested-and-rejected dynamic gating + diagnostics
│   ├── README.md
│   ├── snr_mechanism.py
│   ├── reliability_mechanism.py
│   ├── reliability_gate_meta_cv.py
│   ├── reliability_joint_gate_meta_cv.py
│   └── fusion_convergence_diagnostics.py
├── data/                            (not in git) raw WAVs: leak/no_leak/noise
├── features/                        (generated) X.npy, y.npy, metadata.csv, features.csv, etc.
├── train_test_data/                 (generated) 800/200 split arrays + metadata
├── results_*/                       (generated) CSV/JSON outputs per stage
├── models_frozen/ models_*/         (generated) saved model artifacts
└── figures/                         (generated) paper figures
```

## 4. End-to-end execution flow (main chain)

Run from repo root in this order (same as README):

| Step | Command | Reads | Writes | Purpose |
|---|---|---|---|---|
| 0 | `python src/check_audio.py` | `data/` | console only | Sanity-check WAV counts/durations/sample rates |
| 1 | `python src/extract_features.py` | `data/leak,no_leak,noise` | `features/` (`X.npy`,`y.npy`,`features.csv`,`metadata.csv`,`label_map.csv`,`source_class_map.csv`,`feature_names.txt`) | Build 212-d handcrafted features |
| 2 | `python src/make_group_split.py` | `features/X.npy,y.npy,metadata.csv` | `train_test_data/` | Create group-isolated 800/200 split |
| 3 | `python src/acoustic_signature.py` | `features/metadata.csv` + WAVs | `results_signature/` | Spectral-physical signature analysis (Sec. II) |
| 3b | `python src/band_share_contrast.py` | `features/metadata.csv` + WAVs | `results_signature/` | Noise-vs-no_leak band-share bootstrap contrasts |
| 4 | `python src/model_selection_oof.py` | `features/*`, `train_test_data/train_indices.npy` | `results_model_selection/` | 7-model group-aware OOF model selection (training-only) |
| 5 | `python src/fusion_pair_search.py` | model-selection OOF outputs | `results_fusion_pairs/` | 12 heterogeneous fusion pairs + nested Platt calibration |
| 6 | `python src/stability_selection.py` | training data/features + model defs | `results_stability/` | Repeated stability selection (heavy) |
| 7 | `python src/frozen_verification.py` | `features/*`, `train_test_data/*`, WAVs | `results_frozen_verification/`, `models_frozen/` | **Frozen final evaluation on fixed 200 test set (only test-reading step)** |
| 8 | `python src/leave_one_condition_out.py` | train features/WAVs + metadata | `results_loco/` | LOCO generalization |
| 8 | `python src/leave_one_region_out.py` | train features/WAVs + metadata | `results_loro/` | LORO generalization |
| 8b | `python src/leave_one_condition_out_extra.py` | train data + LOCO setup | `results_loco/` | LOCO baselines: MLP+2D CNN and fine-tuned wav2vec2 (heavy) |
| 9 | `python src/snr_degradation.py` | frozen models + test WAVs | `results_snr_degradation/` | Additive white/pink noise robustness |
| 10 | `python src/wav2vec2_baseline.py` | train/test data | `results_wav2vec2/` | Pretrained wav2vec2 baseline |
| 11 | audit scripts | frozen results/models | `results_audit_*`, `results_rms_audit/` | Calibration, threshold fairness, negative-source, RMS-only |
| 12 | `python src/fig_pipeline.py`, `python src/fig_robustness.py` | result CSVs | `figures/` | Paper figures |
| 13-16 | stats/w2v2 verify scripts | frozen + baseline outputs | `results_*_stats/`, `models_w2v2_finetuned/` | Paired stats and wav2vec2 fine-tune verification |

## 5. Core data protocol (preserved)

- Audio: **8000 Hz**, **1 second**, **8000 samples**.
- Dataset (published Zenodo): **1000 clips** = 500 leak / 386 no_leak / 114 noise.
- Binary labels: `leak -> 1`, `no_leak -> 0`, `noise -> 0`.
- Handcrafted features: **212 dimensions**.
- Split: **800 train / 200 verification**, group-isolated, seed **42**.
- Group rule: `source_class::base_recording_name` where trailing `_<digits>` slice suffix is removed.
- Frozen fusion: `p = 0.55 * p_SVM_calibrated + 0.45 * p_CNN1D`; decision threshold **0.520**.

## 6. Important script-by-script explanation

### `src/check_audio.py`
- **Role:** quick data sanity check.
- **What it does:** recursively finds WAV files in `data/leak`, `data/no_leak`, `data/noise`; prints count, sample rates, channels, subtype, duration stats.
- **Why useful:** catches missing/corrupt/unexpected audio before feature extraction.

### `src/extract_features.py`
- **Role:** builds the handcrafted feature table/matrix used by classical models and fusion.
- **Input:** WAV files under `data/`.
- **Output:** `features/X.npy` (N x 212 float32), `features/y.npy` (N int64), `features/features.csv`, `features/metadata.csv`, `features/label_map.csv`, `features/source_class_map.csv`, `features/feature_names.txt`.
- **Feature design (exact):**
  - STFT magnitude/power with `n_fft=256`, `win_length=256`, `hop_length=80`, Hann, `center=False`.
  - Log-Mel spectrogram (`n_mels=40`, `fmin=20`, `fmax=4000`, `power_to_db(ref=1.0, top_db=80)`).
  - MFCC (`n_mfcc=20`) plus delta and delta2 (librosa delta; width constrained to odd <=9 and <=frames).
  - Per-channel summary for 2D features: **mean** and **std** over time.
  - 1D spectral/time features summarized by mean/std: spectral centroid, bandwidth, rolloff(0.85), flatness, ZCR, RMS.
- **Important preprocessing:** removes DC offset (`y = y - mean(y)`), does **not** peak-normalize (preserves energy difference).

### `src/make_group_split.py`
- **Role:** creates the official train/test partition.
- **Method:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`.
- **Selection:** chooses the fold whose test fraction and leak fraction are closest to target.
- **Safety checks:** verifies no NaN/Inf, label consistency, no group overlap, full coverage, no duplicate indices.
- **Output:** train/test arrays, indices, metadata, `split_manifest.csv`, `split_summary.csv`.

### `src/model_selection_oof.py`
- **Role:** central training-only model-selection script and shared model-definition source.
- **Why important:** many later scripts import/load it dynamically (`exp11`) to reuse preprocessing, model classes, and constants.
- **Models (7):** Logistic Regression, RBF-SVM, Random Forest, MLP, 1D CNN, 2D CNN, CRNN.
- **Evaluation:** 5-fold `StratifiedGroupKFold` OOF on the 800 training samples only (never reads fixed test files).
- **Deep waveform preprocessing:** mono 8 kHz, exactly 8000 samples, DC removal, per-file peak scaling to [-1,1].
- **Deep training recipe:** AdamW (`lr=0.001`, `weight_decay=0.0001`), cosine annealing (`T_max=40`, `eta_min=1e-5`), class-balanced `BCEWithLogitsLoss(pos_weight=n_neg/n_pos)`, AMP on CUDA, grad clip 5.0, 40 epochs.
- **Selection metric order:** `oof_f1`, `oof_recall`, `oof_specificity`, `oof_roc_auc`, `oof_average_precision`.

### `src/fusion_pair_search.py`
- **Role:** training-only search over heterogeneous handcrafted+deep fusion pairs.
- **Method:** builds OOF probabilities (nested Platt calibration for SVM), evaluates 12 candidate pairs, selects threshold/weights by training OOF only.
- **Key detail:** SVM calibration is nested (OOF-of-OOF style) to avoid leakage.

### `src/stability_selection.py`
- **Role:** repeated stability audit (multiple partitions x models x folds) to justify the frozen pair choice.
- **Output:** stability summaries used to support the selected `SVM+CNN1D` fusion and median weights/threshold.

### `src/frozen_verification.py`
- **Role:** final frozen evaluation (the main reported result).
- **Strict protocol:**
  - Loads fixed 800/200 split; asserts sizes 800/200.
  - Asserts no sample-index overlap and no group overlap.
  - Trains/calibrates RBF-SVM using training-only OOF Platt scaling.
  - Trains 1D CNN on full training set for fixed 40 epochs.
  - Computes fusion `0.55*SVM + 0.45*CNN1D`, threshold `0.520`.
  - Evaluates once on fixed 200 verification samples.
  - Computes exact McNemar vs components.
- **Outputs:** `results_frozen_verification/*` and `models_frozen/*`.

### `src/fusion_pairs_verification.py`
- **Role:** evaluates 5 ablation fusion pairs (P1-P5) on the same fixed verification set.
- **Safety:** reloads/reuses frozen SVM and CNN1D artifacts and checks numerical reproducibility before proceeding.

### `src/verification_comparison_stats.py`
- **Role:** statistics-only comparison of P0 (ours) vs P1-P5.
- **Methods:** exact McNemar, group-cluster bootstrap CIs for delta F1/AUC (5000 resamples), Brier/log-loss/ECE.

### `src/acoustic_signature.py` and `src/band_share_contrast.py`
- **Role:** physical/spectral interpretation (Section II).
- **Examples of outputs:** average PSD plots, band-share boxplots, leak-vs-no_leak contrast, noise-vs-no_leak band-share contrasts with group bootstrap CIs.

### `src/leave_one_condition_out.py` / `leave_one_region_out.py` / `leave_one_condition_out_extra.py`
- **Role:** generalization/transfer tests under unseen conditions/regions.
- **Extra LOCO baselines:** MLP+2D CNN and fine-tuned wav2vec2 (`--skip-w2v2` available).

### `src/snr_degradation.py`
- **Role:** post-freeze robustness under additive white/pink noise at SNR levels 20,15,10,5,0,-5 dB (3 noise seeds each).
- **Important:** does not retrain the frozen model; it perturbs test waveforms and re-evaluates.

### `src/wav2vec2_baseline.py`, `src/w2v2_finetune_verify.py`, `src/w2v2_verification_stats.py`
- **Role:** pretrained/fine-tuned wav2vec2 baseline comparison and paired statistics.

### Audit scripts (`audit_*.py`, `rms_audit.py`)
- **Role:** post-freeze checks for calibration, threshold fairness, negative-source sensitivity, and RMS-only baseline.

### `extras/`
- **Role:** tested-and-rejected dynamic gating experiments and convergence diagnostics. Kept for verifiability; not part of main claim.

## 7. How predictions are generated (frozen model)

For a verification clip:
1. Load waveform and handcrafted features for the same clip index.
2. SVM branch: standardize features (inside saved pipeline), get decision score, convert to calibrated probability via training-fitted Platt calibrator.
3. CNN1D branch: preprocess waveform (mono/8k/8000/DC-remove/peak-scale), run CNN, sigmoid(logit).
4. Fuse: `p_fusion = 0.55 * p_svm + 0.45 * p_cnn1d`.
5. Decision: `leak` if `p_fusion >= 0.520` else `no_leak`.

## 8. How evaluation is performed

- **OOF/model selection:** group-aware CV on training partition only.
- **Final verification:** one fixed 200-sample held-out partition, evaluated once after freezing.
- **Metrics:** accuracy, precision, recall, F1, specificity, ROC-AUC, AP, Brier, log-loss, confusion counts; plus McNemar/bootstrap/ECE in stats scripts.
- **Leakage controls:** group isolation by recording id, no test tuning in frozen verification, nested calibration where needed.

## 9. Common beginner pitfalls

- Running scripts from wrong directory (run from repo root).
- Missing dataset layout under `data/`.
- Installing incompatible NumPy/SciPy versions (see `requirements.txt` warnings).
- Expecting `results_*`/`models_*` to exist before running scripts.
- Confusing `train_test_data/test_*` (fixed verification partition) with training-time CV folds.
- Thinking extras are main results (they are rejected/diagnostic analyses).
