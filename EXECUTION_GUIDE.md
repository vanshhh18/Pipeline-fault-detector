# Execution Guide

## 1. Prerequisites

- Python **3.11+** recommended.
- OS: Windows/Linux/macOS should work (scripts use `pathlib`).
- A GPU is optional. CPU works, but deep-model steps are slow.

## 2. Install dependencies

From the repository root:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Important version warnings (from project)

- `scipy` must be `<= 1.15.x` (newer versions can crash sklearn LBFGS Platt-calibration loops).
- `numpy` must be `2.2.x` (2.4.x caused crashes in this project workflow).
- `torch==2.10.0` / `torchaudio==2.10.0` were tested.
- `wav2vec2_baseline.py` downloads torchaudio WAV2VEC2_BASE weights on first run (internet needed once).

## 3. Prepare the dataset

Download the Zenodo dataset (DOI in README) and place files as:

```text
data/
  leak/     *.wav
  no_leak/  *.wav
  noise/    *.wav
```

All scripts resolve paths relative to the repository root.

## 4. Run the main pipeline (in order)

Run from the repo root:

```bash
# 0) Optional sanity check
python src/check_audio.py

# 1) Extract 212-d handcrafted features -> features/
python src/extract_features.py

# 2) Create group-isolated 800/200 split -> train_test_data/
python src/make_group_split.py

# 3) Acoustic signature analysis -> results_signature/
python src/acoustic_signature.py
python src/band_share_contrast.py

# 4) Training-only OOF model selection -> results_model_selection/
python src/model_selection_oof.py

# 5) Fusion pair search (training-only) -> results_fusion_pairs/
python src/fusion_pair_search.py

# 6) Stability selection (heavy) -> results_stability/
python src/stability_selection.py

# 7) Frozen final verification (ONLY step that reads fixed 200 test split)
python src/frozen_verification.py

# 8) Generalization
python src/leave_one_condition_out.py
python src/leave_one_region_out.py
python src/leave_one_condition_out_extra.py   # heavy; use --skip-w2v2 for partial run

# 9) SNR robustness -> results_snr_degradation/
python src/snr_degradation.py

# 10) wav2vec2 baseline -> results_wav2vec2/
python src/wav2vec2_baseline.py

# 11) Audits
python src/audit_calibration.py
python src/audit_threshold_fairness.py
python src/audit_negative_sources.py
python src/rms_audit.py

# 12) Figures -> figures/
python src/fig_pipeline.py
python src/fig_robustness.py

# 13-16) Ablation/stats/w2v2 verification
python src/fusion_pairs_verification.py
python src/verification_comparison_stats.py
python src/w2v2_finetune_verify.py
python src/w2v2_verification_stats.py
```

## 5. What gets created

- `features/` - extracted feature matrices/metadata
- `train_test_data/` - fixed train/test split
- `results_*/` - per-stage metrics/tables/JSON/CSV
- `models_frozen/`, `models_fusion_pairs/`, `models_w2v2_finetuned/` - saved models
- `figures/` - generated plots

These are generated artifacts and are git-ignored by default.

## 6. Quick verification (safe, no data needed)

Syntax check all Python files:

```bash
python -m py_compile src/check_audio.py
python -m py_compile src/extract_features.py
python -m py_compile src/make_group_split.py
# or compile all:
python -m py_compile $(Get-ChildItem src/*.py | ForEach-Object { $_.FullName })
```

On Windows PowerShell, use:

```powershell
Get-ChildItem src/*.py, extras/*.py | ForEach-Object { python -m py_compile $_.FullName }
```

## 7. Common issues

- **`FileNotFoundError` for data/features/results:** run prerequisite steps first.
- **SciPy/NumPy crash in calibration loops:** use pinned versions from `requirements.txt`.
- **`wav2vec2` download fails:** ensure internet access or use cached torch hub/torchaudio weights.
- **Slow runs:** steps 6, 8b, 10, 15 are compute-heavy; GPU helps.
- **Different results after changing constants:** do not do this if you want to reproduce the paper protocol.

## 8. Recommended beginner reading order

1. `PROJECT_CODE_GUIDE.md`
2. `src/extract_features.py`
3. `src/make_group_split.py`
4. `src/model_selection_oof.py`
5. `src/frozen_verification.py`
6. `ML_CONCEPTS.md`
