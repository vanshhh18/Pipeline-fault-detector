# ML Concepts (Beginner-Friendly)

This file explains the main machine-learning and signal-processing ideas used in this project, based on the actual code.

## 1. Acoustic signal processing

A microphone records pressure changes over time. In this project, each sample is a 1-second acoustic clip sampled at 8000 Hz (8000 numbers per second). Leak sounds often have characteristic energy patterns caused by fluid escaping and vibrating pipe/material structures.

## 2. Digital audio signal

A digital audio signal is a sequence of amplitude values:
- `x[n]` is the amplitude at sample `n`.
- Sampling rate `fs = 8000 Hz` means 8000 samples represent 1 second.
- In this project, clips are expected to be exactly 8000 samples.

## 3. Sampling frequency

Sampling frequency (sample rate) is how many measurements are taken per second.
- Higher rate captures higher frequencies.
- Nyquist rule: maximum representable frequency is `fs/2 = 4000 Hz` here.
- This matches the code (`EXPECTED_SAMPLE_RATE = 8000`, `FMAX = 4000.0`).

## 4. FFT and frequency-domain analysis

FFT (Fast Fourier Transform) converts time-domain signal into frequency components.

Why useful: leaks may not be obvious from raw waveform amplitude alone, but they can show stronger/weaker energy in specific frequency ranges.

In code (`extract_features.py`):
- STFT (short-time Fourier transform) uses `n_fft=256`, `win_length=256`, `hop_length=80`, Hann window, `center=False`.
- STFT computes FFT on short overlapping windows, giving a time-frequency view.

## 5. Spectrogram

A spectrogram shows how frequency energy changes over time (time on x-axis, frequency on y-axis, color = energy).

This project uses:
- **STFT magnitude/power** (`|STFT|`, `|STFT|^2`)
- **Log-Mel spectrogram** (Mel-scaled frequency bands, converted to dB)
- **2D CNN/CRNN inputs** built from log-Mel style representations (see `model_selection_oof.py`)

## 6. Acoustic feature extraction

Feature extraction turns raw audio into numbers a model can learn from.

The project uses a fixed 212-dimensional handcrafted vector per clip (`extract_features.py`):

| Feature group | How computed | Size |
|---|---:|---:|
| MFCC mean/std | 20 MFCCs x (mean,std) | 40 |
| MFCC delta mean/std | first derivative of MFCCs | 40 |
| MFCC delta2 mean/std | second derivative | 40 |
| Log-Mel mean/std | 40 Mel bands x (mean,std) | 80 |
| Spectral centroid mean/std | center of spectral mass | 2 |
| Spectral bandwidth mean/std | spread around centroid | 2 |
| Spectral rolloff mean/std | freq below 85% energy | 2 |
| Spectral flatness mean/std | noise-like vs tonal | 2 |
| Zero-crossing rate mean/std | sign changes in waveform | 2 |
| RMS mean/std | signal energy | 2 |
| **Total** |  | **212** |

Important detail: DC offset is removed, but peak normalization is **not** applied in feature extraction to preserve energy differences.

## 7. The 212-dimensional feature set

Each WAV becomes one row with 212 columns. This fixed size makes classical ML models (SVM, Logistic Regression, Random Forest, MLP) easy to train and compare. The exact column names are saved to `features/feature_names.txt`.

## 8. Support Vector Machine (SVM)

An SVM finds a decision boundary that separates classes with a margin.
- **RBF-SVM** (used as the frozen handcrafted branch) can model non-linear boundaries.
- In this project (`model_selection_oof.py`), RBF-SVM is built as:
  - `StandardScaler()` + `SVC(C=10.0, gamma="scale", kernel="rbf", class_weight="balanced", probability=False, random_state=42, cache_size=1000)`
- Scores come from decision function; probabilities are obtained by Platt calibration (logistic regression on OOF scores) in frozen verification.

Why good here: strong performance on small/medium tabular feature sets.

## 9. One-dimensional CNN (1D CNN)

A 1D CNN learns local temporal patterns directly from waveform samples.
- Input: raw waveform tensor `[1, 8000]`.
- Uses Conv1d layers, batch norm, ReLU, pooling, global average pooling, dropout, linear output.
- Output is a logit; sigmoid converts it to leak probability.

In this project, the 1D CNN is the frozen deep branch fused with RBF-SVM.

## 10. Model fusion

Fusion combines probabilities from different models.

Frozen fusion (actual):
```text
p_fusion = 0.55 * p_SVM_calibrated + 0.45 * p_CNN1D
```
Decision rule:
```text
predict leak if p_fusion >= 0.520 else no_leak
```

Why fuse: handcrafted SVM and waveform CNN may make different mistakes; weighted combination can be more reliable.

## 11. Group-aware data splitting

A single original recording may be sliced into multiple clips (`xxx.wav`, `xxx_1.wav`, ...). If slices from the same recording go to both train and test, the model can "recognize" the recording instead of learning leak patterns (data leakage).

This project prevents that by grouping:
```text
group_id = source_class::base_recording_name
```
where trailing `_<digits>` is removed from filename stem. All clips in a group stay in the same split/fold.

## 12. Cross-validation

Cross-validation evaluates models by training/validating on multiple folds.
This project uses **StratifiedGroupKFold** (5 folds):
- Stratified: keeps class ratio similar across folds.
- Group-aware: keeps recording groups intact.

Used for training-only model selection and OOF probability generation.

## 13. Calibration

A model score/probability is calibrated when predicted confidence matches observed frequency (e.g., predictions around 0.8 are correct ~80% of the time).

The frozen SVM uses **Platt scaling**:
- collect OOF decision scores on training folds,
- fit `LogisticRegression(C=1e6, solver="lbfgs")` to map score -> probability,
- then refit SVM on full training set and apply calibrator.

This is done with training-only OOF data (no test leakage).

## 14. Decision thresholds

A probability is converted to a class by threshold `tau`:
- if `p >= tau` -> leak
- else -> no_leak

Default 0.5 is not always best. This project freezes the final fusion threshold at **0.520** (selected during training-side protocol, then fixed).

## 15. Noise robustness

Robustness tests check performance when audio is corrupted.
`snr_degradation.py` adds white/pink noise at SNR levels 20,15,10,5,0,-5 dB (3 seeds) to fixed test waveforms and evaluates the already-frozen model (no retraining).

## 16. Generalization testing

Generalization means performance on unseen conditions/groups.
- **LOCO** (Leave-One-Condition-Out): hold out a condition.
- **LORO** (Leave-One-Region-Out): hold out a region.
These test transfer beyond the exact training distribution.

## 17. Confusion matrix and evaluation metrics

Confusion matrix counts:
- TP: leak correctly predicted as leak
- TN: no-leak correctly predicted as no-leak
- FP: no-leak predicted as leak (false alarm)
- FN: leak predicted as no-leak (missed leak)

Metrics used:
- Accuracy = (TP+TN)/(TP+TN+FP+FN)
- Precision = TP/(TP+FP)
- Recall (sensitivity) = TP/(TP+FN)
- Specificity = TN/(TN+FP)
- F1 = harmonic mean of precision and recall
- ROC-AUC = ranking quality across thresholds
- AP (average precision) = precision-recall summary
- Brier score = mean squared error of probabilities
- Log loss = penalizes confident wrong probabilities
- ECE = calibration gap (in stats scripts)
