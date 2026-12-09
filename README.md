# Acoustic Leak Fingerprint Detection

### An AI-Based Pipeline Leakage Detection System Using Acoustic Signals

## 1. Project Overview

Pipeline leakage is a serious problem that can lead to resource loss, environmental damage, and safety hazards. Traditional inspection methods may require manual monitoring and regular physical inspections.

**Acoustic Leak Fingerprint Detection** is a machine learning and deep learning-based project that analyzes acoustic signals to identify potential pipeline leaks.

The system uses audio recordings collected from pipeline conditions and analyzes their acoustic characteristics to classify them as:

- **LEAK** – Acoustic patterns indicate a potential pipeline leak.
- **NO LEAK** – Acoustic patterns do not indicate a pipeline leak.

The project combines a Support Vector Machine (SVM) and a 1D Convolutional Neural Network (CNN1D) to make predictions.

## 2. Objectives

- Develop an AI-based approach for detecting pipeline leaks through acoustic signals.
- Extract meaningful acoustic features from audio recordings.
- Train machine learning and deep learning models.
- Combine predictions from multiple models to improve detection.
- Develop a simple Streamlit interface for testing audio recordings.
- Demonstrate how AI can support pipeline monitoring systems.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical operations |
| Pandas | Data handling |
| Librosa | Audio processing |
| Scikit-learn | SVM and model evaluation |
| PyTorch | CNN1D implementation |
| Joblib | Saving and loading trained models |
| Streamlit | Frontend application |
| Matplotlib | Data visualization |

## 4. Dataset

The project uses an acoustic pipeline dataset containing approximately 1,000 audio recordings.

| Category | Number of recordings |
|---|---:|
| Leak | 500 |
| No Leak | 386 |
| Noise | 114 |
| **Total** | **1,000** |

Dataset source:

[Zenodo – Acoustic Pipeline Leak Dataset](https://doi.org/10.5281/zenodo.18631450)

The original dataset contains three categories. For binary classification, the project maps:

- Leak → 1
- No Leak → 0
- Noise → 0

## 5. System Specifications

The original research pipeline uses the following configuration:

- Audio sampling rate: 8,000 Hz
- Audio duration: 1 second
- Feature extraction: 212 acoustic features
- Data splitting: Group-isolated training and testing
- Random seed: 42
- Training samples: 800
- Testing samples: 200

The test set contains 100 leak samples and 100 non-leak samples.

## 6. Model Architecture

The system uses two models.

### A. Support Vector Machine (SVM)

The SVM model uses an RBF kernel to classify acoustic features.

The pipeline includes:
- Feature standardization
- RBF kernel classification
- Class balancing
- Platt probability calibration using training-only out-of-fold predictions

### B. Convolutional Neural Network (CNN1D)

The CNN1D model learns patterns from acoustic feature sequences and produces a leak probability.

It is trained using PyTorch with the AdamW optimizer.

### C. Weighted Fusion

The predictions from both models are combined using weighted fusion.

**Fusion formula:**

`Final Probability = (0.55 × SVM Probability) + (0.45 × CNN1D Probability)`

The final decision uses a threshold of 0.520:

- Probability ≥ 0.520 → LEAK
- Probability < 0.520 → NO LEAK

## 7. Project Workflow

1. Collect acoustic audio recordings.
2. Validate audio files.
3. Preprocess audio recordings.
4. Extract 212 acoustic features.
5. Split the dataset using group isolation.
6. Train the SVM model.
7. Train the CNN1D model.
8. Combine predictions using weighted fusion.
9. Evaluate the trained models.
10. Upload audio through the Streamlit application.
11. Display the final leak detection result.

## 8. Trained Model Files

The trained model files are stored in the project's `model/` directory:

```text
model/
├── cnn1d_full_train_final.pt
├── rbf_svm_full_train.joblib
└── rbf_svm_platt_calibrator_training_oof.joblib
```

These files are used by the inference application.

**Note:** The original preprocessing, feature extraction, and CNN1D architecture code are also required for correct model inference.

## 9. Installation and Setup

Clone the repository:

```bash
git clone https://github.com/Steven-Yang05/acoustic-leak-fingerprint.git
cd acoustic-leak-fingerprint
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux/macOS:**
```bash
source venv/bin/activate
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

## 10. Running the Streamlit Application

Start the application using:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

Upload a supported audio recording to test the detection system.

The application is designed to display:
- Uploaded audio information
- Audio playback
- SVM probability
- CNN1D probability
- Final leak probability
- Final classification result

Audio is expected to follow the original pipeline's 8 kHz, 1-second input specification. Uploaded audio with a different sample rate should be resampled before inference.

## 11. Evaluation

The project uses a separate group-isolated test set to evaluate model performance.

Important evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

Actual evaluation results should be added here after verifying the final test report.

## 12. Future Scope

- Real-time pipeline acoustic monitoring.
- Integration with IoT-based acoustic sensors.
- Deployment on edge devices.
- Testing with larger and more diverse datasets.
- Leak localization using multiple acoustic sensors.
- Integration with industrial pipeline monitoring systems.

## 13. Limitations

- The current project uses a limited research dataset.
- Performance in real industrial environments requires further validation.
- Noise, sensor placement, and pipeline conditions may affect predictions.
- The system is a research prototype and should not replace certified industrial leak-detection and safety systems.

## 14. Academic Project Information

**Project Title:** Acoustic Leak Fingerprint Detection

**Project Domain:** Artificial Intelligence and Machine Learning

**Application Area:** Pipeline Monitoring and Leak Detection

**Project Type:** Final Year College Project

---

*This project is developed for academic and research demonstration purposes.*