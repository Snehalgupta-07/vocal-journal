# Comparative Analysis of Speech Emotion Recognition Using Zero-Shot Learning, Classical Machine Learning, and Fine-Tuned Speech Representations

**Student:** Snehal Gupta  
**Institution:** Indian Institute of Information Technology Allahabad  
**Roll Number:** IIT2023169  

---

## Run Vocal Journal

Vocal Journal turns the speech emotion classifier into a personal check-in app. Each account has its own timeline and 7- and 30-day trends. The Benchmarks page shows overall and per-emotion results from the three models on the shared test set, along with the fine-tuned model’s gains in percentage points.

Try the [hosted Vocal Journal demo](https://vocal-journal.up.railway.app/). Check-in and Benchmarks are available to guests. Journal uses a personal account.

The source repository includes model configurations. To run inference locally, use Notebook 06 to train a checkpoint and place its `model.safetensors` at `saved_models/wav2vec2_final_model/model.safetensors` before starting the app.

From the project root on Windows, use Python 3.11 to set up and start the app:

```powershell
py -3.11 -m venv frontend/.venv
.\frontend\.venv\Scripts\python.exe -m pip install -r frontend/requirements.txt
.\frontend\.venv\Scripts\python.exe frontend/app.py
```

Open [Vocal Journal on localhost](http://localhost:8765) and allow microphone access on your first check-in. A check-in lasts up to five seconds. As a guest, you can see the scores and replay the current clip in your browser. Open **Journal** to sign in or create an account. Signed-in check-ins save their timestamps and seven scores. Select **Keep audio for journal playback** before recording if you want to replay a clip later. Open a timeline entry to add a note or delete it.

The app runs the saved Wav2Vec 2.0 checkpoint locally and keeps journal data in `frontend/data/vocal_journal.sqlite3`. Its model scores describe patterns learned from acted speech. On subsequent launches, run only the final command. Press Ctrl+C in the server terminal to stop the app.

## Host Vocal Journal

The root Dockerfile packages the frontend, Python inference service, and benchmark metrics. Local Docker builds can include the saved checkpoint. Railway uploads exclude the checkpoint to fit the source upload limit. The Railway service reads `/data/model.safetensors` from its persistent volume through `VOCAL_JOURNAL_MODEL_DIR=/data` and verifies it against `VOCAL_JOURNAL_CHECKPOINT_SHA256`. The source upload excludes local journals, virtual environments, and raw research data.

Provide the public HTTPS address as `VOCAL_JOURNAL_ORIGIN` without a trailing slash. On Railway, the app uses the service's `RAILWAY_PUBLIC_DOMAIN` by default. The service listens on the host's `PORT`, with 8765 as its default, and serves a readiness check at `/healthz`. Run one instance behind an HTTPS proxy and mount a persistent volume at `/data` for the SQLite journal. If Railway mounts the volume as root, set `RAILWAY_RUN_UID=0`. The container gives UID 10001 access to the journal before dropping privileges and starting the app.

## Project Overview

Speech Emotion Recognition (SER) is the computational task of identifying affective human psychological states directly from vocal acoustic signals. Because emotional expression in speech interacts complexly with speaker anatomy, phonetic content, pitch, and recording environments, building models that generalize beyond training speakers remains a central challenge in speech processing.

This project investigates and systematically compares three distinct machine learning paradigms for seven-class vocal affect classification across an aggregated multi-corpus benchmark:
1. **Zero-Shot Multi-Modal Inference:** Pretrained Contrastive Language-Audio Pretraining (LAION CLAP) evaluated without in-domain fine-tuning.
2. **Supervised Classical Machine Learning:** 246-dimensional domain-expert acoustic features (MFCCs, velocity, acceleration, energy, zero-crossing rate, and spectral centroid) paired with an RBF Support Vector Machine.
3. **Supervised Deep Transfer Learning:** End-to-end acoustic fine-tuning of a pretrained self-supervised speech representation model (`facebook/wav2vec2-base`).

All three approaches are evaluated across the same seven canonical emotion classes—**angry**, **disgusted**, **fearful**, **happy**, **neutral**, **sad**, and **surprised**—under a strictly enforced speaker-disjoint data split to measure true out-of-sample emotional generalization.

---

## Dataset

The experimental dataset is derived from the open-access [Kaggle Audio Emotions dataset](https://www.kaggle.com/datasets/uldisvalainis/audio-emotions), which consolidates four established speech emotion corpora:
- **CREMA-D:** 7,442 recordings across 91 actors (48 male, 43 female) of diverse ethnic backgrounds vocalizing standardized sentences.
- **TESS:** 2,799 recordings from two female actors (younger and older) vocalizing carrier phrases in sound-attenuated conditions.
- **RAVDESS:** 2,068 recordings from 24 professional North American actors (12 male, 12 female) reciting statements across two emotional intensities.
- **SAVEE:** 480 recordings from 4 British male actors reciting TIMIT sentences in an anechoic chamber.

### Validated Dataset Statistics
Following automated filesystem auditing, zero-byte file removal, and ground-truth filename regex parsing:
- **Total Valid Recordings:** 12,789 pristine audio files
- **Tracked Speaker Entities:** 118 speaker partitions representing 121 biological actors
- **Training Set:** 8,800 recordings (68.81%) across 86 speaker entities
- **Development Set:** 1,745 recordings (13.64%) across 21 speaker entities
- **Held-Out Test Set:** 2,244 recordings (17.55%) across 11 speaker entities
- **Emotion Class Distribution:**
  - `angry`: 2,107 clips (16.48%)
  - `fearful`: 2,107 clips (16.48%)
  - `happy`: 2,107 clips (16.48%)
  - `sad`: 2,107 clips (16.48%)
  - `disgusted`: 1,923 clips (15.04%)
  - `neutral`: 1,786 clips (13.97%)
  - `surprised`: 652 clips (5.10%) — **Minority Class**

### Speaker-Disjoint Splitting Methodology & Constraints
To eliminate **speaker identity leakage** (where classifiers memorize speaker vocal timbre rather than learning emotional prosody), all recordings from any given speaker entity are assigned exclusively to a single partition ($S_{\text{train}} \cap S_{\text{dev}} \cap S_{\text{test}} = \emptyset$).

The dataset structure introduces three documented physical constraints:
1. **TESS Indivisibility:** TESS contains only two actresses (1,399 clips each). To evaluate out-of-sample generalization to an unseen TESS actress, `TESS_OAF` is allocated to Training and `TESS_YAF` to Testing, leaving Development with 0 TESS recordings.
2. **SAVEE Anonymity:** Actor initials were stripped in this Kaggle compilation. All 480 recordings are conservatively tracked under `SAVEE_UNKNOWN_GROUP` and kept 100% in Training to avoid unverified split leakage.
3. **Surprised Class Imbalance:** CREMA-D (58.19% of the corpus) did not record the surprised emotion. Surprised relies exclusively on TESS (400), RAVDESS (192), and SAVEE (60), creating a 3.23:1 class imbalance ratio ($2,107 / 652$) that mandates **Macro-Averaged F1** as the primary evaluation metric.

---

## Approaches Implemented

### 1. LAION CLAP (Zero-Shot)
- **Model Checkpoint:** `laion/clap-htsat-unfused` (153.2M parameters).
- **Architecture:** Hierarchical Token-Semantic Audio Transformer (HTSAT) audio encoder operating natively at 48,000 Hz, paired with a RoBERTa text encoder producing normalized 512-dimensional shared embeddings.
- **Classification Protocol:** Zero task-specific training. Classification is performed via cosine similarity between audio embeddings and natural language text prompt formulations (e.g., `"A person speaking with an {emotion} tone of voice"`), calibrated with CLAP's learned temperature parameter.

### 2. Classical Machine Learning (MFCC + SVM)
- **Feature Representation (246 Dimensions):** Audio is standardized to 16,000 Hz mono PCM. Frame-level acoustic features are extracted and summarized across time using utterance-level mean and standard deviation:
  - 40 Mel-Frequency Cepstral Coefficients (MFCCs) $\times 2 = 80$ features
  - Delta MFCCs ($\Delta$, velocity) $\times 2 = 80$ features
  - Delta-Delta MFCCs ($\Delta^2$, acceleration) $\times 2 = 80$ features
  - Root-Mean-Square (RMS) Energy (loudness) $\times 2 = 2$ features
  - Zero-Crossing Rate (ZCR) (noisiness/harshness) $\times 2 = 2$ features
  - Spectral Centroid (vocal brightness) $\times 2 = 2$ features
- **Classifier:** Support Vector Machine with Radial Basis Function (RBF) kernel and Platt scaling (`probability=True`).
- **Optimization:** Encapsulated in a `scikit-learn` `Pipeline` with `StandardScaler` fit strictly on Training data. Hyperparameters ($C=1.0, \gamma=\text{'scale'}$) were selected exclusively on Development set Macro F1.

### 3. Fine-Tuned Speech Representation (Wav2Vec 2.0)
- **Pretrained Backbone:** Meta's `facebook/wav2vec2-base` (95M parameters, self-supervised on 960 hours of unlabelled LibriSpeech).
- **Layer Freezing Strategy:** The 7-layer temporal convolutional feature encoder (~4.2M parameters) is frozen via `model.freeze_feature_encoder()` to preserve general low-level acoustic primitives, halve backpropagation memory overhead, and prevent overfitting.
- **Trainable Architecture:** The 12-layer Transformer encoder (12 attention heads, ~86.2M parameters) is fine-tuned alongside a newly initialized classification head (`Wav2Vec2ClassificationHead`, ~198.9K parameters) consisting of frame-level mean pooling, dense projection ($768 \rightarrow 256$) with non-linear activation, and final 7-class linear projection ($256 \rightarrow 7$).
- **Efficiency & Collation:** Dynamic batch padding scales sequences strictly to the maximum duration within each mini-batch, conserving VRAM. Optimized using FP16 mixed precision and gradient checkpointing.

---

## Experimental Results

All three models were evaluated on the identical held-out Test set (2,244 recordings across 11 unseen speaker entities).

| Model / Paradigm | Accuracy | Macro Precision | Macro Recall | Macro F1 (Primary) | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LAION CLAP (Zero-Shot)** | 27.45% | 54.73% | 26.77% | **17.22%** | 17.48% |
| **MFCC + SVM (Classical ML)** | 44.83% | 48.19% | 43.85% | **43.08%** | 43.46% |
| **Wav2Vec 2.0 (Fine-Tuned)** | **81.60%** | **83.02%** | **82.25%** | **82.32%** | **81.61%** |

### Key Observations
1. **Zero-Shot Limitations:** CLAP achieves 27.45% accuracy (above 14.28% chance baseline), reliably distinguishing coarse high-arousal from low-arousal states, but suffers severe confusion between same-arousal opposing-valence emotions (e.g., Angry vs. Happy).
2. **Supervised Feature Extraction:** MFCC + SVM substantially improves Macro F1 to 43.08% (+25.86% over CLAP), confirming the benefit of in-domain training, though static frame-level averaging loses continuous prosodic temporal dynamics.
3. **End-to-End Representation Learning:** Fine-tuned Wav2Vec 2.0 establishes the strongest benchmark across all metrics (81.60% accuracy, 82.32% Macro F1), demonstrating that self-attention layers successfully model temporal emotional contours on unseen speakers.

---

## Repository Structure

```
Vocal_Journal/
├── 01_Dataset_Preparation.ipynb    # Ingestion via KaggleHub, regex parsing & SAVEE bug fix
├── 02_EDA.ipynb                    # Exploratory data analysis, distributions & acoustic plots
├── 03_Data_Splitting.ipynb         # Speaker-disjoint partitioning
├── 04_ZeroShot.ipynb               # LAION CLAP zero-shot evaluation & prompt optimization
├── 05_MFCC_SVM.ipynb               # 246D feature extraction, SVM training & hyperparameter tuning
├── 06_Wav2Vec2_FineTuning.ipynb    # Wav2Vec 2.0 fine-tuning, evaluation & benchmark scorecard
├── metadata/
│   ├── audio_emotions_metadata.csv # Master clean dataset metadata (12,789 recordings)
│   ├── train_metadata.csv          # Training partition metadata (8,800 recordings)
│   ├── dev_metadata.csv            # Development partition metadata (1,745 recordings)
│   └── test_metadata.csv           # Held-out test partition metadata (2,244 recordings)
├── results/
│   ├── eda_results/                # EDA summary JSON and statistical figures
│   ├── clap_results/               # Zero-shot CLAP metrics, confusion matrix & predictions
│   ├── svm_results/                # SVM metrics, confusion matrix & predictions
│   └── wav2vec2_results/           # Wav2Vec 2.0 loss curves, metrics, CM & comparison scorecard
├── saved_models/
│   └── wav2vec2_final_model/       # Wav2Vec 2.0 model and preprocessor configurations
├── frontend/                       # Voice check-in, account, and journal app
├── requirements.txt                # App and notebook dependencies
├── deliverables/
│   ├── Final_Research_Report.pdf   # 14-page comprehensive academic research report
│   ├── report/                     # Final research report LaTeX source and figures
│   ├── EDA_Report.pdf              # 5-page dedicated Exploratory Data Analysis report
│   └── eda_report/                 # EDA report LaTeX source and figures
└── README.md                       # Project documentation and reproduction guide
```

---

## Installation and Requirements

The project requires Python 3.10+ (tested on Python 3.10, 3.11, and 3.13 in Google Colab).

### Required Dependencies
```bash
python -m pip install -r requirements.txt
```

### Dependency Roles:
- `torch` & `torchaudio`: Deep learning framework and tensor operations.
- `transformers` & `accelerate`: Hugging Face model architectures, feature extractors, and trainer routines.
- `librosa` & `soundfile`: Audio decoding, resampling, header inspection, and acoustic feature extraction.
- `scikit-learn` & `joblib`: Preprocessing pipelines, SVM classification, evaluation metrics, and model serialization.
- `kagglehub`: Automated downloading and caching of the source audio dataset.
- `pandas` & `numpy`: Tabular metadata manipulation and numerical array operations.
- `matplotlib` & `seaborn`: Statistical charting, spectrograms, and confusion matrix visualizations.

---

## How to Run

Execute the notebooks in sequential order (1 through 6):

### Step 1: `01_Dataset_Preparation.ipynb`
- **Execution Environment:** CPU or GPU (runs in ~2–4 minutes).
- **Inputs:** Downloads `uldisvalainis/audio-emotions` via `kagglehub.dataset_download()`.
- **Outputs:** Resolves the SAVEE directory misplacement bug, audits audio integrity, and exports `metadata/audio_emotions_metadata.csv` (12,789 rows).

### Step 2: `02_EDA.ipynb`
- **Execution Environment:** CPU or GPU (runs in ~3–5 minutes).
- **Inputs:** `metadata/audio_emotions_metadata.csv`.
- **Outputs:** Analyzes durations, sample rates, speaker demographics, and exports publication figures to `results/eda_results/`.

### Step 3: `03_Data_Splitting.ipynb`
- **Execution Environment:** CPU (runs in ~30 seconds).
- **Inputs:** `metadata/audio_emotions_metadata.csv`.
- **Outputs:** Partitions dataset into speaker-disjoint splits, verifies zero leakage via assertions, and exports `metadata/train_metadata.csv`, `metadata/dev_metadata.csv`, and `metadata/test_metadata.csv`.

### Step 4: `04_ZeroShot.ipynb`
- **Execution Environment:** GPU recommended (runs in ~10–15 minutes on a Tesla T4).
- **Inputs:** `metadata/dev_metadata.csv`, `metadata/test_metadata.csv`.
- **Outputs:** Evaluates candidate prompt templates, runs zero-shot inference with `laion/clap-htsat-unfused`, and exports metrics, confusion matrices, and predictions to `results/clap_results/`.

### Step 5: `05_MFCC_SVM.ipynb`
- **Execution Environment:** CPU (feature extraction: ~12–18 minutes; SVM training: ~1–2 minutes).
- **Inputs:** `metadata/train_metadata.csv`, `metadata/dev_metadata.csv`, `metadata/test_metadata.csv`.
- **Outputs:** Extracts and caches 246D features (`features/X_{split}.npy`), performs hyperparameter tuning, saves the best model to `saved_models/svm_model.joblib`, and exports evaluation metrics to `results/svm_results/`.

### Step 6: `06_Wav2Vec2_FineTuning.ipynb`
- **Execution Environment:** GPU required (Tesla T4 with $\ge 12\text{ GB}$ VRAM; 2 epochs take ~35–65 minutes).
- **Inputs:** `metadata/train_metadata.csv`, `metadata/dev_metadata.csv`, `metadata/test_metadata.csv`.
- **Outputs:** Fine-tunes `facebook/wav2vec2-base`, selects best checkpoint on Dev Macro F1, evaluates on Test, saves final model to `saved_models/wav2vec2_final_model/`, and exports comparative scorecard to `results/wav2vec2_results/`.

### Note on Path Resolution in Google Colab:
In a fresh Google Colab instance, place the metadata CSV files expected by each notebook in `/content/`. The `metadata/` directory contains the exact data partitions used for the reported scores.

---

## Saved Models and Results

### Serialized Model Checkpoints
- **SVM Pipeline (`saved_models/svm_model.joblib`, 15.33 MB):**  
  Notebook 05 trains the fitted `StandardScaler` and `SVC(C=1.0, kernel='rbf', class_weight='balanced', probability=True)`.  
  *How to load:*
  ```python
  import joblib
  pipeline = joblib.load("saved_models/svm_model.joblib")
  predictions = pipeline.predict(X_test)
  probabilities = pipeline.predict_proba(X_test)
  ```

- **Fine-Tuned Wav2Vec 2.0 (`saved_models/wav2vec2_final_model/`):**  
  Use Notebook 06 to generate `model.safetensors` and place it alongside the included `config.json` and `preprocessor_config.json`.  
  *How to load:*
  ```python
  from transformers import AutoModelForAudioClassification, AutoFeatureExtractor
  feature_extractor = AutoFeatureExtractor.from_pretrained("saved_models/wav2vec2_final_model")
  model = AutoModelForAudioClassification.from_pretrained("saved_models/wav2vec2_final_model")
  ```

### Result Directories
- `results/clap_results/`: Zero-shot classification report, metrics JSON, confusion matrix PNG, and prediction tables.
- `results/svm_results/`: SVM classification report, metrics JSON, confusion matrix PNG, predictions CSV, and training summary.
- `results/wav2vec2_results/`: Training loss curves PNG, Wav2Vec 2.0 metrics JSON, confusion matrix PNG, predictions CSV, and `tri_model_benchmark_comparison.json`.

---

## Reports

The project submission includes two comprehensive academic reports in `deliverables/`:

1. **[Final Research Report](deliverables/Final_Research_Report.pdf)** (14 pages)
   - Comprehensive Literature Review (Affective acoustic modeling, self-supervised speech representations, foundation models).
   - Detailed Methodology and Architecture Design.
   - Formal Research Hypotheses (Prosodic Hierarchy, Domain Adaptation, Valence vs. Arousal Diagnostics).
   - In-depth Empirical Findings, Error Diagnostics, and Comparative Tri-Model Analysis.
   - Discussion of Structural Corpus Limitations and Future Research Directions.
2. **[Exploratory Data Analysis Report](deliverables/EDA_Report.pdf)** (5 pages)
   - Corpus composition and demographics across the four constituent databases.
   - Physical signal characteristics (duration distributions, sample rates, channel configurations).
   - Time-frequency and spectral representations across the seven canonical emotions.
   - Quantitative class imbalance analysis and preprocessing directives.

The LaTeX sources, bibliographies, and figures are in [the research report source](deliverables/report/) and [the EDA report source](deliverables/eda_report/).

---

## Reproducibility Notes

1. **Deterministic Random Seeds:** All stochastic operations (data shuffling, split partitioning, model weight initialization) use fixed seed `42` (`random.seed(42)`, `np.random.seed(42)`, `torch.manual_seed(42)`, `set_seed(42)`).
2. **Evaluation Metric Justification:** Macro-averaged F1 ($F_{1,\text{macro}} = \frac{1}{7}\sum_{c=1}^7 F_{1,c}$) is used as the primary benchmark metric because the minority class (`surprised`) accounts for only 5.10% of recordings; overall accuracy masks poor performance on under-represented classes.
3. **Pretrained Checkpoint Retrieval:** Executing Notebooks 04 and 06 automatically downloads official pretrained checkpoints from the Hugging Face Hub (`laion/clap-htsat-unfused` and `facebook/wav2vec2-base`). Ensure internet connectivity when initializing these models for the first time.
4. **Hardware Performance Variability:** Training durations and inference latencies depend on available compute hardware. Wav2Vec 2.0 fine-tuning requires a CUDA-enabled GPU with at least 12 GB VRAM (such as an NVIDIA Tesla T4 or better). Running Phase 6 on CPU is computationally infeasible. Minor variations in floating-point outputs across different GPU architectures or CUDA library versions may occur.
