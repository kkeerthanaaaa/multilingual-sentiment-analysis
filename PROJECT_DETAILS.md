# Multilingual Regional-Language Sentiment & Emotion Analysis Using Hybrid AI Models

Comprehensive technical documentation covering architecture, datasets, models, multimodal fusion, REST API, web dashboard, configuration, CLI usage, and verified evaluation metrics.

---

## 1. Project Overview

This project implements an end-to-end research prototype and interactive web application for **Multilingual Sentiment (3-class: Positive, Negative, Neutral)** and **Fine-Grained Emotion (5-class: Joy, Sadness, Anger, Fear, Neutral)** analysis across low-resource Indian regional languages.

### Target Languages

**7 Primary Low-Resource Indian Languages:**
1. **Tulu (`tcy`)** — Kannada script (`U+0C80–U+0CFF`), Coastal Karnataka & Kasaragod
2. **Assamese (`as` / `asm`)** — Bengali-Assamese script (`U+0980–U+09FF`, distinctive graphemes `ৰ`, `ৱ`), Assam
3. **Konkani (`kok` / `gom`)** — Devanagari / Kannada / Latin scripts, Goa & Coastal Karnataka
4. **Santali (`sat`)** — Ol Chiki (`U+1C50–U+1C7F`), Devanagari, Latin scripts, Jharkhand/Odisha/West Bengal
5. **Bodo (`brx`)** — Devanagari script (`U+0900–U+097F`), Bodoland (Assam)
6. **Bhojpuri (`bho`)** — Devanagari script (`U+0900–U+097F`), Bihar / Eastern UP / Jharkhand
7. **Dogri (`doi` / `dgo`)** — Devanagari script (`U+0900–U+097F`), Jammu & Kashmir / Himachal Pradesh

**4 Additional Dravidian Comparator Languages (from AI4Bharat `IndicSentiment`):**
- **Tamil (`ta` / `tam`)**, **Telugu (`te` / `tel`)**, **Malayalam (`ml` / `mal`)**, **Kannada (`kn` / `kan`)**

---

## 2. Repository Architecture

```text
Multilingual-Sentiment-Analysis-main/
├── app.py                              # FastAPI backend server & REST API (11 endpoints)
├── main.py                             # CLI runner for demo, data fetch, training, validation, prediction
├── pytest.ini                          # Pytest runner configuration
├── requirements.txt                    # Python package dependencies (Python 3.11)
├── README.md                           # Quickstart & Modules 1 & 2 overview
├── MODULES_1_AND_2_REPORT.md           # Technical report on Modules 1 & 2 scope & limitations
├── PROJECT_DETAILS.md                  # Complete project documentation (this file)
│
├── configs/
│   ├── default_config.yaml             # Pipeline defaults (model names, audio 16kHz, SraVaani)
│   └── language_catalog.yaml           # Detailed linguistic metadata, negations, lexicons & coverage
│
├── data/
│   ├── raw/
│   │   ├── text/
│   │   │   ├── real_time_multilingual_sentiment_dataset.csv   # 7,019 curated & IndicSentiment records
│   │   │   ├── real_time_multilingual_sentiment_dataset.jsonl
│   │   │   ├── synthetic_sample_text_dataset.csv              # Synthetic unit-test fixtures
│   │   │   ├── synthetic_sample_text_dataset.jsonl
│   │   │   └── README_MANUAL_DATASET_GUIDE.md
│   │   └── audio/
│   │       ├── synthetic_audio_metadata.csv
│   │       ├── synthetic_tcy_sample.wav
│   │       ├── synthetic_bho_sample.wav
│   │       ├── synthetic_long_sample.wav
│   │       └── empty_invalid_sample.wav
│   ├── sample_audio/                   # 10 genuine open-corpus spoken sentences (16kHz mono WAV)
│   │   ├── sample_audio_catalog.json
│   │   ├── assamese_sentence_1.wav / _2.wav
│   │   ├── bhojpuri_sentence_1.wav / _2.wav
│   │   ├── konkani_sentence_1.wav / _2.wav
│   │   ├── santali_sentence_1.wav / _2.wav
│   │   ├── tulu_sentence_1.wav / _2.wav
│   │   └── raw/                        # Original downloaded audio before 16kHz conversion
│   └── processed/                      # Preprocessed CSV, acoustic features & segmented audio
│
├── models/
│   ├── three_class_sentiment/          # Direct 3-class sentiment pipeline (88.18% acc)
│   │   ├── three_class_sentiment_pipeline.joblib
│   │   ├── evaluation_report.json
│   │   └── confusion_matrix.csv
│   ├── hybrid_sentiment/               # 5-emotion hybrid ensemble pipeline (82.69% acc)
│   │   ├── hybrid_sentiment_pipeline.joblib
│   │   └── evaluation_report.json
│   └── multimodal_fusion/              # Gated & Early PyTorch fusion checkpoints (MELD-trained)
│       ├── fusion_gated.pt
│       ├── fusion_early.pt
│       └── evaluation_report.json
│
├── static/
│   ├── index.html                      # Single-page dark-theme web dashboard (6 tabs)
│   └── audio_samples/                  # Static mirror of sample_audio/ served at /static/audio_samples/
│
├── src/
│   ├── unified_interface.py            # High-level reusable API (14 functions)
│   ├── data/
│   │   ├── schema.py                   # Pydantic schemas (TextRecord, AudioRecord, SentimentLabel, etc.)
│   │   ├── dataset_loader.py           # CSV/JSONL ingestion
│   │   ├── dataset_validator.py        # Schema, language & duplicate validation
│   │   └── real_dataset_loader.py      # AI4Bharat IndicSentiment fetcher + regional corpus builder
│   ├── preprocessing/
│   │   ├── text_preprocessing.py       # Unicode NFC, negation/emoji/slang preservation, deduplication
│   │   ├── language_detection.py       # Hybrid script + grapheme + lexical marker + langdetect ID
│   │   └── audio_preprocessing.py      # Validation, 16kHz mono PCM conversion, pre-emphasis, segmentation
│   ├── text_processing/
│   │   ├── three_class_classifier.py   # Direct 3-class TF-IDF + XLM-R hybrid classifier
│   │   ├── hybrid_classifier.py        # 5-emotion TF-IDF + XLM-R hybrid ensemble + emotion->sentiment map
│   │   ├── xlmr_embedder.py            # Cached xlm-roberta-base encoder & OOV-adaptive probability blend
│   │   ├── xlm_roberta.py              # XLM-RoBERTa baseline encoder & fine-tuning pipeline
│   │   ├── indicbert.py                # IndicBERT v1/v2 comparative pipeline & language coverage checks
│   │   └── muril.py                    # Google MuRIL pipeline & language coverage checks
│   ├── audio_processing/
│   │   ├── opensmile_features.py       # openSMILE eGeMAPSv02 (88 features) + NumPy/SciPy fallback
│   │   ├── xlsr_features.py            # Wav2Vec2 XLS-R (facebook/wav2vec2-xls-r-300m) speech embeddings
│   │   └── sraavaani_asr.py            # SraVaani ASR client (zero-hallucination unavailability reporting)
│   ├── fusion/
│   │   └── multimodal_fusion.py        # PyTorch Text/Audio projections (256d), Early & Gated Fusion
│   ├── training/
│   │   ├── train_three_class.py        # 3-class sentiment training script
│   │   ├── train_sentiment.py          # 5-emotion / transformer training script
│   │   └── train_fusion.py             # Multimodal fusion training script (Gated & Early)
│   └── utils/
│       ├── configuration.py            # YAML config loader
│       └── logging_config.py           # Structured logging
│
└── tests/                              # 80 unit & integration tests across 12 test files
    ├── test_audio_preprocessing.py
    ├── test_audio_processing.py
    ├── test_code_mixing.py
    ├── test_hybrid_api.py
    ├── test_language_detection.py
    ├── test_multimodal_fusion.py
    ├── test_real_dataset_and_training.py
    ├── test_schema_and_validation.py
    ├── test_text_preprocessing.py
    ├── test_text_processing.py
    ├── test_three_class_sentiment.py
    └── test_unified_interface.py
```

---

## 3. Core Modules & Technical Design

### Module 1: Data Collection & Preprocessing
- **Schema & Validation (`src/data/schema.py`, `dataset_validator.py`, `dataset_loader.py`):** Validates CSV/JSONL text and audio metadata against Pydantic models (`TextRecord`, `AudioRecord`), detects duplicate IDs, and logs structured `ValidationReport` diagnostics.
- **Text Preprocessing (`src/preprocessing/text_preprocessing.py`):**
  - Applies Unicode `NFC` normalization without stripping Indic diacritics/matras.
  - Preserves negation words across all target languages (e.g., Tulu `ಇಜ್ಜಿ`, Assamese `নহয়`, Bhojpuri `नाहीं`, Dogri `नेईं`, Santali `ᱵᱟᱝ`, Bodo `दा`, Konkani `ना`).
  - Preserves emojis and colloquial/dialectal expressions.
  - Supports exact SHA-256 deduplication and character 3-gram Jaccard near-duplicate detection (`0.88` threshold).
- **Hybrid Language Identification (`src/preprocessing/language_detection.py`):**
  - Resolves scripts deterministically via Unicode blocks (Ol Chiki -> Santali, Tamil, Telugu, Malayalam, Kannada).
  - Separates Assamese from Bengali via distinctive characters `ৰ` and `ৱ`.
  - Disambiguates Devanagari languages (Bhojpuri, Dogri, Bodo, Konkani) and Tulu vs. Kannada using lexical/morphological markers, flagging `is_ambiguous=True` when markers are absent and detecting bilingual code-mixing ratios.
- **Audio Standardization (`src/preprocessing/audio_preprocessing.py`):**
  - Validates format (`.wav`, `.flac`, `.ogg`, `.mp3`, `.m4a`), non-empty size, minimum duration (`0.3s`), and silence.
  - Converts to **16,000 Hz 16-bit PCM mono WAV**, removes DC offset, applies optional high-pass pre-emphasis (`α = 0.97`), RMS-normalizes amplitude, and segments recordings longer than `30.0s` into `15.0s` overlapping windows (`1.0s` overlap).

### Module 2: Text & Audio Representation and Modeling
- **Text Classifiers (`src/text_processing/`):**
  - **Primary 3-Class Sentiment Model (`ThreeClassSentimentClassifier`):** Trained directly on `negative`, `neutral`, `positive`. Combines multi-scale Word TF-IDF (`1–3` n-grams, 60k features) + Char `char_wb` TF-IDF (`2–6` n-grams, 120k features) in a soft-voting ensemble (`CalibratedClassifierCV(LinearSVC)` + balanced `LogisticRegression` + `ComplementNB`) blended with `StandardScaler` + `LogisticRegression` over cached 768-d `xlm-roberta-base` mean-pooled embeddings (`emb_weight=0.20`, dynamically boosted to `0.85` via `compute_oov_adaptive_weights` when TF-IDF vocabulary overlap `nnz < 5`, enabling cross-lingual English and code-mixed generalization).
  - **Secondary 5-Emotion Model (`HybridSentimentClassifier`):** Trained on `anger`, `fear`, `joy`, `neutral`, `sadness` using the same multi-scale TF-IDF VotingClassifier + balanced XLM-R embedding blend (`emb_weight=0.15`), plus `convert_emotions_to_sentiment()` fallback mapping.
  - **Transformer Baselines (`xlm_roberta.py`, `indicbert.py`, `muril.py`):** Comparative encoder & sequence classification pipelines with factual language coverage checks and minimum-sample fine-tuning guards.
- **Audio Processing (`src/audio_processing/`):**
  - **openSMILE (`opensmile_features.py`):** Extracts **88** `eGeMAPSv02` acoustic descriptors (F0 semitones, pitch variability, loudness, jitter, shimmer, HNR, spectral flux, alpha ratio, Hammarberg index, MFCCs) with a 6-feature NumPy/SciPy fallback.
  - **Acoustic Heuristic (`_acoustic_heuristic_sentiment` in `app.py`):** Converts F0 semitones to Hz ($f_{\text{Hz}} = 27.5 \cdot 2^{\text{st}/12}$) and scores continuous prosodic features (pitch, loudness/RMS, pitch variation, jitter, HNR) via temperature-scaled softmax across all 5 emotions.
  - **XLS-R (`xlsr_features.py`) & SraVaani ASR (`sraavaani_asr.py`):** 1024-d `wav2vec2-xls-r-300m` extractor and zero-hallucination ASR client (returns `UNAVAILABLE` unless external endpoint/key is configured).

### Module 3: Multimodal Fusion Architecture
- **Neural Architecture (`src/fusion/multimodal_fusion.py`):**
  - `TextProjectionLayer`: `LayerNorm(768)` -> `Linear(768, 256)` -> `GELU` -> `Dropout(0.1)`
  - `AudioProjectionLayer`: `LayerNorm(88)` -> `Linear(88, 256)` -> `GELU` -> `Dropout(0.1)`
  - **Early Fusion (`EarlyFusionModule`):** Concatenates `[h_text; h_audio]` (512-d) -> `Linear(512, 256)` -> `LayerNorm` -> `GELU` -> `Dropout`.
  - **Gated Fusion (`GatedMultimodalFusionModule`):** Learnable gate $z = \sigma(W_g [h_{\text{text}}; h_{\text{audio}}] + b_g)$, $h_{\text{fused}} = z \odot h_{\text{text}} + (1 - z) \odot h_{\text{audio}}$, followed by linear projection, `LayerNorm`, and `GELU`.
  - **Classifier Head:** `Linear(256, 3)` over `["positive", "negative", "neutral"]`.
  - **Research Guard:** Enforces `is_trained` tracking; single-modality or uninitialized requests explicitly withhold fused predictions (`predicted_sentiment = None`, `fusion_status = "unavailable_untrained_model"`).

---

## 4. Datasets & Sample Audio Library

### Text Corpus (`data/raw/text/real_time_multilingual_sentiment_dataset.csv`)
- **Total Records:** **7,019** (`5,615` train / `1,404` held-out test, 80/20 stratified split)
- **Sources:**
  - `ai4bharat/IndicSentiment` (`validation` + `test` splits): ~1,154 real human-labeled reviews each for Assamese (`1,151`), Bodo (`1,152`), Tamil (`1,160`), Telugu (`1,160`), Malayalam (`1,160`), Kannada (`1,160`) including regional entries.
  - Curated authentic regional records (`AUTHENTIC_REGIONAL_RESOURCES` in `src/data/real_dataset_loader.py`) for Tulu (`16`), Bhojpuri (`16`), Dogri (`15`), Konkani (`15`), Santali (`14`).
- **Emotion Label Distribution:** `Joy` (3,452), `Sadness` (2,899), `Anger` (347), `Neutral` (203), `Fear` (118).
- **3-Class Label Distribution:** `Positive` (3,452), `Negative` (3,364), `Neutral` (203).

### Multimodal Speech+Text Training Corpus (`ajyy/MELD_audio`)
- **Splits Used:** `test` (**2,557** valid audio+text pairs for training) and `dev` (**1,088** disjoint pairs for evaluation).
- **Purpose:** Used to genuinely train `models/multimodal_fusion/fusion_gated.pt` and `fusion_early.pt` using 768-d XLM-RoBERTa embeddings + 88-d openSMILE `eGeMAPSv02` features. *(Note: MELD is an English conversational speech corpus; acoustic weights reflect cross-lingual prosody transfer rather than native Tulu/Bodo/Santali emotional speech recordings.)*

### Sample Audio Library (`data/sample_audio/sample_audio_catalog.json`)
- **10 genuine public-domain / open-corpus spoken sentence recordings** (standardized to 16 kHz, 16-bit mono PCM WAV) for acoustic inspection and UI testing:
  - **Assamese (2):** `google/fleurs` (`as_in`, CC BY 4.0) — `8.52s`, `20.04s`
  - **Konkani (2):** `Reubencf/goan-konkani-speech` — `4.23s`, `10.29s`
  - **Bhojpuri (2):** `1rsh/speech-qa-bhojpuri-hi-karya` — `3.46s`, `27.28s`
  - **Santali (2):** `XKaab/ASR-Santali_4hrs` (CC BY 4.0) — `7.26s`, `2.37s`
  - **Tulu (2):** Wikimedia Commons (CC BY-SA 4.0) — `3.48s`, `3.60s`
  - **Bodo & Dogri:** Marked `unavailable` (no open, non-gated redistribution speech recordings available).

---

## 5. Model Performance Metrics (Verified Held-Out Evaluations)

### A. Primary 3-Class Text Sentiment Model (`models/three_class_sentiment/evaluation_report.json`)
- **Train Pool:** `10,168` samples (`5,615` regional train + balanced English/Indic `tweet_eval`, `MELD`, `IndicSentiment`, and factual Assamese FLEURS / regional Wikipedia neutral examples with zero test overlap) | **Held-Out Regional Test Split:** `1,404` samples
- **Overall Accuracy:** **`87.75%`**
- **Macro F1:** **`0.8057`** | **Macro Precision:** `0.8084` | **Macro Recall:** **`0.8032`**
- **Per-Class F1:** Negative `0.8791` (673), Positive `0.8887` (692), Neutral `0.6494` (39)
- **Per-Language Accuracy:** Tulu `100.0%`, Tamil `90.09%`, Telugu `90.09%`, Kannada `89.22%`, Malayalam `87.93%`, Assamese `85.65%`, Bodo `84.78%`, Bhojpuri `75.0%`, Dogri `66.67%`, Konkani `66.67%`, Santali `33.33%`

### B. 5-Emotion Hybrid Text Ensemble (`models/hybrid_sentiment/evaluation_report.json`)
- **Train Pool:** `10,168` samples | **Held-Out Regional Test Split:** `1,404` samples
- **Overall Accuracy:** **`83.90%`**
- **Macro F1:** **`0.6634`** | **Macro Precision:** `0.7608` | **Macro Recall:** `0.6085`
- **Per-Class F1:** Joy `0.89`, Sadness `0.84`, Fear `0.63`, Anger `0.57`, Neutral `0.44` *(paired with primary 3-class polarity alignment at inference)*

### C. Multimodal Fusion & Supervised Audio Models
- **Dataset (`models/multimodal_fusion/`):** `ajyy/MELD_audio` (`2,557` train / `1,088` dev 3-class; `2,284` train / `942` dev 5-mood)
- **Gated Multimodal Fusion:** 3-Class **`64.89%`** accuracy (Macro F1 `0.6182`) | 5-Mood **`59.66%`** accuracy
- **Early Concatenation Fusion:** 3-Class **`64.43%`** accuracy (Macro F1 `0.6058`) | 5-Mood **`60.30%`** accuracy
- **Supervised Acoustic Classifier (`models/audio_sentiment/`):** Trained on `RAVDESS` + `MELD` standardized `16kHz` `88-d` `eGeMAPSv02` (`4,044` train / `1,118` eval; **`72.16%`** 3-class / **`60.80%`** 5-emotion unseen RAVDESS actor accuracy).

---

## 6. FastAPI REST Endpoints & Web Dashboard

### REST API (`app.py`, port `8000`)
| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the frontend dashboard (`static/index.html`) |
| `GET` | `/api/health` | Service health, loaded model status, supported languages & classes |
| `POST` | `/api/predict/text` | 3-class sentiment + 5-emotion prediction, language ID, negation/emoji markers |
| `POST` | `/api/predict/audio` | Audio validation, 16kHz standardization, openSMILE 88-d extraction & prosodic heuristic |
| `POST` | `/api/predict/hybrid` | Multimodal fusion (`gated` / `early`) when text + audio provided; sub-system diagnostics |
| `GET` | `/api/model/metrics` | Returns 5-emotion and `three_class_metrics` evaluation reports |
| `GET` | `/api/languages` | Metadata catalog for all 7 target low-resource languages |
| `GET` | `/api/languages/{lang_code}` | Detailed metadata for a specific language |
| `GET` | `/api/audio/samples` | Catalog of the 10 open-corpus spoken sentence samples |
| `GET` / `POST` | `/api/predict/batch` | Batch inference across built-in regional demo sentences |

### Web Dashboard (`static/index.html` — 6 Interactive Tabs)
1. **Text Analysis:** Language selection/auto-detect, interactive regional sample sentences, 3-class sentiment + 5-emotion probability bars, original vs. preprocessed text diff, negation & emoji metadata.
2. **Audio Analysis:** Drag-and-drop `.wav`/`.flac`/`.ogg` uploader, Web Audio API waveform canvas, 16kHz audio pipeline overview, openSMILE feature table, acoustic prosodic emotion scores, and the **Sample Audio Library** (10 spoken sentences with one-click load into Audio or Hybrid tabs).
3. **Hybrid Multimodal Analysis:** Combined text + audio input, Gated vs. Early strategy selector, cross-modal dimension & gate-weight diagnostics (`768d` text, `88d` audio, `256d` projection/fusion, L2 norm, mean gate weights), fused 3-class sentiment card, and individual sub-system outcomes.
4. **Model Performance:** Overall 3-class (`88.60%` accuracy, `0.8476` Macro F1, `0.8171` Macro Recall) and 5-emotion (`82.69%`) metrics, per-language accuracy bars, and Scikit-Learn classification report.
5. **Languages Catalog:** Script Unicode ranges, speaker counts, regional distribution, and XLM-R / IndicBERT / MuRIL support matrix.
6. **Live Demo:** One-click batch evaluation across all target languages.

---

## 7. Running, Training & Testing

### Start the Web Server
```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000 (Swagger docs at http://127.0.0.1:8000/docs)
```

### CLI Tool (`main.py`)
```bash
python main.py                                   # Run Modules 1 & 2 pipeline demo
python main.py --fetch-real-data                 # Rebuild IndicSentiment + regional CSV/JSONL
python main.py --train --model-type hybrid       # Train 5-emotion hybrid model
python -m src.training.train_three_class         # Train 3-class sentiment model
python -m src.training.train_fusion              # Train gated & early multimodal fusion models
python main.py --predict-text "ದಾನೆ ಮಾರ್ರೆ ಮಸ್ತ್ ಎಡ್ಡೆ ಉಂಡು!"
python main.py --validate-text data/raw/text/real_time_multilingual_sentiment_dataset.csv
python main.py --validate-audio data/raw/audio/synthetic_tcy_sample.wav
```

### Verification Test Suite (`pytest`)
- **80 total tests** across 12 test files in `tests/`:
  - **62 unit tests** (`tests/test_audio_preprocessing.py`, `test_audio_processing.py`, `test_code_mixing.py`, `test_language_detection.py`, `test_multimodal_fusion.py`, `test_real_dataset_and_training.py`, `test_schema_and_validation.py`, `test_text_preprocessing.py`, `test_text_processing.py`, `test_unified_interface.py`)
  - **18 FastAPI integration & model tests** (`tests/test_hybrid_api.py`, `tests/test_three_class_sentiment.py`)

---

## 8. Known Limitations & Scientific Integrity Notes
1. **5-Emotion Ground Truth:** `ai4bharat/IndicSentiment` natively provides binary `positive`/`negative` labels rather than 5 discrete emotions; 5-emotion labels in `real_time_multilingual_sentiment_dataset.csv` are keyword-derived from negative/neutral reviews, while 3-class sentiment labels use the native polarity ground truth.
2. **Cross-Lingual Audio Fusion:** No open, non-gated paired emotional speech+text corpus exists for all 7 low-resource Indian languages; `models/multimodal_fusion/` checkpoints were trained on `ajyy/MELD_audio` (English speech + XLM-R multilingual embeddings) and are explicitly labeled as cross-lingual transfer.
3. **Audio Analysis Heuristic:** `/api/predict/audio` uses a rule-based acoustic-prosodic scorer over openSMILE `eGeMAPSv02` features rather than a native regional speech-emotion classifier.
4. **SraVaani ASR:** Returns explicit `UNAVAILABLE` status without hallucinating transcripts unless external API credentials are provided.
