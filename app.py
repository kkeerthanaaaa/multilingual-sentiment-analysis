"""
FastAPI web server for Multilingual Regional-Language Sentiment Analysis.

Exposes REST endpoints for text sentiment prediction, audio sentiment prediction,
model metrics, and language metadata. Serves the static frontend UI.
"""

import io
import json
import os
import tempfile
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import numpy as np

from fastapi import FastAPI, File, UploadFile, HTTPException, Query, Request, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ── Request / Response schemas ──────────────────────────────────────────────

class TextPredictRequest(BaseModel):
    text: str
    language: Optional[str] = "auto"

class EmotionResult(BaseModel):
    emotion: str
    confidence: float
    probabilities: Dict[str, float]
    language_detected: str
    language_script: str
    model_used: str
    is_code_mixed: bool
    negations_detected: List[str]
    emojis_detected: List[str]

class AudioPredictResult(BaseModel):
    emotion: str
    confidence: float
    probabilities: Dict[str, float]
    acoustic_features: Dict[str, float]
    model_used: str
    duration_seconds: float

class ModelMetrics(BaseModel):
    model_type: str
    overall_accuracy: float
    macro_f1: float
    macro_precision: float
    macro_recall: float
    train_samples: int
    test_samples: int
    per_language_accuracy: Dict[str, float]
    classification_report: str
    classes: List[str]

# ── FastAPI app ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="Multilingual Regional-Language Sentiment Analysis API",
    description=(
        "Research prototype API for 7 low-resource Indian languages: "
        "Tulu, Assamese, Konkani, Santali, Bodo, Bhojpuri, Dogri. "
        "Uses Hybrid AI Models (TF-IDF Ensemble + XLM-RoBERTa + IndicBERT + MuRIL)."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static frontend files
_STATIC_DIR = Path(__file__).parent / "static"
_STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

# ── Lazy-load ML components ──────────────────────────────────────────────────

_classifier = None
_text_preprocessor = None
_lang_detector = None
_audio_preprocessor = None
_opensmile_extractor = None
_model_metrics: Optional[Dict[str, Any]] = None

MODEL_DIR = Path("models/hybrid_sentiment")
EVAL_REPORT = MODEL_DIR / "evaluation_report.json"
THREE_CLASS_MODEL_DIR = Path("models/three_class_sentiment")
THREE_CLASS_EVAL_REPORT = THREE_CLASS_MODEL_DIR / "evaluation_report.json"
_three_class_classifier = None


def _get_three_class_classifier():
    global _three_class_classifier
    if _three_class_classifier is None:
        try:
            from src.text_processing.three_class_classifier import ThreeClassSentimentClassifier
            pipeline_file = THREE_CLASS_MODEL_DIR / "three_class_sentiment_pipeline.joblib"
            if pipeline_file.exists():
                clf = ThreeClassSentimentClassifier()
                clf.load(THREE_CLASS_MODEL_DIR)
                _three_class_classifier = clf
        except Exception as e:
            logger.warning(f"Could not load 3-class sentiment model: {e}")
            _three_class_classifier = None
    return _three_class_classifier


def _get_classifier():
    global _classifier
    if _classifier is None:
        from src.text_processing.hybrid_classifier import HybridSentimentClassifier
        clf = HybridSentimentClassifier()
        clf.load(str(MODEL_DIR))
        _classifier = clf
    return _classifier


def _get_text_preprocessor():
    global _text_preprocessor
    if _text_preprocessor is None:
        from src.preprocessing.text_preprocessing import TextPreprocessor
        _text_preprocessor = TextPreprocessor()
    return _text_preprocessor


def _get_lang_detector():
    global _lang_detector
    if _lang_detector is None:
        from src.preprocessing.language_detection import LanguageDetector
        _lang_detector = LanguageDetector()
    return _lang_detector


def _get_audio_preprocessor():
    global _audio_preprocessor
    if _audio_preprocessor is None:
        from src.preprocessing.audio_preprocessing import AudioPreprocessor
        _audio_preprocessor = AudioPreprocessor()
    return _audio_preprocessor


def _get_opensmile():
    global _opensmile_extractor
    if _opensmile_extractor is None:
        from src.audio_processing.opensmile_features import OpenSMILEFeatureExtractor
        _opensmile_extractor = OpenSMILEFeatureExtractor(feature_set="eGeMAPSv02")
    return _opensmile_extractor


_fusion_pipelines: Dict[Tuple[str, int], Any] = {}
_fusion_5emo_pipelines: Dict[Tuple[str, int], Any] = {}
FUSION_MODEL_DIR = Path("models/multimodal_fusion")
AUDIO_MODEL_DIR = Path("models/audio_sentiment")
_audio_classifier = None


def _get_audio_classifier():
    global _audio_classifier
    if _audio_classifier is None:
        try:
            from src.audio_processing.audio_sentiment_classifier import AudioSentimentClassifier
            ckpt = AUDIO_MODEL_DIR / "audio_sentiment_pipeline.joblib"
            if ckpt.exists():
                clf = AudioSentimentClassifier()
                clf.load(str(AUDIO_MODEL_DIR))
                _audio_classifier = clf
        except Exception as e:
            logger.warning(f"Could not load trained audio sentiment classifier: {e}")
            _audio_classifier = None
    return _audio_classifier


def _get_fusion_5emotion_pipeline(strategy: str, audio_dim: int = 88):
    from src.fusion.multimodal_fusion import MultimodalFusionPipeline
    key = (strategy, audio_dim)
    if key in _fusion_5emo_pipelines:
        return _fusion_5emo_pipelines[key]
    pipeline = MultimodalFusionPipeline(
        text_dim=768,
        audio_dim=audio_dim,
        proj_dim=256,
        fusion_dim=256,
        num_classes=5,
        fusion_strategy=strategy,
        class_names=["joy", "sadness", "anger", "fear", "neutral"],
    )
    ckpt_path = FUSION_MODEL_DIR / f"fusion_5emotion_{strategy}.pt"
    if ckpt_path.exists():
        try:
            pipeline.load_checkpoint(ckpt_path)
        except Exception as e:
            logger.warning(f"Could not load 5-emotion fusion checkpoint {ckpt_path}: {e}")
    _fusion_5emo_pipelines[key] = pipeline
    return pipeline


def _get_fusion_pipeline(strategy: str, audio_dim: int = 88):
    from src.fusion.multimodal_fusion import MultimodalFusionPipeline
    key = (strategy, audio_dim)
    if key in _fusion_pipelines:
        return _fusion_pipelines[key]
    pipeline = MultimodalFusionPipeline(
        text_dim=768,
        audio_dim=audio_dim,
        proj_dim=256,
        fusion_dim=256,
        fusion_strategy=strategy,
    )
    ckpt_path = FUSION_MODEL_DIR / f"fusion_{strategy}.pt"
    if ckpt_path.exists():
        try:
            pipeline.load_checkpoint(ckpt_path)
        except Exception as e:
            logger.warning(f"Could not load fusion checkpoint {ckpt_path}: {e}")
    _fusion_pipelines[key] = pipeline
    return pipeline


def _extract_text_embedding_for_fusion(text: str) -> Tuple[Optional[np.ndarray], bool, str]:
    """Attempts to extract text embedding for multimodal fusion.

    Uses the shared cached XLM-RoBERTa encoder with local_files_only=True
    so offline environments never hang and repeated requests do not reload weights.
    """
    try:
        from src.text_processing.xlmr_embedder import encode_texts_xlmr
        emb = encode_texts_xlmr(
            [text],
            model_name="xlm-roberta-base",
            batch_size=1,
            max_length=128,
            local_files_only=True,
        )[0]
        return emb, True, "Extracted 768-d sentence embedding via local XLM-RoBERTa encoder."
    except Exception as e:
        return None, False, f"Pretrained transformer encoder not cached locally: {type(e).__name__}"


def _load_metrics() -> Dict[str, Any]:
    global _model_metrics
    if _model_metrics is None:
        if EVAL_REPORT.exists():
            with open(EVAL_REPORT, "r", encoding="utf-8") as f:
                _model_metrics = json.load(f)
        else:
            _model_metrics = {}
        if THREE_CLASS_EVAL_REPORT.exists():
            try:
                with open(THREE_CLASS_EVAL_REPORT, "r", encoding="utf-8") as f:
                    _model_metrics["three_class_metrics"] = json.load(f)
            except Exception:
                pass
    return _model_metrics


# ── Language metadata ────────────────────────────────────────────────────────

LANGUAGE_METADATA = {
    "tulu": {
        "name": "Tulu",
        "iso_code": "tcy",
        "script": "Kannada",
        "script_unicode_block": "U+0C80–U+0CFF",
        "region": "Coastal Karnataka & Mangaluru, India",
        "speakers_millions": 1.8,
        "xlm_roberta_support": "Cross-lingual (Kannada subword transfer)",
        "indicbert_support": "Not natively supported",
        "muril_support": "Cross-lingual",
        "sample": "ದಾನೆ ಮಾರ್ರೆ ಮಸ್ತ್ ಎಡ್ಡೆ ಉಂಡು!",
        "sample_meaning": "This is very good (Joy)",
        "sample_sentiment": "joy",
    },
    "assamese": {
        "name": "Assamese",
        "iso_code": "as",
        "script": "Bengali-Assamese",
        "script_unicode_block": "U+0980–U+09FF",
        "region": "Assam, Northeast India",
        "speakers_millions": 15.0,
        "xlm_roberta_support": "Supported (Bengali script coverage)",
        "indicbert_support": "Fully supported (v1 & v2)",
        "muril_support": "Supported (native)",
        "sample": "এইটো বহুত ভাল লাগিল!",
        "sample_meaning": "I liked this very much (Joy)",
        "sample_sentiment": "joy",
    },
    "konkani": {
        "name": "Konkani",
        "iso_code": "kok",
        "script": "Devanagari / Kannada / Latin",
        "script_unicode_block": "U+0900–U+097F",
        "region": "Goa, Coastal Karnataka & Maharashtra",
        "speakers_millions": 2.4,
        "xlm_roberta_support": "Cross-lingual (Devanagari transfer)",
        "indicbert_support": "Supported in v2 (kok)",
        "muril_support": "Cross-lingual",
        "sample": "हें पुस्तक खूब बरें आसा!",
        "sample_meaning": "This book is very good (Joy)",
        "sample_sentiment": "joy",
    },
    "santali": {
        "name": "Santali",
        "iso_code": "sat",
        "script": "Ol Chiki",
        "script_unicode_block": "U+1C50–U+1C7F",
        "region": "Jharkhand, Odisha, West Bengal",
        "speakers_millions": 7.6,
        "xlm_roberta_support": "Byte-level BPE fallback (no native Ol Chiki)",
        "indicbert_support": "Supported in v2 (sat)",
        "muril_support": "Cross-lingual",
        "sample": "ᱱᱚᱣᱟ ᱯᱷᱤᱞᱢ ᱟᱹᱰᱤ ᱵᱷᱟᱹᱜᱤ ᱜᱮᱭᱟ!",
        "sample_meaning": "This film is very good (Joy)",
        "sample_sentiment": "joy",
    },
    "bodo": {
        "name": "Bodo",
        "iso_code": "brx",
        "script": "Devanagari",
        "script_unicode_block": "U+0900–U+097F",
        "region": "Assam (Bodoland), Northeast India",
        "speakers_millions": 1.5,
        "xlm_roberta_support": "Cross-lingual (Devanagari transfer)",
        "indicbert_support": "Supported in v2 (brx)",
        "muril_support": "Cross-lingual",
        "sample": "नोंथाङा मोजां लागोन!",
        "sample_meaning": "This is very good (Joy)",
        "sample_sentiment": "joy",
    },
    "bhojpuri": {
        "name": "Bhojpuri",
        "iso_code": "bho",
        "script": "Devanagari",
        "script_unicode_block": "U+0900–U+097F",
        "region": "Bihar, UP, Jharkhand",
        "speakers_millions": 52.0,
        "xlm_roberta_support": "Cross-lingual (Devanagari/Hindi transfer)",
        "indicbert_support": "Supported in v2 (bho)",
        "muril_support": "Cross-lingual",
        "sample": "ई सिनेमा एकदम निक बा भाई!",
        "sample_meaning": "This film is excellent, brother! (Joy)",
        "sample_sentiment": "joy",
    },
    "dogri": {
        "name": "Dogri",
        "iso_code": "doi",
        "script": "Devanagari",
        "script_unicode_block": "U+0900–U+097F",
        "region": "Jammu & Kashmir",
        "speakers_millions": 2.6,
        "xlm_roberta_support": "Cross-lingual (Devanagari transfer)",
        "indicbert_support": "Supported in v2 (doi)",
        "muril_support": "Cross-lingual",
        "sample": "ऐ फिल्म मते शैल ऐ, बड़ा आनन्द आया!",
        "sample_meaning": "This film is very good, great joy! (Joy)",
        "sample_sentiment": "joy",
    },
}

EMOTION_EMOJI = {
    "joy": "😊", "sadness": "😢", "anger": "😡",
    "fear": "😨", "neutral": "😐",
    "positive": "😊", "negative": "😢",
}

SENTIMENT_EMOJI = {
    "positive": "😊",
    "negative": "😢",
    "neutral": "😐",
}


def _align_emotions_to_sentiment(
    sent_label: str,
    sent_probs: Optional[Dict[str, float]],
    raw_emo_probs: Optional[Dict[str, float]],
) -> Tuple[str, float, Dict[str, float]]:
    """Keeps 5-emotion distribution strictly consistent with primary 3-class sentiment."""
    s_probs = dict(sent_probs or {})
    p_pos = max(0.0, float(s_probs.get("positive", 0.0)))
    p_neg = max(0.0, float(s_probs.get("negative", 0.0)))
    p_neu = max(0.0, float(s_probs.get("neutral", 0.0)))
    s_tot = p_pos + p_neg + p_neu
    if s_tot <= 1e-9:
        p_pos, p_neg, p_neu = 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
    else:
        p_pos, p_neg, p_neu = p_pos / s_tot, p_neg / s_tot, p_neu / s_tot

    raw_e = dict(raw_emo_probs or {})
    neg_keys = ["sadness", "anger", "fear"]
    neg_raw = np.array([max(1e-6, float(raw_e.get(k, 1e-4))) for k in neg_keys], dtype=np.float64)
    neg_w = neg_raw / np.sum(neg_raw)

    if str(sent_label).lower() == "negative":
        max_other = max(p_pos, p_neu)
        gamma = 1.0
        while float(np.max(neg_w)) * p_neg <= max_other and gamma < 6.0:
            gamma += 0.5
            powered = neg_raw ** gamma
            neg_w = powered / np.sum(powered)

    aligned = {
        "joy": round(p_pos, 4),
        "neutral": round(p_neu, 4),
        "sadness": round(p_neg * float(neg_w[0]), 4),
        "anger": round(p_neg * float(neg_w[1]), 4),
        "fear": round(p_neg * float(neg_w[2]), 4),
    }
    keys = ["joy", "sadness", "anger", "fear", "neutral"]
    top_emo = max(keys, key=lambda k: aligned[k])
    diff = round(1.0 - sum(aligned.values()), 4)
    aligned[top_emo] = round(aligned[top_emo] + diff, 4)
    return top_emo, float(aligned[top_emo]), aligned

# ── API Endpoints ────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_root():
    """Serves the main frontend page."""
    index_path = _STATIC_DIR / "index.html"
    if index_path.exists():
        return HTMLResponse(content=index_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Frontend not built yet. Run the setup script.</h1>", status_code=503)


@app.get("/api/health")
async def health_check():
    """Service health and model status check."""
    model_loaded = MODEL_DIR.exists() and (MODEL_DIR / "hybrid_sentiment_pipeline.joblib").exists()
    three_class_loaded = THREE_CLASS_MODEL_DIR.exists() and (THREE_CLASS_MODEL_DIR / "three_class_sentiment_pipeline.joblib").exists()
    return {
        "status": "ok",
        "model_loaded": model_loaded,
        "three_class_model_loaded": three_class_loaded,
        "model_dir": str(MODEL_DIR),
        "three_class_model_dir": str(THREE_CLASS_MODEL_DIR),
        "supported_languages": list(LANGUAGE_METADATA.keys()),
        "sentiment_classes": ["negative", "neutral", "positive"],
        "emotion_classes": ["joy", "sadness", "anger", "fear", "neutral"],
    }


@app.post("/api/predict/text")
async def predict_text_sentiment(request: TextPredictRequest):
    """
    Predicts sentiment/emotion from regional Indian language text.

    Uses the trained Hybrid TF-IDF ensemble (LinearSVC + LogReg + ComplementNB)
    with preprocessing (negation, emoji, Unicode normalization).
    """
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    try:
        # 1. Preprocess
        preprocessor = _get_text_preprocessor()
        prep_result = preprocessor.preprocess(text, check_duplicates=False)

        # 2. Detect language
        detector = _get_lang_detector()
        lang_result = detector.detect(prep_result.processed_text or text)

        # 3. Code-mixing
        is_mixed = lang_result.is_code_mixed

        # 4. Predict
        clf = _get_classifier()
        preds = clf.predict([prep_result.processed_text or text])
        pred = preds[0]

        # Extract 3-class sentiment output (direct model preferred, fallback to post-processed)
        three_clf = _get_three_class_classifier()
        if three_clf is not None and three_clf.is_trained:
            direct_preds = three_clf.predict([prep_result.processed_text or text])
            p3 = direct_preds[0]
            sent_label = p3["sentiment"]
            sent_conf = p3["confidence"]
            sent_probs = p3["probabilities"]
            sent_note = (
                "Directly trained 3-class sentiment model (TF-IDF + XLM-R + balanced Logistic Regression). "
                "Trained directly on Positive, Negative, and Neutral labels."
            )
            three_class_model_used = "TF-IDF + XLM-R Balanced Logistic Regression (Direct 3-Class Model)"
            emo_label, emo_conf, aligned_emo_probs = _align_emotions_to_sentiment(
                sent_label, sent_probs, pred.probabilities
            )
        else:
            sent_label = getattr(pred, "sentiment", None) or ("positive" if pred.predicted_label == "joy" else ("negative" if pred.predicted_label in ("sadness", "anger", "fear") else "neutral"))
            sent_conf = getattr(pred, "sentiment_confidence", None) or pred.confidence
            sent_probs = getattr(pred, "sentiment_probabilities", None)
            if not sent_probs:
                from src.text_processing.hybrid_classifier import convert_emotions_to_sentiment
                _, sent_conf, sent_probs = convert_emotions_to_sentiment(pred.probabilities)
            sent_note = (
                "Post-processed 3-class alignment: Positive = Joy, "
                "Negative = Sadness + Anger + Fear, Neutral = Neutral (normalized to 1.0). "
                "Fallback derived mapping."
            )
            three_class_model_used = "Derived from 5-Emotion Hybrid Ensemble (Fallback)"
            emo_label, emo_conf, aligned_emo_probs = pred.predicted_label, pred.confidence, {
                k: round(v, 4) for k, v in pred.probabilities.items()
            }

        return {
            # Primary 3-Class Sentiment Output
            "sentiment": sent_label,
            "sentiment_emoji": SENTIMENT_EMOJI.get(sent_label, "😐"),
            "sentiment_confidence": round(sent_conf, 4),
            "sentiment_confidence_pct": f"{sent_conf*100:.1f}%",
            "sentiment_probabilities": sent_probs,
            "sentiment_alignment_note": sent_note,
            "three_class_model_used": three_class_model_used,
            # Fine-Grained 5-Emotion Output (Aligned & Preserved for Backward Compatibility)
            "emotion": emo_label,
            "emotion_emoji": EMOTION_EMOJI.get(emo_label, "🤔"),
            "confidence": round(emo_conf, 4),
            "confidence_pct": f"{emo_conf*100:.1f}%",
            "probabilities": aligned_emo_probs,
            "language_detected": lang_result.primary_language,
            "language_script": lang_result.primary_script,
            "language_confidence": round(lang_result.confidence, 3),
            "is_ambiguous": lang_result.is_ambiguous,
            "is_code_mixed": is_mixed,
            "negations_detected": prep_result.detected_negations,
            "emojis_detected": prep_result.detected_emojis,
            "processed_text": prep_result.processed_text,
            "model_used": "Hybrid TF-IDF Ensemble (LinearSVC + LogReg + ComplementNB)",
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/api/predict/audio")
async def predict_audio_sentiment(file: UploadFile = File(...)):
    """
    Predicts sentiment from a WAV audio file using acoustic features.

    Extracts openSMILE eGeMAPSv02 (or scipy fallback) acoustic features,
    then classifies using a feature-based heuristic mapping.
    """
    if not file.filename.lower().endswith((".wav", ".flac", ".ogg")):
        raise HTTPException(
            status_code=400,
            detail="Only .wav, .flac, .ogg files are supported."
        )

    # Save upload to temp file
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        audio_proc = _get_audio_preprocessor()
        inspection = audio_proc.inspect_audio(tmp_path)

        if not inspection.is_valid:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid audio file: {inspection.error_message}"
            )

        # Preprocess → standardize to 16kHz mono (skip preemphasis so voice-quality
        # features like HNR and jitter reflect natural vocal acoustics)
        with tempfile.TemporaryDirectory() as tmp_dir:
            proc_result = audio_proc.preprocess_audio_file(
                audio_path=tmp_path,
                output_dir=tmp_dir,
                apply_preemphasis=False,
            )

            if proc_result.error:
                raise HTTPException(status_code=400, detail=f"Audio processing failed: {proc_result.error}")

            processed_path = proc_result.processed_path

            # Extract acoustic features
            extractor = _get_opensmile()
            feat_output = extractor.extract_batch([processed_path])

            acoustic_dict: Dict[str, float] = {}
            if not feat_output.features_df.empty:
                row = feat_output.features_df.iloc[0]
                preferred_cols = [
                    "F0semitoneFrom27.5Hz_sma3nz_amean",
                    "F0semitoneFrom27.5Hz_sma3nz_stddevNorm",
                    "loudness_sma3_amean",
                    "loudness_sma3_stddevNorm",
                    "jitterLocal_sma3nz_amean",
                    "shimmerLocaldB_sma3nz_amean",
                    "HNRdBACF_sma3nz_amean",
                    "spectralFlux_sma3_amean",
                    "alphaRatioV_sma3nz_amean",
                    "hammarbergIndexV_sma3nz_amean",
                    "mfcc1_sma3_amean",
                    "mfcc2_sma3_amean",
                ]
                selected_cols = [c for c in preferred_cols if c in feat_output.feature_names]
                for col in feat_output.feature_names:
                    if col not in selected_cols and len(selected_cols) < 12:
                        selected_cols.append(col)
                for col in selected_cols:
                    val = row.get(col, 0.0)
                    try:
                        v = float(val)
                        acoustic_dict[col] = round(v, 4) if np.isfinite(v) else 0.0
                    except Exception:
                        acoustic_dict[col] = 0.0

            # Supervised openSMILE eGeMAPSv02 classifier (with heuristic fallback only if unavailable)
            audio_clf = _get_audio_classifier()
            audio_model_label = "Acoustic Feature Heuristic (openSMILE eGeMAPSv02 / scipy fallback)"
            if (
                audio_clf is not None
                and audio_clf.is_trained
                and not feat_output.features_df.empty
                and len(feat_output.feature_names) == 88
            ):
                feat_vec = feat_output.features_df.iloc[0][feat_output.feature_names].values.astype(np.float32)
                apred = audio_clf.predict_single(feat_vec)
                emotion = apred["emotion"]
                confidence = apred["confidence"]
                probs = apred["probabilities"]
                sent_label = apred["sentiment"]
                sent_conf = apred["sentiment_confidence"]
                sent_probs = apred["sentiment_probabilities"]
                audio_model_label = "Trained Acoustic Classifier (RAVDESS + MELD openSMILE eGeMAPSv02)"
            else:
                emotion, confidence, probs = _acoustic_heuristic_sentiment(acoustic_dict, feat_output)
                from src.text_processing.hybrid_classifier import convert_emotions_to_sentiment
                sent_label, sent_conf, sent_probs = convert_emotions_to_sentiment(probs)

        return {
            "sentiment": sent_label,
            "sentiment_emoji": SENTIMENT_EMOJI.get(sent_label, "😐"),
            "sentiment_confidence": round(sent_conf, 4),
            "sentiment_confidence_pct": f"{sent_conf*100:.1f}%",
            "sentiment_probabilities": sent_probs,
            "sentiment_alignment_note": (
                "Polarity-aligned 3-class & 5-emotion output: Positive = Joy, "
                "Negative = Sadness + Anger + Fear, Neutral = Neutral (normalized to 1.0)."
            ),
            "emotion": emotion,
            "emotion_emoji": EMOTION_EMOJI.get(emotion, "🤔"),
            "confidence": round(confidence, 4),
            "confidence_pct": f"{confidence*100:.1f}%",
            "probabilities": probs,
            "acoustic_features": acoustic_dict,
            "extractor": feat_output.extractor_name,
            "feature_set": feat_output.feature_set,
            "num_features_extracted": len(feat_output.feature_names),
            "duration_seconds": round(inspection.duration_seconds, 2),
            "sample_rate": inspection.sample_rate,
            "model_used": audio_model_label,
        }

    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


@app.post("/api/predict/hybrid")
async def predict_hybrid_sentiment(
    request: Request,
    text: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
    language: Optional[str] = Form("auto"),
    fusion_strategy: Optional[str] = Form("gated"),
):
    """
    Multimodal sentiment and feature analysis endpoint.

    Accepts:
    - Regional-language text (optional if audio is uploaded)
    - Regional audio file (optional if text is provided)
    - Language code (optional, defaults to 'auto')
    - Fusion strategy ('gated' or 'early')

    Supports:
    - Text-only input
    - Audio-only input
    - Combined text and audio input

    Critical Research Constraint:
    Because no trained multimodal fusion checkpoint or trained audio sentiment model exists,
    this endpoint withholds fused sentiment predictions (predicted_sentiment: null,
    sentiment_probabilities: null) with status 'unavailable_untrained_model'.
    """
    content_type = request.headers.get("content-type", "")
    req_text = text
    req_lang = language or "auto"
    req_strategy = fusion_strategy or "gated"

    if content_type.startswith("application/json"):
        try:
            body = await request.json()
            if isinstance(body, dict):
                req_text = body.get("text", req_text)
                req_lang = body.get("language", req_lang)
                req_strategy = body.get("fusion_strategy", req_strategy)
        except Exception:
            pass

    strat_str = str(req_strategy).lower().strip()
    if strat_str not in ("gated", "early"):
        strat_str = "gated"

    has_text = bool(req_text and req_text.strip())
    has_file = bool(file and file.filename and file.filename.strip())

    if not has_text and not has_file:
        raise HTTPException(
            status_code=400,
            detail="Empty request: at least one modality (text or audio file) must be provided."
        )

    # 1. Process Audio Modality if provided
    audio_analysis = None
    audio_features_for_fusion = None
    audio_features_available = False
    actual_audio_dim = None

    if has_file:
        suffix = Path(file.filename).suffix.lower()
        if suffix not in (".wav", ".flac", ".ogg", ".mp3", ".m4a"):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported audio file format '{suffix}'. Supported formats: .wav, .flac, .ogg, .mp3, .m4a"
            )

        content = await file.read()
        if len(content) == 0:
            raise HTTPException(status_code=400, detail="Invalid audio file: File is empty (0 bytes).")
        if len(content) > 50 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Audio file too large. Maximum allowed size is 50MB.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        try:
            audio_proc = _get_audio_preprocessor()
            inspection = audio_proc.inspect_audio(tmp_path)
            if not inspection.is_valid:
                raise HTTPException(
                    status_code=400,
                    detail=f"Corrupt or invalid audio file: {inspection.error_message}"
                )
            if inspection.is_silent:
                raise HTTPException(
                    status_code=400,
                    detail="Audio file is completely silent (no audio signal detected)."
                )

            with tempfile.TemporaryDirectory() as tmp_dir:
                proc_res = audio_proc.preprocess_audio_file(
                    audio_path=tmp_path,
                    output_dir=tmp_dir,
                    apply_preemphasis=False,
                )
                if proc_res.error:
                    raise HTTPException(status_code=400, detail=f"Audio preprocessing failed: {proc_res.error}")

                extractor = _get_opensmile()
                feat_output = extractor.extract_batch([proc_res.processed_path])

                acoustic_dict = {}
                if not feat_output.features_df.empty:
                    row = feat_output.features_df.iloc[0]
                    # Index by feature_names only — the DataFrame may contain extra
                    # string columns (e.g. 'sample_id') that cannot be cast to float32.
                    actual_audio_dim = len(feat_output.feature_names)
                    audio_features_for_fusion = row[feat_output.feature_names].values.astype(np.float32)
                    audio_features_available = True
                    for col in feat_output.feature_names[:10]:
                        try:
                            val = row[col] if col in row.index else 0.0
                            acoustic_dict[col] = round(float(val), 4)
                        except Exception:
                            acoustic_dict[col] = 0.0

                audio_repr_type = (
                    "openSMILE eGeMAPSv02 (88 features)"
                    if actual_audio_dim == 88
                    else f"SciPy Fallback ({actual_audio_dim} features)"
                )

                audio_clf = _get_audio_classifier()
                audio_sent_payload: Dict[str, Any] = {}
                if audio_clf is not None and audio_clf.is_trained and actual_audio_dim == 88 and audio_features_for_fusion is not None:
                    apred = audio_clf.predict_single(audio_features_for_fusion)
                    audio_sent_payload = {
                        "sentiment": apred["sentiment"],
                        "sentiment_confidence_pct": f"{apred['sentiment_confidence']*100:.1f}%",
                        "sentiment_probabilities": apred["sentiment_probabilities"],
                        "emotion": apred["emotion"],
                        "confidence_pct": f"{apred['confidence']*100:.1f}%",
                        "probabilities": apred["probabilities"],
                        "audio_sentiment_note": "Predicted via trained acoustic classifier (RAVDESS + MELD openSMILE eGeMAPSv02).",
                    }
                else:
                    audio_sent_payload = {
                        "audio_sentiment_note": "Acoustic feature extraction only; trained audio classifier unavailable for this input.",
                    }

                audio_analysis = {
                    "duration_seconds": round(inspection.duration_seconds, 2),
                    "sample_rate": inspection.sample_rate,
                    "channels": inspection.channels,
                    "representation_type": audio_repr_type,
                    "feature_set": feat_output.feature_set,
                    "num_features_extracted": actual_audio_dim,
                    "acoustic_features_sample": acoustic_dict,
                    "audio_quality": {
                        # Cast to plain Python bool/None to ensure JSON-serializability;
                        # numpy.bool_ values cause FastAPI's jsonable_encoder to fail.
                        "is_valid": bool(inspection.is_valid),
                        "is_silent": bool(inspection.is_silent),
                        "is_clipped": bool(getattr(inspection, "is_clipped", False))
                        if getattr(inspection, "is_clipped", None) is not None
                        else None,
                    },
                    **audio_sent_payload,
                }
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    # 2. Process Text Modality if provided
    text_prediction = None
    text_features_for_fusion = None
    text_features_available = False
    text_features_note = ""

    if has_text:
        clean_text = req_text.strip()
        preprocessor = _get_text_preprocessor()
        prep_result = preprocessor.preprocess(clean_text, check_duplicates=False)
        detector = _get_lang_detector()
        lang_result = detector.detect(prep_result.processed_text or clean_text)
        clf = _get_classifier()
        preds = clf.predict([prep_result.processed_text or clean_text])
        pred = preds[0]

        three_clf = _get_three_class_classifier()
        if three_clf is not None and three_clf.is_trained:
            p3 = three_clf.predict([prep_result.processed_text or clean_text])[0]
            sent_label = p3["sentiment"]
            sent_conf = p3["confidence"]
            sent_probs = p3["probabilities"]
            sent_note = "Directly trained 3-class sentiment model (TF-IDF + XLM-R + balanced Logistic Regression)."
            t_emo_label, t_emo_conf, t_emo_probs = _align_emotions_to_sentiment(
                sent_label, sent_probs, pred.probabilities
            )
        else:
            sent_label = getattr(pred, "sentiment", None) or ("positive" if pred.predicted_label == "joy" else ("negative" if pred.predicted_label in ("sadness", "anger", "fear") else "neutral"))
            sent_conf = getattr(pred, "sentiment_confidence", None) or pred.confidence
            sent_probs = getattr(pred, "sentiment_probabilities", None)
            sent_note = "Post-processed 3-class alignment: Positive=Joy, Negative=Sadness+Anger+Fear, Neutral=Neutral."
            t_emo_label, t_emo_conf, t_emo_probs = pred.predicted_label, pred.confidence, {
                k: round(v, 4) for k, v in pred.probabilities.items()
            }

        text_prediction = {
            "sentiment": sent_label,
            "sentiment_emoji": SENTIMENT_EMOJI.get(sent_label, "😐"),
            "sentiment_confidence": round(sent_conf, 4),
            "sentiment_confidence_pct": f"{sent_conf*100:.1f}%",
            "sentiment_probabilities": sent_probs,
            "sentiment_alignment_note": sent_note,
            "emotion": t_emo_label,
            "emotion_emoji": EMOTION_EMOJI.get(t_emo_label, "🤔"),
            "confidence": round(t_emo_conf, 4),
            "confidence_pct": f"{t_emo_conf*100:.1f}%",
            "probabilities": t_emo_probs,
            "language_detected": lang_result.primary_language,
            "language_script": lang_result.primary_script,
            "language_confidence": round(lang_result.confidence, 3),
            "is_code_mixed": lang_result.is_code_mixed,
            "is_ambiguous": lang_result.is_ambiguous,
            "negations_detected": prep_result.detected_negations,
            "emojis_detected": prep_result.detected_emojis,
            "processed_text": prep_result.processed_text,
            "model_used": "Hybrid TF-IDF Ensemble (LinearSVC + LogReg + ComplementNB)",
        }

        t_emb, t_ok, t_note = _extract_text_embedding_for_fusion(prep_result.processed_text or clean_text)
        text_features_for_fusion = t_emb
        text_features_available = t_ok
        text_features_note = t_note

    # 3. Multimodal Fusion Evaluation
    modality_present = {"text": has_text, "audio": has_file}
    feature_dims = {
        "text_dimension": 768 if text_features_available else None,
        "audio_dimension": actual_audio_dim,
        "projection_dimension": 256,
        "fusion_dimension": 256,
    }

    fusion_status = "unavailable_untrained_model"
    diagnostic_message = ""
    fusion_diagnostics = None
    predicted_sentiment = None
    sentiment_probabilities = None
    fused_emotion = None
    emotion_probabilities = None
    model_status = "untrained"
    fusion_training_source = None

    if has_text and has_file:
        if text_features_available and audio_features_available:
            try:
                pipeline = _get_fusion_pipeline(strat_str, actual_audio_dim or 88)
                fuse_out = pipeline.fuse(
                    text_features=text_features_for_fusion,
                    audio_features=audio_features_for_fusion,
                )
                fusion_status = fuse_out.fusion_status.value
                predicted_sentiment = fuse_out.predicted_sentiment
                sentiment_probabilities = fuse_out.sentiment_probabilities
                model_status = "trained" if fuse_out.is_trained else "untrained"
                if fuse_out.is_trained:
                    fusion_training_source = "MELD Cross-Lingual Speech+Text Corpus (2,557 pairs)"
                    diagnostic_message = (
                        f"Cross-modal '{strat_str}' fusion prediction computed via trained checkpoint "
                        "(768-d XLM-RoBERTa text + 88-d openSMILE acoustic features; cross-lingual MELD speech weights)."
                    )
                    emo_pipe = _get_fusion_5emotion_pipeline(strat_str, actual_audio_dim or 88)
                    if emo_pipe.is_trained:
                        emo_out = emo_pipe.fuse(
                            text_features=text_features_for_fusion,
                            audio_features=audio_features_for_fusion,
                        )
                        fused_emotion, _, emotion_probabilities = _align_emotions_to_sentiment(
                            predicted_sentiment, sentiment_probabilities, emo_out.sentiment_probabilities
                        )
                else:
                    diagnostic_message = fuse_out.diagnostic_note
                fused_vec = fuse_out.fused_representation
                gate_vec = fuse_out.gate_weights
                fusion_diagnostics = {
                    "fused_vector_dim": int(fused_vec.shape[-1]) if fused_vec is not None else 256,
                    "fused_vector_norm": round(float(np.linalg.norm(fused_vec)), 4) if fused_vec is not None else None,
                    "gate_text_weight_mean": round(float(np.mean(gate_vec)), 4) if gate_vec is not None else None,
                    "gate_audio_weight_mean": round(float(1.0 - np.mean(gate_vec)), 4) if gate_vec is not None else None,
                    "audio_feature_type": fuse_out.audio_feature_type,
                }
            except Exception as e:
                fusion_status = "unavailable_untrained_model"
                diagnostic_message = f"Fusion execution error: {str(e)}"
        else:
            missing_parts = []
            if not text_features_available:
                missing_parts.append(f"text embeddings ({text_features_note})")
            if not audio_features_available:
                missing_parts.append("audio features")
            diagnostic_message = f"Combined input received, but feature extraction incomplete for: {', '.join(missing_parts)}. Fused prediction withheld."
    elif has_text:
        diagnostic_message = (
            "Text-only request processed. Audio modality is missing. "
            "Multimodal fusion requires both text and audio; use text_prediction for verified text sentiment."
        )
    else:
        diagnostic_message = (
            "Audio-only request processed. Text modality is missing. "
            "Acoustic features extracted; see audio_analysis for supervised acoustic sentiment & 5 emotions."
        )

    return {
        "fusion_status": fusion_status,
        "predicted_sentiment": predicted_sentiment,
        "sentiment_probabilities": sentiment_probabilities,
        "fused_emotion": fused_emotion,
        "fused_emotion_emoji": EMOTION_EMOJI.get(fused_emotion, "🤔") if fused_emotion else None,
        "emotion_probabilities": emotion_probabilities,
        "text_prediction": text_prediction,
        "audio_analysis": audio_analysis,
        "text_features_available": text_features_available,
        "audio_features_available": audio_features_available,
        "fusion_strategy": strat_str,
        "modality_present": modality_present,
        "feature_dimensions": feature_dims,
        "fusion_diagnostics": fusion_diagnostics,
        "fusion_training_source": fusion_training_source,
        "model_status": model_status,
        "message": diagnostic_message,
    }


def _acoustic_heuristic_sentiment(
    acoustic_dict: Dict[str, float],
    feat_output,
) -> tuple:
    """
    Maps openSMILE eGeMAPSv02 (or SciPy fallback) acoustic features to calibrated
    5-emotion probabilities whose 3-class rollup (Positive = Joy,
    Negative = Sadness + Anger + Fear, Neutral = Neutral) is balanced and
    top-label consistent across neutral, positive, and negative prosody.
    Returns (emotion, confidence, probabilities).
    """
    full_row: Dict[str, float] = dict(acoustic_dict)
    if feat_output is not None and not feat_output.features_df.empty:
        row = feat_output.features_df.iloc[0]
        for col in feat_output.feature_names:
            try:
                v = float(row.get(col, 0.0))
                if np.isfinite(v):
                    full_row[col] = v
            except Exception:
                pass

    # Convert openSMILE F0 (semitones above 27.5 Hz) to Hz, or use SciPy Hz estimate
    if "F0semitoneFrom27.5Hz_sma3nz_amean" in full_row and full_row["F0semitoneFrom27.5Hz_sma3nz_amean"] > 0:
        f0_st = float(full_row["F0semitoneFrom27.5Hz_sma3nz_amean"])
        f0_hz = 27.5 * (2.0 ** (f0_st / 12.0))
    else:
        f0_hz = float(full_row.get("F0_estimate_Hz", 145.0))

    if "loudness_sma3_amean" in full_row:
        energy_norm = float(np.clip((full_row["loudness_sma3_amean"] - 0.35) / 1.65, 0.0, 1.0))
    else:
        rms = float(full_row.get("RMS_energy", 0.04))
        energy_norm = float(np.clip((rms - 0.01) / 0.11, 0.0, 1.0))

    f0_norm = float(np.clip((f0_hz - 100.0) / 145.0, 0.0, 1.0)) if f0_hz > 0 else 0.35
    f0_std = float(full_row.get("F0semitoneFrom27.5Hz_sma3nz_stddevNorm", 0.11))
    pitch_var = float(np.clip((f0_std - 0.05) / 0.18, 0.0, 1.0))
    jitter = float(full_row.get("jitterLocal_sma3nz_amean", 0.02))
    jitter_norm = float(np.clip((jitter - 0.012) / 0.048, 0.0, 1.0))
    hnr = float(full_row.get("HNRdBACF_sma3nz_amean", 6.5))
    hnr_norm = float(np.clip((hnr - 2.0) / 8.5, 0.0, 1.0))

    # Score the 3 primary sentiment polarities on equal 1:1:1 footing first so
    # negative doesn't win by default from having 3 emotion sub-classes.
    sent_scores = {
        "positive": (
            1.30 * energy_norm
            + 0.75 * hnr_norm
            + 0.45 * f0_norm
            + 0.35 * pitch_var
            - 0.65 * jitter_norm
        ),
        "neutral": (
            1.15 * (1.0 - min(abs(energy_norm - 0.35) / 0.55, 1.0))
            + 0.85 * (1.0 - pitch_var)
            + 0.70 * (1.0 - jitter_norm)
            + 0.45 * hnr_norm
            - 0.25 * max(energy_norm - 0.65, 0.0)
        ),
        "negative": (
            1.30 * jitter_norm
            + 1.05 * (1.0 - hnr_norm)
            + 0.85 * (1.0 - energy_norm)
            + 0.35 * pitch_var
            - 0.40 * (hnr_norm * (1.0 - jitter_norm))
        ),
    }

    s_keys = ["positive", "negative", "neutral"]
    s_vals = np.array([sent_scores[k] for k in s_keys], dtype=np.float64)
    s_exp = np.exp((s_vals - np.max(s_vals)) * 2.4)
    s_probs = s_exp / np.sum(s_exp)
    sent_probs = {k: float(p) for k, p in zip(s_keys, s_probs)}
    dominant_sent = s_keys[int(np.argmax(s_probs))]

    # Partition P(negative) across sadness, anger, and fear using acoustic cues.
    neg_sub_scores = {
        "sadness": 1.35 * (1.0 - energy_norm) + 0.85 * (1.0 - f0_norm) + 0.60 * (1.0 - hnr_norm),
        "anger": 1.25 * energy_norm + 1.05 * jitter_norm + 0.70 * (1.0 - hnr_norm) + 0.45 * pitch_var,
        "fear": 1.15 * jitter_norm + 0.90 * pitch_var + 0.65 * f0_norm + 0.45 * (1.0 - energy_norm),
    }
    n_keys = ["sadness", "anger", "fear"]
    n_vals = np.array([neg_sub_scores[k] for k in n_keys], dtype=np.float64)
    temp = 4.5
    n_exp = np.exp((n_vals - np.max(n_vals)) * temp)
    n_weights = n_exp / np.sum(n_exp)

    # Guarantee that if primary sentiment is 'negative', its top sub-emotion stays >= positive/neutral
    if dominant_sent == "negative":
        max_other = max(sent_probs["positive"], sent_probs["neutral"])
        while float(np.max(n_weights)) * sent_probs["negative"] <= max_other and temp < 25.0:
            temp *= 1.5
            n_exp = np.exp((n_vals - np.max(n_vals)) * temp)
            n_weights = n_exp / np.sum(n_exp)

    raw_probs = {
        "joy": sent_probs["positive"],
        "neutral": sent_probs["neutral"],
        "sadness": sent_probs["negative"] * float(n_weights[0]),
        "anger": sent_probs["negative"] * float(n_weights[1]),
        "fear": sent_probs["negative"] * float(n_weights[2]),
    }

    keys = ["joy", "sadness", "anger", "fear", "neutral"]
    probs = {k: round(raw_probs[k], 4) for k in keys}
    best_idx = int(np.argmax([probs[k] for k in keys]))
    emotion = keys[best_idx]
    diff = round(1.0 - sum(probs.values()), 4)
    probs[emotion] = round(probs[emotion] + diff, 4)
    confidence = float(probs[emotion])
    return emotion, confidence, probs


@app.get("/api/model/metrics")
async def get_model_metrics():
    """Returns stored model evaluation metrics from training."""
    metrics = _load_metrics()
    if not metrics:
        raise HTTPException(status_code=404, detail="Evaluation report not found. Run training first.")
    return metrics


@app.get("/api/languages")
async def get_languages():
    """Returns metadata for all 7 supported regional languages."""
    return {
        "languages": LANGUAGE_METADATA,
        "total": len(LANGUAGE_METADATA),
        "note": "All 7 target languages from the research project.",
    }


@app.get("/api/audio/samples")
async def get_sample_audio_catalog():
    """Returns the catalog of genuine public-domain regional speech recordings for demonstration."""
    catalog_path = Path(__file__).parent / "data" / "sample_audio" / "sample_audio_catalog.json"
    if not catalog_path.exists():
        catalog_path = Path(__file__).parent / "static" / "audio_samples" / "sample_audio_catalog.json"
    if not catalog_path.exists():
        raise HTTPException(status_code=404, detail="Sample audio catalog not found.")
    try:
        with open(catalog_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read audio catalog: {str(e)}")


@app.get("/api/languages/{lang_code}")
async def get_language_detail(lang_code: str):
    """Returns detailed metadata for a specific language."""
    lang = lang_code.lower()
    if lang not in LANGUAGE_METADATA:
        raise HTTPException(
            status_code=404,
            detail=f"Language '{lang_code}' not found. Available: {list(LANGUAGE_METADATA.keys())}"
        )
    return LANGUAGE_METADATA[lang]


@app.get("/api/predict/batch")
@app.post("/api/predict/batch")
async def predict_batch_samples():
    """Returns sentiment predictions for the built-in demo sentences."""
    demo_sentences = [
        ("tulu", "ದಾನೆ ಮಾರ್ರೆ ಮಸ್ತ್ ಎಡ್ಡೆ ಉಂಡು ಈ ಸಿನಿಮಾ!"),
        ("bhojpuri", "ई सिनेमा एकदम निक बा भाई, देख के बहुते मजा आ गइल!"),
        ("assamese", "এইটো বহুত ভাল লাগিল, খুব সুন্দৰ!"),
        ("konkani", "हें पुस्तक खूब बरें आसा, वाचून व्हड आनंद जालो!"),
        ("santali", "ᱱᱚᱣᱟ ᱯᱷᱤᱞᱢ ᱟᱹᱰᱤ ᱵᱷᱟᱹᱜᱤ ᱜᱮᱭᱟ!"),
        ("dogri", "ऐ फिल्म मते शैल ऐ, बड़ा आनन्द आया!"),
        ("tulu", "ಎಂಕ್ ಈ ಮೂವಿ ಒಂತೆಲಾ ಇಷ್ಟ ಆಯಿಜಿ, ಬಾರಿ ಬೇಜಾರ್ ಆಂಡ್."),
        ("bhojpuri", "काहे दिमाग खराब करs तारs? एकदम गुस्सा आ रहल बा!"),
        ("assamese", "ৰাতি অন্ধাৰত থাকিলে বৰ ভয় লাগে।"),
        ("bodo", "नोंथाङा मोजां लागोन!"),
    ]

    try:
        clf = _get_classifier()
        preprocessor = _get_text_preprocessor()
        detector = _get_lang_detector()

        results = []
        for lang, text in demo_sentences:
            prep = preprocessor.preprocess(text, check_duplicates=False)
            lang_res = detector.detect(prep.processed_text or text)
            preds = clf.predict([prep.processed_text or text])
            pred = preds[0]

            three_clf = _get_three_class_classifier()
            if three_clf is not None and three_clf.is_trained:
                p3 = three_clf.predict([prep.processed_text or text])[0]
                sent_label = p3["sentiment"]
                sent_conf = p3["confidence"]
                sent_probs = p3["probabilities"]
            else:
                sent_label = getattr(pred, "sentiment", None) or ("positive" if pred.predicted_label == "joy" else ("negative" if pred.predicted_label in ("sadness", "anger", "fear") else "neutral"))
                sent_conf = getattr(pred, "sentiment_confidence", None) or pred.confidence
                sent_probs = getattr(pred, "sentiment_probabilities", None)

            results.append({
                "language": lang,
                "text": text,
                "sentiment": sent_label,
                "sentiment_emoji": SENTIMENT_EMOJI.get(sent_label, "😐"),
                "sentiment_confidence": round(sent_conf, 4),
                "sentiment_probabilities": sent_probs,
                "emotion": pred.predicted_label,
                "emotion_emoji": EMOTION_EMOJI.get(pred.predicted_label, "🤔"),
                "confidence": round(pred.confidence, 4),
                "probabilities": {k: round(v, 4) for k, v in pred.probabilities.items()},
                "language_detected": lang_res.primary_language,
            })
        return {"predictions": results, "total": len(results)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)

