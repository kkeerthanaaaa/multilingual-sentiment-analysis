"""Unit and integration tests for Stage 5.1: Three-Class Sentiment Classifier."""

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from src.text_processing.three_class_classifier import (
    ThreeClassSentimentClassifier,
    map_emotion_to_three_class,
    THREE_CLASSES,
)
from app import app

client = TestClient(app)


def test_three_class_label_mapping():
    """Verifies the derived 3-class mapping rules."""
    assert map_emotion_to_three_class("joy") == "positive"
    assert map_emotion_to_three_class("happy") == "positive"
    assert map_emotion_to_three_class("sadness") == "negative"
    assert map_emotion_to_three_class("anger") == "negative"
    assert map_emotion_to_three_class("fear") == "negative"
    assert map_emotion_to_three_class("neutral") == "neutral"
    # Fallback to neutral for unknown labels
    assert map_emotion_to_three_class("unknown") == "neutral"


def test_three_class_model_fit_and_metrics():
    """Verifies training ThreeClassSentimentClassifier directly on 3 classes."""
    train_texts = [
        "ದಾನೆ ಮಾರ್ರೆ ಮಸ್ತ್ ಎಡ್ಡೆ ಉಂಡು!",
        "ई सिनेमा एकदम निक बा भाई!",
        "এইটো বহুত ভাল লাগিল!",
        "ಬಾರಿ ಬೇಜಾರ್ ಆಂಡ್ ಮೂವಿ ನೋಡಿ.",
        "एकदम बकवास सिनेमा बा!",
        "বেয়া অভিজ্ঞতা, একেবাৰে ভাল নহয়.",
        "ಇದು ಸಾಧಾರಣವಾಗಿದೆ, ವಿಶೇಷವೇನೂ ಇಲ್ಲ.",
        "ठिक-ठाक बा, ना निक ना खराब.",
    ]
    train_labels = [
        "positive",
        "positive",
        "positive",
        "negative",
        "negative",
        "negative",
        "neutral",
        "neutral",
    ]

    clf = ThreeClassSentimentClassifier(max_iter=200, random_state=42)
    metrics = clf.fit(train_texts, train_labels)

    assert clf.is_trained
    assert metrics["overall_accuracy"] >= 0.70
    assert metrics["macro_f1"] > 0.0
    assert set(metrics["classes"]) == {"negative", "neutral", "positive"}
    assert "confusion_matrix" in metrics
    assert len(metrics["confusion_matrix"]) == 3


def test_saved_three_class_checkpoint_reloadable():
    """Verifies that saved 3-class model checkpoint exists and can be reloaded."""
    ckpt_dir = Path("models/three_class_sentiment")
    assert ckpt_dir.exists(), "models/three_class_sentiment directory does not exist"
    model_file = ckpt_dir / "three_class_sentiment_pipeline.joblib"
    assert model_file.exists(), f"Model file not found: {model_file}"

    clf = ThreeClassSentimentClassifier()
    clf.load(ckpt_dir)
    assert clf.is_trained
    assert set(clf.classes) == {"negative", "neutral", "positive"}

    # Run inference
    preds = clf.predict(["ದಾನೆ ಮಾರ್ರೆ ಮಸ್ತ್ ಎಡ್ಡೆ ಉಂಡು!"])
    assert len(preds) == 1
    p = preds[0]
    assert p["sentiment"] in ("positive", "negative", "neutral")
    assert 0.0 <= p["confidence"] <= 1.0
    assert set(p["probabilities"].keys()) == {"negative", "neutral", "positive"}
    assert pytest.approx(sum(p["probabilities"].values()), abs=1e-3) == 1.0


def test_three_class_probability_normalization():
    """Verifies that predicted probabilities across all 3 classes sum exactly to 1.0."""
    clf = ThreeClassSentimentClassifier()
    clf.load("models/three_class_sentiment")

    test_samples = [
        "ದಾನೆ ಮಾರ್ರೆ ಮಸ್ತ್ ಎಡ್ಡೆ ಉಂಡು!",
        "काहे दिमाग खराब करs तारs?",
        "हें पुस्तक खूब बरें आसा!",
        "ৰাতি অন্ধাৰত থাকিলে বৰ ভয় লাগে।",
    ]
    preds = clf.predict(test_samples)
    assert len(preds) == len(test_samples)

    for p in preds:
        probs = p["probabilities"]
        assert set(probs.keys()) == {"negative", "neutral", "positive"}
        for prob_val in probs.values():
            assert 0.0 <= prob_val <= 1.0
        assert pytest.approx(sum(probs.values()), abs=1e-3) == 1.0


def test_api_predict_text_uses_three_class_model():
    """Verifies that POST /api/predict/text returns direct 3-class predictions and preserves 5 emotions."""
    res = client.post(
        "/api/predict/text",
        json={"text": "ದಾನೆ ಮಾರ್ರೆ ಮಸ್ತ್ ಎಡ್ಡೆ ಉಂಡು!", "language": "tcy"}
    )
    assert res.status_code == 200
    d = res.json()

    # Direct 3-class output verification
    assert d["sentiment"] == "positive"
    assert 0.0 <= d["sentiment_confidence"] <= 1.0
    assert set(d["sentiment_probabilities"].keys()) == {"negative", "neutral", "positive"}
    assert pytest.approx(sum(d["sentiment_probabilities"].values()), abs=1e-3) == 1.0
    assert "Directly trained 3-class sentiment model" in d["sentiment_alignment_note"]
    assert "three_class_model_used" in d

    # 5-emotion backward compatibility verification
    assert d["emotion"] == "joy"
    assert d["confidence"] > 0
    assert set(d["probabilities"].keys()) == {"joy", "sadness", "anger", "fear", "neutral"}


def test_api_health_includes_three_class_status():
    """Verifies that GET /api/health reports 3-class model status."""
    res = client.get("/api/health")
    assert res.status_code == 200
    d = res.json()
    assert d["status"] == "ok"
    assert d["model_loaded"] is True
    assert d["three_class_model_loaded"] is True
    assert set(d["sentiment_classes"]) == {"negative", "neutral", "positive"}

