"""Unit tests for XLM-RoBERTa and IndicBERT text processing pipelines."""

import pytest
import torch
import numpy as np
from src.text_processing.xlm_roberta import XLMRobertaProcessor, TextEmbeddingOutput
from src.text_processing.indicbert import IndicBERTProcessor
from src.data.schema import TextRecord, SentimentLabel


def test_xlm_roberta_language_coverage_reporting():
    """Verifies that XLM-R coverage notices factually state language representation realities."""
    tulu_notice = XLMRobertaProcessor.get_language_coverage_notice("tulu")
    assert "not include tulu" in tulu_notice.lower()
    assert "kannada subword" in tulu_notice.lower()

    santali_notice = XLMRobertaProcessor.get_language_coverage_notice("santali")
    assert "ol chiki" in santali_notice.lower()

    asm_notice = XLMRobertaProcessor.get_language_coverage_notice("assamese")
    assert "officially covers assamese" in asm_notice.lower()


def test_indicbert_language_coverage_verification():
    """Verifies IndicBERT language coverage verification matrix."""
    cov_asm = IndicBERTProcessor.verify_language_coverage("assamese")
    assert cov_asm.v1_supported is True
    assert cov_asm.v2_supported is True

    cov_tcy = IndicBERTProcessor.verify_language_coverage("tulu")
    assert cov_tcy.v1_supported is False
    assert cov_tcy.v2_supported is False

    cov_bho = IndicBERTProcessor.verify_language_coverage("bhojpuri")
    assert cov_bho.v2_supported is True


def test_embedding_pooling_methods():
    """Verifies that mean, cls, and max pooling operations compute valid tensor dimensions."""
    proc = XLMRobertaProcessor(pooling_method="mean")

    batch_size = 2
    seq_len = 5
    hidden_dim = 16

    # Fake hidden states and attention mask
    hidden_states = torch.ones((batch_size, seq_len, hidden_dim))
    attention_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])

    # Mean pooling
    proc.pooling_method = "mean"
    mean_pooled = proc._pool_embeddings(hidden_states, attention_mask)
    assert mean_pooled.shape == (batch_size, hidden_dim)

    # CLS pooling
    proc.pooling_method = "cls"
    cls_pooled = proc._pool_embeddings(hidden_states, attention_mask)
    assert cls_pooled.shape == (batch_size, hidden_dim)

    # Max pooling
    proc.pooling_method = "max"
    max_pooled = proc._pool_embeddings(hidden_states, attention_mask)
    assert max_pooled.shape == (batch_size, hidden_dim)


def test_fine_tune_insufficient_labeled_data_guard():
    """Verifies that attempting to fine-tune without sufficient labeled data reports untrained status."""
    proc = XLMRobertaProcessor()
    # Provide only 2 samples (below minimum required 6)
    records = [
        TextRecord(sample_id="1", text="Good", language="tulu", sentiment=SentimentLabel.POSITIVE),
        TextRecord(sample_id="2", text="Bad", language="tulu", sentiment=SentimentLabel.NEGATIVE),
    ]

    res = proc.fine_tune(records)
    assert res["trained"] is False
    assert "sentiment classification has not yet been trained" in res["status"]


def test_convert_emotions_to_sentiment_positive_mapping():
    """Verifies that Joy maps to Positive and probabilities sum exactly to 1.0."""
    from src.text_processing.hybrid_classifier import convert_emotions_to_sentiment

    emotion_probs = {"joy": 0.70, "sadness": 0.10, "anger": 0.05, "fear": 0.05, "neutral": 0.10}
    label, conf, sent_probs = convert_emotions_to_sentiment(emotion_probs)

    assert label == "positive"
    assert sent_probs["positive"] == 0.70
    assert sent_probs["negative"] == 0.20  # 0.10 + 0.05 + 0.05
    assert sent_probs["neutral"] == 0.10
    assert pytest.approx(sum(sent_probs.values()), abs=1e-4) == 1.0


def test_convert_emotions_to_sentiment_negative_aggregation():
    """Verifies that Sadness + Anger + Fear aggregate into Negative."""
    from src.text_processing.hybrid_classifier import convert_emotions_to_sentiment

    emotion_probs = {"joy": 0.10, "sadness": 0.40, "anger": 0.30, "fear": 0.15, "neutral": 0.05}
    label, conf, sent_probs = convert_emotions_to_sentiment(emotion_probs)

    assert label == "negative"
    assert sent_probs["negative"] == 0.85  # 0.40 + 0.30 + 0.15
    assert sent_probs["positive"] == 0.10
    assert sent_probs["neutral"] == 0.05
    assert pytest.approx(sum(sent_probs.values()), abs=1e-4) == 1.0


def test_convert_emotions_to_sentiment_neutral_dominant():
    """Verifies that dominant Neutral probability yields Neutral sentiment."""
    from src.text_processing.hybrid_classifier import convert_emotions_to_sentiment

    emotion_probs = {"joy": 0.15, "sadness": 0.10, "anger": 0.05, "fear": 0.05, "neutral": 0.65}
    label, conf, sent_probs = convert_emotions_to_sentiment(emotion_probs)

    assert label == "neutral"
    assert sent_probs["neutral"] == 0.65
    assert pytest.approx(sum(sent_probs.values()), abs=1e-4) == 1.0


def test_convert_emotions_to_sentiment_safe_edge_cases():
    """Verifies that empty dict, zero values, and invalid inputs are handled safely."""
    from src.text_processing.hybrid_classifier import convert_emotions_to_sentiment

    # Empty dictionary
    lbl, conf, probs = convert_emotions_to_sentiment({})
    assert lbl in ("positive", "negative", "neutral")
    assert pytest.approx(sum(probs.values()), abs=1e-3) == 1.0

    # All zeros
    lbl, conf, probs = convert_emotions_to_sentiment({"joy": 0.0, "sadness": 0.0, "neutral": 0.0})
    assert pytest.approx(sum(probs.values()), abs=1e-3) == 1.0

    # Unnormalized inputs
    lbl, conf, probs = convert_emotions_to_sentiment({"joy": 10.0, "sadness": 10.0, "neutral": 20.0})
    assert pytest.approx(sum(probs.values()), abs=1e-4) == 1.0
    assert probs["positive"] == 0.25
    assert probs["negative"] == 0.25
    assert probs["neutral"] == 0.50


def test_hybrid_sentiment_classifier_inference_includes_3class_sentiment():
    """Verifies that HybridSentimentClassifier.predict() includes 3-class sentiment fields."""
    from src.text_processing.hybrid_classifier import HybridSentimentClassifier

    clf = HybridSentimentClassifier()
    clf.load("models/hybrid_sentiment")
    preds = clf.predict(["ದಾನೆ ಮಾರ್ರೆ ಮಸ್ತ್ ಎಡ್ಡೆ ಉಂಡು!"])

    assert len(preds) == 1
    p = preds[0]
    # Check 5-emotion fields preserved
    assert p.predicted_label is not None
    assert isinstance(p.probabilities, dict)
    # Check 3-class sentiment fields populated
    assert p.sentiment in ("positive", "negative", "neutral")
    assert 0.0 <= p.sentiment_confidence <= 1.0
    assert set(p.sentiment_probabilities.keys()) == {"positive", "negative", "neutral"}
    assert pytest.approx(sum(p.sentiment_probabilities.values()), abs=1e-3) == 1.0
