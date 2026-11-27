"""Unit and integration tests for Module 3: Multimodal Fusion Architecture."""

import pytest
import numpy as np
import torch
from pathlib import Path

from src.fusion.multimodal_fusion import (
    FusionStrategy,
    FusionModelStatus,
    AudioFeatureType,
    TextProjectionLayer,
    AudioProjectionLayer,
    EarlyFusionModule,
    GatedMultimodalFusionModule,
    MultimodalSentimentModel,
    MultimodalFusionPipeline,
)


def test_text_projection_dimensions():
    """Verifies that TextProjectionLayer maps arbitrary sequence/batch embeddings to proj_dim."""
    batch_size = 4
    text_in_dim = 768
    proj_dim = 256

    layer = TextProjectionLayer(in_dim=text_in_dim, proj_dim=proj_dim)
    dummy_text = torch.randn(batch_size, text_in_dim)
    out = layer(dummy_text)

    assert out.shape == (batch_size, proj_dim)
    assert not torch.isnan(out).any()


def test_audio_projection_dimensions_opensmile_and_xlsr():
    """Verifies that AudioProjectionLayer handles both 88-d openSMILE and 1024-d XLS-R inputs."""
    batch_size = 3
    proj_dim = 256

    # 1. openSMILE eGeMAPSv02 (88-d)
    layer_smile = AudioProjectionLayer(in_dim=88, proj_dim=proj_dim)
    dummy_smile = torch.randn(batch_size, 88)
    out_smile = layer_smile(dummy_smile)
    assert out_smile.shape == (batch_size, proj_dim)

    # 2. XLS-R speech embeddings (1024-d)
    layer_xlsr = AudioProjectionLayer(in_dim=1024, proj_dim=proj_dim)
    dummy_xlsr = torch.randn(batch_size, 1024)
    out_xlsr = layer_xlsr(dummy_xlsr)
    assert out_xlsr.shape == (batch_size, proj_dim)


def test_early_fusion_dimensions():
    """Verifies early fusion via concatenation followed by joint projection."""
    batch_size = 4
    proj_dim = 256
    fusion_dim = 128

    module = EarlyFusionModule(proj_dim=proj_dim, fusion_dim=fusion_dim)
    h_text = torch.randn(batch_size, proj_dim)
    h_audio = torch.randn(batch_size, proj_dim)

    fused, gate = module(h_text, h_audio)
    assert fused.shape == (batch_size, fusion_dim)
    assert gate is None  # Early fusion has no gating weights


def test_gated_fusion_output_dimensions_and_gate_weights():
    """Verifies gated multimodal fusion output shape and valid sigmoid gating range [0, 1]."""
    batch_size = 4
    proj_dim = 256
    fusion_dim = 256

    module = GatedMultimodalFusionModule(proj_dim=proj_dim, fusion_dim=fusion_dim)
    h_text = torch.randn(batch_size, proj_dim)
    h_audio = torch.randn(batch_size, proj_dim)

    fused, gate = module(h_text, h_audio)
    assert fused.shape == (batch_size, fusion_dim)
    assert gate is not None
    assert gate.shape == (batch_size, proj_dim)
    # Gating vector must strictly be in (0, 1)
    assert (gate >= 0.0).all() and (gate <= 1.0).all()


def test_missing_text_modality_handling():
    """Verifies that supplying audio only reports missing text without inventing sentiment."""
    pipeline = MultimodalFusionPipeline(text_dim=768, audio_dim=88)
    dummy_audio = np.random.randn(2, 88).astype(np.float32)

    res = pipeline.fuse(text_features=None, audio_features=dummy_audio)

    assert res.modality_present["text"] is False
    assert res.modality_present["audio"] is True
    assert res.predicted_sentiment is None
    assert res.sentiment_probabilities is None
    assert res.fusion_status == FusionModelStatus.UNAVAILABLE_UNTRAINED_MODEL
    assert "Text modality is missing" in res.diagnostic_note


def test_missing_audio_modality_handling():
    """Verifies that supplying text only reports missing audio without mislabeling as multimodal."""
    pipeline = MultimodalFusionPipeline(text_dim=768, audio_dim=88)
    dummy_text = np.random.randn(2, 768).astype(np.float32)

    res = pipeline.fuse(text_features=dummy_text, audio_features=None)

    assert res.modality_present["text"] is True
    assert res.modality_present["audio"] is False
    assert res.predicted_sentiment is None
    assert res.sentiment_probabilities is None
    assert res.fusion_status == FusionModelStatus.UNAVAILABLE_UNTRAINED_MODEL
    assert "Audio modality is missing" in res.diagnostic_note


def test_invalid_feature_dimensions_rejection():
    """Verifies that incompatible dimensions are strictly caught rather than silently corrupted."""
    pipeline = MultimodalFusionPipeline(text_dim=768, audio_dim=88)

    # 1. Invalid text dimension (512 instead of 768)
    with pytest.raises(ValueError, match="Configured text_dim is 768"):
        pipeline.fuse(text_features=np.random.randn(1, 512), audio_features=np.random.randn(1, 88))

    # 2. Invalid audio dimension (10-feature fallback supplied to 88-d pipeline)
    with pytest.raises(ValueError, match="Configured audio_dim is 88"):
        pipeline.fuse(text_features=np.random.randn(1, 768), audio_features=np.random.randn(1, 10))


def test_checkpoint_save_and_load(tmp_path):
    """Verifies full serialization and deserialization of the multimodal fusion pipeline."""
    ckpt_file = tmp_path / "fusion_checkpoint.pt"

    pipeline = MultimodalFusionPipeline(text_dim=768, audio_dim=88, proj_dim=128, fusion_dim=128)
    saved_path = pipeline.save_checkpoint(ckpt_file)
    assert Path(saved_path).exists()

    # Load into a new pipeline
    new_pipeline = MultimodalFusionPipeline(text_dim=768, audio_dim=88, proj_dim=128, fusion_dim=128)
    new_pipeline.load_checkpoint(ckpt_file)

    # Dimension mismatch guard
    mismatched_pipeline = MultimodalFusionPipeline(text_dim=512, audio_dim=88)
    with pytest.raises(ValueError, match="does not match pipeline dimensions"):
        mismatched_pipeline.load_checkpoint(ckpt_file)


def test_untrained_status_prevents_misleading_fused_predictions():
    """CRITICAL RESEARCH INTEGRITY: Untrained model must not return synthetic sentiment predictions."""
    pipeline = MultimodalFusionPipeline(text_dim=768, audio_dim=88)
    assert pipeline.is_trained is False
    assert pipeline.status == FusionModelStatus.UNTRAINED

    dummy_text = np.random.randn(1, 768).astype(np.float32)
    dummy_audio = np.random.randn(1, 88).astype(np.float32)

    res = pipeline.fuse(text_features=dummy_text, audio_features=dummy_audio)

    # Must withhold sentiment label
    assert res.predicted_sentiment is None
    assert res.sentiment_probabilities is None
    assert res.fusion_status == FusionModelStatus.UNAVAILABLE_UNTRAINED_MODEL
    # But representation computation must be valid
    assert res.fused_representation is not None
    assert res.fused_representation.shape == (1, 256)
    assert "classification head is untrained" in res.diagnostic_note


def test_trained_fusion_model_inference_flow():
    """Verifies that once explicitly marked trained, the model computes valid 3-class sentiment."""
    pipeline = MultimodalFusionPipeline(text_dim=768, audio_dim=88, num_classes=3)
    pipeline.is_trained = True  # Simulate loaded trained checkpoint

    dummy_text = np.random.randn(1, 768).astype(np.float32)
    dummy_audio = np.random.randn(1, 88).astype(np.float32)

    res = pipeline.fuse(text_features=dummy_text, audio_features=dummy_audio)

    assert res.is_trained is True
    assert res.predicted_sentiment in ("positive", "negative", "neutral")
    assert set(res.sentiment_probabilities.keys()) == {"positive", "negative", "neutral"}
    assert pytest.approx(sum(res.sentiment_probabilities.values()), abs=1e-3) == 1.0


def test_unified_interface_multimodal_fusion():
    """Verifies that unified interface exposes fuse_multimodal_features seamlessly."""
    from src.unified_interface import fuse_multimodal_features

    dummy_text = np.random.randn(2, 768).astype(np.float32)
    dummy_audio = np.random.randn(2, 88).astype(np.float32)

    res = fuse_multimodal_features(text_features=dummy_text, audio_features=dummy_audio)
    assert res.fused_representation.shape == (2, 256)
    assert res.is_trained is False

