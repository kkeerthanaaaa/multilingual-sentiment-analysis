"""Multimodal fusion module exports."""

from src.fusion.multimodal_fusion import (
    FusionStrategy,
    FusionModelStatus,
    AudioFeatureType,
    MultimodalFusionOutput,
    TextProjectionLayer,
    AudioProjectionLayer,
    EarlyFusionModule,
    GatedMultimodalFusionModule,
    MultimodalSentimentModel,
    MultimodalFusionPipeline,
)

__all__ = [
    "FusionStrategy",
    "FusionModelStatus",
    "AudioFeatureType",
    "MultimodalFusionOutput",
    "TextProjectionLayer",
    "AudioProjectionLayer",
    "EarlyFusionModule",
    "GatedMultimodalFusionModule",
    "MultimodalSentimentModel",
    "MultimodalFusionPipeline",
]

