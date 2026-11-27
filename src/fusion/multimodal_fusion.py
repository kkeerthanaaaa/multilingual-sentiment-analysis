"""Multilingual multimodal fusion architecture for regional Indian languages.

Provides cross-modal feature projection, normalization, early fusion (concatenation),
and gated multimodal fusion with dynamic modality weighting. Adheres strictly to
research integrity constraints:
- Operates on configurable dimensions (compatible with XLM-R 768-d, IndicBERT 768-d,
  XLS-R 1024-d, openSMILE eGeMAPSv02 88-d, and signal fallbacks).
- Explicitly tracks training status (UNTRAINED, TRAINED, UNAVAILABLE).
- Refuses to fabricate sentiment predictions when untrained.
- Handles missing modalities safely without mislabeling single-modality outputs
  as multimodal predictions.
"""

import math
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.logging_config import setup_logger

logger = setup_logger(__name__)


class FusionStrategy(str, Enum):
    """Supported multimodal fusion strategies."""
    EARLY = "early"          # Feature concatenation + joint projection
    GATED = "gated"          # Learnable element-wise gating mechanism


class FusionModelStatus(str, Enum):
    """Explicit lifecycle status for multimodal fusion models."""
    UNTRAINED = "untrained"
    TRAINED = "trained"
    UNAVAILABLE_UNTRAINED_MODEL = "unavailable_untrained_model"


class AudioFeatureType(str, Enum):
    """Identifies the specific audio representation representation used."""
    XLSR_EMBEDDINGS = "xlsr_embeddings"              # Dense 1024-d speech embeddings
    OPENSMILE_EGEMAPS = "opensmile_egemaps"          # 88-d eGeMAPSv02 acoustic parameters
    OPENSMILE_COMPARE = "opensmile_compare"          # 6373-d ComParE acoustic parameters
    SCIPY_FALLBACK = "scipy_fallback"                # 10-d basic acoustic fallback
    CUSTOM = "custom"


@dataclass
class MultimodalFusionOutput:
    """Standardized output container for multimodal fusion operations."""
    fused_representation: Optional[np.ndarray] = None    # Shape: (N, fusion_dim)
    fusion_strategy: str = "gated"
    fusion_status: FusionModelStatus = FusionModelStatus.UNTRAINED
    gate_weights: Optional[np.ndarray] = None            # Shape: (N, proj_dim) or (N, 1)
    predicted_sentiment: Optional[str] = None            # Positive, Negative, Neutral (only if trained)
    sentiment_probabilities: Optional[Dict[str, float]] = None
    is_trained: bool = False
    modality_present: Dict[str, bool] = field(default_factory=lambda: {"text": False, "audio": False})
    audio_feature_type: Optional[str] = None
    text_dim: Optional[int] = None
    audio_dim: Optional[int] = None
    diagnostic_note: str = ""


# ─────────────────────────────────────────────────────────────────────────────
# PyTorch Neural Submodules
# ─────────────────────────────────────────────────────────────────────────────

class TextProjectionLayer(nn.Module):
    """Projects text representation (e.g., 768-d transformer embeddings) to shared latent dim."""

    def __init__(self, in_dim: int = 768, proj_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.in_dim = in_dim
        self.proj_dim = proj_dim
        self.layer_norm = nn.LayerNorm(in_dim)
        self.fc = nn.Linear(in_dim, proj_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.size(-1) != self.in_dim:
            raise ValueError(f"Expected text input dimension {self.in_dim}, but got {x.size(-1)}")
        h = self.layer_norm(x)
        h = self.fc(h)
        h = self.activation(h)
        h = self.dropout(h)
        return h


class AudioProjectionLayer(nn.Module):
    """Projects audio representation (XLS-R 1024-d or openSMILE 88-d) to shared latent dim."""

    def __init__(self, in_dim: int = 88, proj_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.in_dim = in_dim
        self.proj_dim = proj_dim
        self.layer_norm = nn.LayerNorm(in_dim)
        self.fc = nn.Linear(in_dim, proj_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if x.size(-1) != self.in_dim:
            raise ValueError(f"Expected audio input dimension {self.in_dim}, but got {x.size(-1)}")
        h = self.layer_norm(x)
        h = self.fc(h)
        h = self.activation(h)
        h = self.dropout(h)
        return h


class EarlyFusionModule(nn.Module):
    """Early fusion by concatenating projected text and audio representations."""

    def __init__(self, proj_dim: int = 256, fusion_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.proj_dim = proj_dim
        self.fusion_dim = fusion_dim
        self.joint_fc = nn.Linear(proj_dim * 2, fusion_dim)
        self.layer_norm = nn.LayerNorm(fusion_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, h_text: torch.Tensor, h_audio: torch.Tensor) -> Tuple[torch.Tensor, None]:
        if h_text.shape != h_audio.shape:
            raise ValueError(f"Shape mismatch for early fusion: text {h_text.shape} vs audio {h_audio.shape}")
        # Concatenate along feature dimension
        concat = torch.cat([h_text, h_audio], dim=-1)
        fused = self.joint_fc(concat)
        fused = self.layer_norm(fused)
        fused = self.activation(fused)
        fused = self.dropout(fused)
        return fused, None


class GatedMultimodalFusionModule(nn.Module):
    """Gated multimodal fusion with learnable dimension-wise gating.

    Calculates:
        z = sigmoid(W_g * [h_text; h_audio] + b_g)
        h_fused = z * h_text + (1 - z) * h_audio
        output = LayerNorm(GELU(W_out * h_fused + b_out))
    """

    def __init__(self, proj_dim: int = 256, fusion_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.proj_dim = proj_dim
        self.fusion_dim = fusion_dim
        # Gating network produces a gating vector z in (0, 1)^proj_dim
        self.gate_fc = nn.Linear(proj_dim * 2, proj_dim)
        self.out_fc = nn.Linear(proj_dim, fusion_dim)
        self.layer_norm = nn.LayerNorm(fusion_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, h_text: torch.Tensor, h_audio: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if h_text.shape != h_audio.shape:
            raise ValueError(f"Shape mismatch for gated fusion: text {h_text.shape} vs audio {h_audio.shape}")
        concat = torch.cat([h_text, h_audio], dim=-1)
        z = torch.sigmoid(self.gate_fc(concat))  # Shape: (N, proj_dim)
        # Gated combination
        h_fused = z * h_text + (1.0 - z) * h_audio
        out = self.out_fc(h_fused)
        out = self.layer_norm(out)
        out = self.activation(out)
        out = self.dropout(out)
        return out, z


class MultimodalSentimentModel(nn.Module):
    """Full multimodal neural model containing projections, fusion, and sentiment classifier head."""

    def __init__(
        self,
        text_dim: int = 768,
        audio_dim: int = 88,
        proj_dim: int = 256,
        fusion_dim: int = 256,
        num_classes: int = 3,
        fusion_strategy: FusionStrategy = FusionStrategy.GATED,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.text_dim = text_dim
        self.audio_dim = audio_dim
        self.proj_dim = proj_dim
        self.fusion_dim = fusion_dim
        self.num_classes = num_classes
        self.fusion_strategy = fusion_strategy

        self.text_proj = TextProjectionLayer(in_dim=text_dim, proj_dim=proj_dim, dropout=dropout)
        self.audio_proj = AudioProjectionLayer(in_dim=audio_dim, proj_dim=proj_dim, dropout=dropout)

        if fusion_strategy == FusionStrategy.EARLY:
            self.fusion_layer = EarlyFusionModule(proj_dim=proj_dim, fusion_dim=fusion_dim, dropout=dropout)
        else:
            self.fusion_layer = GatedMultimodalFusionModule(proj_dim=proj_dim, fusion_dim=fusion_dim, dropout=dropout)

        self.classifier_head = nn.Linear(fusion_dim, num_classes)

    def forward(
        self,
        text_features: torch.Tensor,
        audio_features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass through projections, fusion, and classification head.

        Returns:
            Tuple of (logits, fused_representation, gate_weights)
        """
        h_text = self.text_proj(text_features)
        h_audio = self.audio_proj(audio_features)
        fused, gate = self.fusion_layer(h_text, h_audio)
        logits = self.classifier_head(fused)
        return logits, fused, gate


# ─────────────────────────────────────────────────────────────────────────────
# High-Level Multimodal Fusion Pipeline
# ─────────────────────────────────────────────────────────────────────────────

class MultimodalFusionPipeline:
    """High-level pipeline managing multimodal fusion for regional Indian languages.

    Provides feature validation, dimension projection, multimodal combination,
    checkpoint persistence, and explicit training status guarding.
    """

    CLASS_NAMES = ["positive", "negative", "neutral"]
    EMOTION_CLASS_NAMES = ["joy", "sadness", "anger", "fear", "neutral"]

    def __init__(
        self,
        text_dim: int = 768,
        audio_dim: int = 88,
        proj_dim: int = 256,
        fusion_dim: int = 256,
        num_classes: int = 3,
        fusion_strategy: Union[FusionStrategy, str] = FusionStrategy.GATED,
        device: Optional[str] = None,
        class_names: Optional[List[str]] = None,
    ):
        self.text_dim = text_dim
        self.audio_dim = audio_dim
        self.proj_dim = proj_dim
        self.fusion_dim = fusion_dim
        self.num_classes = num_classes
        if class_names is not None:
            self.class_names = list(class_names)
        elif num_classes == 5:
            self.class_names = list(self.EMOTION_CLASS_NAMES)
        else:
            self.class_names = list(self.CLASS_NAMES)
        self.strategy = (
            fusion_strategy
            if isinstance(fusion_strategy, FusionStrategy)
            else FusionStrategy(str(fusion_strategy).lower())
        )

        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = MultimodalSentimentModel(
            text_dim=self.text_dim,
            audio_dim=self.audio_dim,
            proj_dim=self.proj_dim,
            fusion_dim=self.fusion_dim,
            num_classes=self.num_classes,
            fusion_strategy=self.strategy,
        ).to(self.device)
        self.model.eval()

        self.status = FusionModelStatus.UNTRAINED
        self.is_trained = False

    def identify_audio_feature_type(self, dim: int) -> AudioFeatureType:
        """Determines the specific acoustic/speech representation based on dimension."""
        if dim == 1024:
            return AudioFeatureType.XLSR_EMBEDDINGS
        elif dim == 88:
            return AudioFeatureType.OPENSMILE_EGEMAPS
        elif dim == 6373:
            return AudioFeatureType.OPENSMILE_COMPARE
        elif dim == 10:
            return AudioFeatureType.SCIPY_FALLBACK
        return AudioFeatureType.CUSTOM

    def validate_inputs(
        self,
        text_features: Optional[Union[np.ndarray, torch.Tensor]],
        audio_features: Optional[Union[np.ndarray, torch.Tensor]],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[AudioFeatureType]]:
        """Validates feature tensors and verifies dimension compatibility."""
        t_tensor = None
        a_tensor = None
        a_type = None

        if text_features is not None:
            if isinstance(text_features, np.ndarray):
                t_tensor = torch.from_numpy(text_features).float()
            elif isinstance(text_features, torch.Tensor):
                t_tensor = text_features.float()
            else:
                raise TypeError(f"Unsupported text_features type: {type(text_features)}")

            if t_tensor.dim() == 1:
                t_tensor = t_tensor.unsqueeze(0)
            if t_tensor.size(-1) != self.text_dim:
                raise ValueError(
                    f"Configured text_dim is {self.text_dim}, but supplied text features have shape {t_tensor.shape} (dim={t_tensor.size(-1)})."
                )

        if audio_features is not None:
            if isinstance(audio_features, np.ndarray):
                a_tensor = torch.from_numpy(audio_features).float()
            elif isinstance(audio_features, torch.Tensor):
                a_tensor = audio_features.float()
            else:
                raise TypeError(f"Unsupported audio_features type: {type(audio_features)}")

            if a_tensor.dim() == 1:
                a_tensor = a_tensor.unsqueeze(0)
            actual_audio_dim = a_tensor.size(-1)
            a_type = self.identify_audio_feature_type(actual_audio_dim)

            if actual_audio_dim != self.audio_dim:
                # Do NOT silently substitute 10-feature fallback for 88-feature representation
                raise ValueError(
                    f"Configured audio_dim is {self.audio_dim}, but supplied audio features have dimension {actual_audio_dim} "
                    f"({a_type.value}). Reinitialize MultimodalFusionPipeline with audio_dim={actual_audio_dim} if intentional."
                )

        return t_tensor, a_tensor, a_type

    def fuse(
        self,
        text_features: Optional[Union[np.ndarray, torch.Tensor]] = None,
        audio_features: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> MultimodalFusionOutput:
        """Executes multimodal fusion with strict adherence to research integrity.

        Handles:
        1. Text-only input -> reports missing audio, does not label as multimodal.
        2. Audio-only input -> reports missing text, does not invent sentiment.
        3. Multimodal input -> extracts fused representation; produces prediction
           ONLY if the fusion model has been trained.
        """
        t_tensor, a_tensor, a_type = self.validate_inputs(text_features, audio_features)

        has_text = t_tensor is not None
        has_audio = a_tensor is not None

        # Case 1: Missing both modalities
        if not has_text and not has_audio:
            return MultimodalFusionOutput(
                fusion_status=FusionModelStatus.UNAVAILABLE_UNTRAINED_MODEL,
                modality_present={"text": False, "audio": False},
                diagnostic_note="Neither text nor audio features provided to multimodal fusion pipeline.",
            )

        # Case 2: Text only (missing audio modality)
        if has_text and not has_audio:
            with torch.no_grad():
                h_text = self.model.text_proj(t_tensor.to(self.device)).cpu().numpy()
            return MultimodalFusionOutput(
                fused_representation=h_text,
                fusion_strategy=self.strategy.value,
                fusion_status=FusionModelStatus.UNAVAILABLE_UNTRAINED_MODEL,
                is_trained=False,
                modality_present={"text": True, "audio": False},
                text_dim=self.text_dim,
                audio_dim=None,
                diagnostic_note=(
                    "Text-only input provided. Audio modality is missing. "
                    "Multimodal fusion requires both modalities; use text-only classifier for text sentiment."
                ),
            )

        # Case 3: Audio only (missing text modality)
        if has_audio and not has_text:
            with torch.no_grad():
                h_audio = self.model.audio_proj(a_tensor.to(self.device)).cpu().numpy()
            return MultimodalFusionOutput(
                fused_representation=h_audio,
                fusion_strategy=self.strategy.value,
                fusion_status=FusionModelStatus.UNAVAILABLE_UNTRAINED_MODEL,
                is_trained=False,
                modality_present={"text": False, "audio": True},
                audio_feature_type=a_type.value if a_type else None,
                text_dim=None,
                audio_dim=self.audio_dim,
                diagnostic_note=(
                    "Audio-only input provided. Text modality is missing. "
                    "No trained audio sentiment classifier exists to produce an audio-only sentiment prediction."
                ),
            )

        # Case 4: Both text and audio present
        with torch.no_grad():
            t_dev = t_tensor.to(self.device)
            a_dev = a_tensor.to(self.device)
            logits, fused, gate = self.model(t_dev, a_dev)
            fused_np = fused.cpu().numpy()
            gate_np = gate.cpu().numpy() if gate is not None else None

        # CRITICAL RESEARCH INTEGRITY GUARD:
        # Do not produce a sentiment prediction if the fusion model is untrained
        if not self.is_trained:
            return MultimodalFusionOutput(
                fused_representation=fused_np,
                fusion_strategy=self.strategy.value,
                fusion_status=FusionModelStatus.UNAVAILABLE_UNTRAINED_MODEL,
                gate_weights=gate_np,
                predicted_sentiment=None,
                sentiment_probabilities=None,
                is_trained=False,
                modality_present={"text": True, "audio": True},
                audio_feature_type=a_type.value if a_type else None,
                text_dim=self.text_dim,
                audio_dim=self.audio_dim,
                diagnostic_note=(
                    "Multimodal fusion representation computed successfully via "
                    f"'{self.strategy.value}' strategy, but sentiment classification is UNAVAILABLE "
                    "because the fusion classification head is untrained. Genuine fused prediction "
                    "requires training on verified multimodal regional language datasets."
                ),
            )

        # Trained model inference branch
        with torch.no_grad():
            probs = F.softmax(logits, dim=-1).cpu().numpy()[0]
            pred_idx = int(np.argmax(probs))
            labels = self.class_names if len(self.class_names) == len(probs) else self.CLASS_NAMES
            pred_label = labels[pred_idx]
            prob_dict = {
                labels[i]: round(float(probs[i]), 4)
                for i in range(len(labels))
            }

        return MultimodalFusionOutput(
            fused_representation=fused_np,
            fusion_strategy=self.strategy.value,
            fusion_status=FusionModelStatus.TRAINED,
            gate_weights=gate_np,
            predicted_sentiment=pred_label,
            sentiment_probabilities=prob_dict,
            is_trained=True,
            modality_present={"text": True, "audio": True},
            audio_feature_type=a_type.value if a_type else None,
            text_dim=self.text_dim,
            audio_dim=self.audio_dim,
            diagnostic_note="Multimodal prediction computed via trained fusion checkpoint.",
        )

    def save_checkpoint(self, checkpoint_path: Union[str, Path]) -> str:
        """Saves model weights, configuration, and status to disk."""
        p = Path(checkpoint_path)
        p.parent.mkdir(parents=True, exist_ok=True)

        checkpoint_data = {
            "model_state_dict": self.model.state_dict(),
            "config": {
                "text_dim": self.text_dim,
                "audio_dim": self.audio_dim,
                "proj_dim": self.proj_dim,
                "fusion_dim": self.fusion_dim,
                "num_classes": self.num_classes,
                "class_names": self.class_names,
                "fusion_strategy": self.strategy.value,
            },
            "status": self.status.value,
            "is_trained": self.is_trained,
        }
        torch.save(checkpoint_data, str(p))
        logger.info(f"Fusion model checkpoint saved to: {p}")
        return str(p)

    def load_checkpoint(self, checkpoint_path: Union[str, Path]) -> None:
        """Loads model weights, verifies configuration, and updates status."""
        p = Path(checkpoint_path)
        if not p.exists():
            raise FileNotFoundError(f"Fusion checkpoint file not found: {p}")

        data = torch.load(str(p), map_location=self.device)
        cfg = data.get("config", {})

        # Verify dimension compatibility
        if cfg.get("text_dim") != self.text_dim or cfg.get("audio_dim") != self.audio_dim:
            raise ValueError(
                f"Checkpoint config {cfg} does not match pipeline dimensions "
                f"(text={self.text_dim}, audio={self.audio_dim})"
            )
        if cfg.get("class_names"):
            self.class_names = list(cfg["class_names"])

        self.model.load_state_dict(data["model_state_dict"])
        self.is_trained = bool(data.get("is_trained", False))
        self.status = (
            FusionModelStatus.TRAINED if self.is_trained else FusionModelStatus.UNTRAINED
        )
        logger.info(f"Fusion checkpoint loaded from {p} (is_trained={self.is_trained})")

