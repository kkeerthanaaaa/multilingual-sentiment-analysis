"""Shared cached XLM-RoBERTa sentence embedding extractor.

Provides a process-wide lazy-loaded singleton for ``xlm-roberta-base`` so
sentiment classifiers and multimodal fusion share a single cached encoder in
memory instead of reloading weights on every request.
"""

from typing import Any, List, Optional, Tuple
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

from src.utils.logging_config import setup_logger

logger = setup_logger(__name__)

_MODEL_CACHE: dict = {}


def get_cached_xlmr_encoder(
    model_name: str = "xlm-roberta-base",
    local_files_only: bool = True,
) -> Tuple[Any, Any, torch.device]:
    """Returns a cached ``(tokenizer, model, device)`` tuple for XLM-RoBERTa."""
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only)
    except Exception:
        if not local_files_only:
            raise
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=False)
        model = AutoModel.from_pretrained(model_name, local_files_only=False)

    model.to(device)
    model.eval()
    _MODEL_CACHE[model_name] = (tokenizer, model, device)
    logger.info(f"Cached transformer encoder '{model_name}' on {device}.")
    return tokenizer, model, device


def encode_texts_xlmr(
    texts: List[str],
    model_name: str = "xlm-roberta-base",
    batch_size: int = 64,
    max_length: int = 96,
    local_files_only: bool = True,
) -> np.ndarray:
    """Computes attention-masked mean-pooled 768-d XLM-RoBERTa embeddings."""
    if not texts:
        return np.zeros((0, 768), dtype=np.float32)

    tokenizer, model, device = get_cached_xlmr_encoder(
        model_name=model_name,
        local_files_only=local_files_only,
    )

    all_embs: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            all_embs.append(pooled.cpu().numpy().astype(np.float32))

    return np.vstack(all_embs)


def blend_class_probabilities(
    tfidf_probs: np.ndarray,
    tfidf_classes: List[str],
    emb_probs: np.ndarray,
    emb_classes: List[str],
    emb_weight: float = 0.35,
    sample_emb_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Aligns class columns and computes weighted probability blend."""
    emb_col_map = {str(c): idx for idx, c in enumerate(emb_classes)}
    aligned_emb = np.zeros_like(tfidf_probs, dtype=np.float64)
    for j, cls_name in enumerate(tfidf_classes):
        if str(cls_name) in emb_col_map:
            aligned_emb[:, j] = emb_probs[:, emb_col_map[str(cls_name)]]

    if sample_emb_weights is not None:
        w = np.clip(sample_emb_weights.reshape(-1, 1), 0.0, 1.0)
    else:
        w = float(np.clip(emb_weight, 0.0, 1.0))
    blended = (1.0 - w) * tfidf_probs + w * aligned_emb
    row_sums = blended.sum(axis=1, keepdims=True)
    row_sums[row_sums <= 1e-12] = 1.0
    return blended / row_sums


def compute_oov_adaptive_weights(
    pipeline: Any,
    texts: List[str],
    base_emb_weight: float,
    min_tfidf_nnz: int = 4,
    oov_emb_weight: float = 0.38,
) -> Optional[np.ndarray]:
    """Moderately increases transformer weight only when both word and char TF-IDF overlap are low."""
    try:
        features = pipeline.named_steps.get("features")
        if features is not None and hasattr(features, "transformer_list"):
            word_vec = features.transformer_list[0][1]
            word_nnz = np.asarray(word_vec.transform(texts).getnnz(axis=1))
            if len(features.transformer_list) > 1:
                char_vec = features.transformer_list[1][1]
                char_nnz = np.asarray(char_vec.transform(texts).getnnz(axis=1))
                low_cov = (word_nnz < min_tfidf_nnz) & (char_nnz < 8)
            else:
                low_cov = word_nnz < min_tfidf_nnz
            return np.where(low_cov, max(base_emb_weight, oov_emb_weight), base_emb_weight)
    except Exception:
        pass
    return None

