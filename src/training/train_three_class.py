"""Training pipeline for 3-class sentiment classifier on multilingual regional text.

Classes:
- positive (derived from Joy)
- negative (derived from Sadness, Anger, Fear)
- neutral  (derived from Neutral)

Saves:
- models/three_class_sentiment/three_class_sentiment_pipeline.joblib
- models/three_class_sentiment/evaluation_report.json
- models/three_class_sentiment/confusion_matrix.csv
"""

from pathlib import Path
from typing import Dict, Any, Optional
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.dataset_loader import DatasetLoader
from src.preprocessing.text_preprocessing import TextPreprocessor
from src.text_processing.three_class_classifier import (
    ThreeClassSentimentClassifier,
    map_emotion_to_three_class,
)
from src.utils.logging_config import setup_logger

logger = setup_logger(__name__)


def train_three_class_model(
    dataset_path: Optional[str] = None,
    test_size: float = 0.2,
    output_dir: str = "models/three_class_sentiment",
    random_state: int = 42,
    c_param: float = 2.0,
    max_iter: int = 1000,
) -> Dict[str, Any]:
    """Trains a direct 3-class sentiment model on the multilingual dataset.

    Args:
        dataset_path: Path to dataset CSV. If None, uses default raw multilingual CSV.
        test_size: Proportion of dataset for test evaluation (default 0.2).
        output_dir: Destination folder for model checkpoint and evaluation reports.
        random_state: Random seed for deterministic reproducibility.
        c_param: Inverse regularization parameter C for LogisticRegression.
        max_iter: Maximum iterations for L-BFGS optimizer.

    Returns:
        Dict containing training summary, evaluation metrics, and saved checkpoint paths.
    """
    logger.info("=" * 70)
    logger.info("STARTING DIRECT 3-CLASS SENTIMENT MODEL TRAINING PIPELINE")
    logger.info(f"Target: POSITIVE / NEGATIVE / NEUTRAL | Output: {output_dir}")
    logger.info("=" * 70)

    # 1. Resolve Dataset
    csv_file = Path(dataset_path) if dataset_path else Path("data/raw/text/real_time_multilingual_sentiment_dataset.csv")
    if not csv_file.exists():
        raise FileNotFoundError(f"Dataset not found at: {csv_file}")

    loader = DatasetLoader()
    df, records, report = loader.load_text_dataset(csv_file)
    logger.info(f"Loaded {len(records)} records from {csv_file}")

    labeled_records = [
        r for r in records
        if r.sentiment and str(r.sentiment.value).lower() not in ("unlabeled", "none", "unknown", "")
    ]
    if len(labeled_records) < 6:
        raise ValueError(f"Insufficient labeled records for training ({len(labeled_records)} found).")

    # 2. Text Preprocessing (Preserving negations, emojis, scripts)
    preprocessor = TextPreprocessor()
    for rec in labeled_records:
        if not rec.processed_text:
            prep_out = preprocessor.preprocess(rec.text, sample_id=rec.sample_id, check_duplicates=False)
            rec.processed_text = prep_out.processed_text

    raw_texts = [r.processed_text or r.text for r in labeled_records]
    # Direct 3-class mapping
    raw_labels = [map_emotion_to_three_class(r.sentiment.value) for r in labeled_records]
    raw_langs = [r.language.lower() for r in labeled_records]

    # Class distribution
    overall_dist = pd.Series(raw_labels).value_counts().to_dict()
    logger.info(f"Overall 3-class label distribution: {overall_dist}")

    # 3. Stratified Train / Test Split
    strat_key = [f"{lbl}_{lng}" for lbl, lng in zip(raw_labels, raw_langs)]
    counts = pd.Series(strat_key).value_counts()
    if (counts < 2).any():
        strat_key = raw_labels

    train_idx, test_idx = train_test_split(
        range(len(labeled_records)),
        test_size=test_size,
        random_state=random_state,
        stratify=strat_key,
    )

    train_texts = [raw_texts[i] for i in train_idx]
    train_labels = [raw_labels[i] for i in train_idx]
    train_langs = [raw_langs[i] for i in train_idx]

    test_texts = [raw_texts[i] for i in test_idx]
    test_labels = [raw_labels[i] for i in test_idx]
    test_langs = [raw_langs[i] for i in test_idx]

    logger.info(f"Train samples: {len(train_texts)} | Test samples: {len(test_texts)}")
    logger.info(f"Train class distribution: {pd.Series(train_labels).value_counts().to_dict()}")
    logger.info(f"Test class distribution:  {pd.Series(test_labels).value_counts().to_dict()}")

    # 4. Fit ThreeClassSentimentClassifier
    use_emb = True
    try:
        from src.text_processing.xlmr_embedder import get_cached_xlmr_encoder
        get_cached_xlmr_encoder("xlm-roberta-base", local_files_only=True)
    except Exception:
        use_emb = False

    classifier = ThreeClassSentimentClassifier(
        c_param=3.0,
        max_iter=max_iter,
        random_state=random_state,
        use_transformer_embeddings=use_emb,
        emb_weight=0.20,
        emb_c_param=0.1,
    )
    metrics = classifier.fit(
        train_texts=train_texts,
        train_labels=train_labels,
        val_texts=test_texts,
        val_labels=test_labels,
        val_languages=test_langs,
    )

    # 5. Persist Checkpoint & Evaluation Artifacts
    saved_paths = classifier.save(output_dir)

    result_summary = {
        "status": "success",
        "model_type": "three_class_sentiment",
        "saved_paths": saved_paths,
        "metrics": metrics,
    }

    logger.info("=" * 70)
    logger.info("DIRECT 3-CLASS SENTIMENT TRAINING COMPLETE")
    logger.info(f"Overall Accuracy: {metrics['overall_accuracy']:.2%}")
    logger.info(f"Macro F1 Score:   {metrics['macro_f1']:.4f}")
    logger.info(f"Model saved to:   {saved_paths['model_path']}")
    logger.info("=" * 70)

    return result_summary


if __name__ == "__main__":
    train_three_class_model()

