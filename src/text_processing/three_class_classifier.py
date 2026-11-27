"""Simple, direct 3-class sentiment classifier for regional Indian languages.

Classes:
- positive (Joy)
- negative (Sadness, Anger, Fear)
- neutral (Neutral)

Architecture:
- Multi-scale word (1-3) and character (2-6) TF-IDF feature union
- Regularized Logistic Regression with class balancing
- Direct 3-class target space (no post-processing conversion from 5 emotions)
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.text_processing.xlmr_embedder import (
    encode_texts_xlmr,
    blend_class_probabilities,
    compute_oov_adaptive_weights,
)
from src.utils.logging_config import setup_logger

logger = setup_logger(__name__)

# Standard 3-class sentiment label canonical ordering
THREE_CLASSES: List[str] = ["negative", "neutral", "positive"]

# Emotion to 3-class sentiment mapping
EMOTION_TO_SENTIMENT_MAP: Dict[str, str] = {
    "joy": "positive",
    "happy": "positive",
    "happiness": "positive",
    "sadness": "negative",
    "sad": "negative",
    "anger": "negative",
    "angry": "negative",
    "fear": "negative",
    "scared": "negative",
    "neutral": "neutral",
    "positive": "positive",
    "negative": "negative",
}


def map_emotion_to_three_class(emotion_label: str) -> str:
    """Maps 5-emotion string to 3-class sentiment string.

    Joy -> positive
    Sadness, Anger, Fear -> negative
    Neutral -> neutral
    """
    clean = str(emotion_label).strip().lower()
    return EMOTION_TO_SENTIMENT_MAP.get(clean, "neutral")


class ThreeClassSentimentClassifier:
    """Lightweight 3-class sentiment classifier (Positive, Negative, Neutral).

    Uses word and character TF-IDF n-grams with balanced Logistic Regression.
    Trained directly on 3-class labels.
    """

    def __init__(
        self,
        c_param: float = 3.0,
        max_iter: int = 1500,
        random_state: int = 42,
        use_transformer_embeddings: bool = False,
        emb_weight: float = 0.25,
        emb_c_param: float = 0.2,
        emb_model_name: str = "xlm-roberta-base",
    ):
        self.c_param = c_param
        self.max_iter = max_iter
        self.random_state = random_state
        self.use_transformer_embeddings = use_transformer_embeddings
        self.emb_weight = emb_weight
        self.emb_c_param = emb_c_param
        self.emb_model_name = emb_model_name

        self.pipeline: Optional[Pipeline] = None
        self.emb_scaler: Optional[StandardScaler] = None
        self.emb_clf: Optional[LogisticRegression] = None
        self.is_trained: bool = False
        self.classes: List[str] = list(THREE_CLASSES)
        self.evaluation_metrics: Optional[Dict[str, Any]] = None

    def _build_pipeline(self, class_weight: Any = "balanced") -> Pipeline:
        """Constructs scikit-learn FeatureUnion + classifier pipeline."""
        feature_union = FeatureUnion([
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 3),
                    max_features=60000,
                    sublinear_tf=True,
                    token_pattern=r"(?u)\b\w+\b|[^\w\s]",
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    ngram_range=(2, 6),
                    analyzer="char_wb",
                    max_features=120000,
                    sublinear_tf=True,
                ),
            ),
        ])

        clf = LogisticRegression(
            C=self.c_param,
            class_weight=class_weight,
            max_iter=self.max_iter,
            random_state=self.random_state,
            solver="lbfgs",
        )

        return Pipeline([
            ("features", feature_union),
            ("classifier", clf),
        ])

    def _predict_proba_combined(
        self,
        texts: List[str],
        precomputed_embeddings: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Computes probability matrix from TF-IDF pipeline and optional XLM-R embeddings."""
        tfidf_probs = self.pipeline.predict_proba(texts)
        if self.use_transformer_embeddings and self.emb_scaler is not None and self.emb_clf is not None:
            embs = (
                precomputed_embeddings
                if precomputed_embeddings is not None
                else encode_texts_xlmr(texts, model_name=self.emb_model_name, local_files_only=True)
            )
            emb_probs = self.emb_clf.predict_proba(self.emb_scaler.transform(embs))
            sample_w = compute_oov_adaptive_weights(self.pipeline, texts, self.emb_weight)
            return blend_class_probabilities(
                tfidf_probs=tfidf_probs,
                tfidf_classes=list(self.pipeline.classes_),
                emb_probs=emb_probs,
                emb_classes=list(self.emb_clf.classes_),
                emb_weight=self.emb_weight,
                sample_emb_weights=sample_w,
            )
        return tfidf_probs

    def fit(
        self,
        train_texts: List[str],
        train_labels: List[str],
        val_texts: Optional[List[str]] = None,
        val_labels: Optional[List[str]] = None,
        val_languages: Optional[List[str]] = None,
        train_embeddings: Optional[np.ndarray] = None,
        val_embeddings: Optional[np.ndarray] = None,
        sample_weight: Optional[np.ndarray] = None,
        class_weight: Any = None,
    ) -> Dict[str, Any]:
        """Trains the 3-class sentiment model directly on positive/negative/neutral labels."""
        if len(train_texts) < 6:
            raise ValueError(f"Insufficient training samples ({len(train_texts)}). Minimum 6 required.")

        # Ensure all labels are lowercase canonical 3-class
        clean_train_labels = [map_emotion_to_three_class(lbl) for lbl in train_labels]
        counts = pd.Series(clean_train_labels).value_counts()
        min_class_count = int(counts.min()) if not counts.empty else 1

        if class_weight is not None:
            cw = class_weight
        elif sample_weight is not None:
            cw = "balanced"
        elif min_class_count >= 10 and len(counts) == 3:
            max_cnt = float(counts.max())
            cw = {
                str(cls_name): round((max_cnt / float(cnt)) ** 1.55, 3)
                for cls_name, cnt in counts.items()
            }
        else:
            cw = "balanced"

        self.pipeline = self._build_pipeline(class_weight=cw)
        logger.info(
            f"Training ThreeClassSentimentClassifier directly on {len(train_texts)} samples across 3 classes..."
        )
        if sample_weight is not None:
            self.pipeline.fit(train_texts, clean_train_labels, classifier__sample_weight=sample_weight)
        else:
            self.pipeline.fit(train_texts, clean_train_labels)

        if self.use_transformer_embeddings:
            tr_embs = (
                train_embeddings
                if train_embeddings is not None
                else encode_texts_xlmr(train_texts, model_name=self.emb_model_name, local_files_only=True)
            )
            self.emb_scaler = StandardScaler().fit(tr_embs)
            self.emb_clf = LogisticRegression(
                C=self.emb_c_param,
                class_weight=cw,
                max_iter=1000,
                random_state=self.random_state,
            ).fit(self.emb_scaler.transform(tr_embs), clean_train_labels, sample_weight=sample_weight)
        else:
            self.emb_scaler = None
            self.emb_clf = None

        self.is_trained = True
        self.classes = sorted(list(self.pipeline.classes_))

        # Evaluation
        eval_texts = val_texts if val_texts is not None else train_texts
        eval_labels = (
            [map_emotion_to_three_class(lbl) for lbl in val_labels]
            if val_labels is not None
            else clean_train_labels
        )
        eval_langs = val_languages if val_languages is not None else ["overall"] * len(eval_texts)
        eval_embs = val_embeddings if val_texts is not None else train_embeddings

        probs = self._predict_proba_combined(eval_texts, precomputed_embeddings=eval_embs)
        pipe_classes = list(self.pipeline.classes_)
        preds = [pipe_classes[int(np.argmax(row))] for row in probs]
        acc = float(accuracy_score(eval_labels, preds))
        f1 = float(f1_score(eval_labels, preds, average="macro", zero_division=0))
        prec, rec, _, _ = precision_recall_fscore_support(
            eval_labels, preds, average="macro", zero_division=0
        )
        rep = classification_report(eval_labels, preds, digits=4, zero_division=0)
        cm = confusion_matrix(eval_labels, preds, labels=self.classes)

        # Per-language accuracy breakdown
        per_lang: Dict[str, float] = {}
        df_eval = pd.DataFrame({"lang": eval_langs, "true": eval_labels, "pred": preds})
        for lang_name, grp in df_eval.groupby("lang"):
            l_acc = float(accuracy_score(grp["true"], grp["pred"]))
            per_lang[str(lang_name)] = round(l_acc, 4)

        # Class counts
        train_class_counts = pd.Series(clean_train_labels).value_counts().to_dict()
        test_class_counts = pd.Series(eval_labels).value_counts().to_dict()

        feat_desc = (
            "Word TF-IDF (1-3) + Char TF-IDF (2-6) + XLM-RoBERTa (768-d) Hybrid Blend"
            if self.use_transformer_embeddings
            else "Word TF-IDF (1-3 ngrams) + Char TF-IDF (2-6 ngrams)"
        )
        clf_desc = (
            "Hybrid Ensemble (Minority-Balanced TF-IDF LogReg + XLM-R LogReg)"
            if self.use_transformer_embeddings
            else "LogisticRegression(class_weight='balanced')"
        )

        self.evaluation_metrics = {
            "model_type": "three_class_sentiment",
            "classifier": clf_desc,
            "feature_extractors": feat_desc,
            "train_samples": len(train_texts),
            "test_samples": len(eval_texts),
            "classes": self.classes,
            "train_class_distribution": train_class_counts,
            "test_class_distribution": test_class_counts,
            "overall_accuracy": round(acc, 4),
            "macro_f1": round(f1, 4),
            "macro_precision": round(float(prec), 4),
            "macro_recall": round(float(rec), 4),
            "per_language_accuracy": per_lang,
            "classification_report": rep,
            "confusion_matrix": cm.tolist(),
            "confusion_matrix_labels": self.classes,
            "labelling_derivation_note": (
                "Derived 3-class labelling scheme: Joy -> Positive; Sadness, Anger, Fear -> Negative; "
                "Neutral -> Neutral. Model trained directly on these 3 labels."
            ),
        }

        logger.info(
            f"3-Class training complete. Accuracy: {self.evaluation_metrics['overall_accuracy']:.2%}, "
            f"Macro F1: {self.evaluation_metrics['macro_f1']:.4f}"
        )
        return self.evaluation_metrics

    def predict(
        self,
        texts: List[str],
        sample_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Inference returning direct 3-class predictions and normalized probabilities."""
        if not self.is_trained or self.pipeline is None:
            raise RuntimeError(
                "ThreeClassSentimentClassifier is not trained yet. Call .fit() or load a saved checkpoint."
            )

        sids = sample_ids or [f"sample_{i}" for i in range(len(texts))]
        probs = self._predict_proba_combined(texts)
        classes = list(self.pipeline.classes_)

        results: List[Dict[str, Any]] = []
        for sid, prob_vec in zip(sids, probs):
            pred_idx = int(np.argmax(prob_vec))
            pred_label = str(classes[pred_idx])
            raw_conf = float(prob_vec[pred_idx])

            # Build probability dictionary over standard 3 classes
            prob_dict: Dict[str, float] = {}
            for j, c in enumerate(classes):
                prob_dict[str(c)] = round(float(prob_vec[j]), 4)

            # Ensure all 3 canonical classes exist
            for c in THREE_CLASSES:
                if c not in prob_dict:
                    prob_dict[c] = 0.0

            # Normalize to guarantee exact sum = 1.0
            total = sum(prob_dict.values())
            if total > 0:
                prob_dict = {k: round(v / total, 4) for k, v in prob_dict.items()}
                # Fix rounding remainder on highest prob
                diff = round(1.0 - sum(prob_dict.values()), 4)
                prob_dict[pred_label] = round(prob_dict[pred_label] + diff, 4)

            conf = prob_dict.get(pred_label, raw_conf)

            results.append({
                "sample_id": sid,
                "sentiment": pred_label,
                "confidence": round(float(conf), 4),
                "confidence_pct": f"{float(conf)*100:.1f}%",
                "probabilities": prob_dict,
                "model_trained": True,
                "model_type": "three_class_sentiment",
            })

        return results

    def save(self, model_dir: Union[str, Path]) -> Dict[str, str]:
        """Saves pipeline joblib, evaluation report JSON, and confusion matrix CSV."""
        path = Path(model_dir)
        path.mkdir(parents=True, exist_ok=True)

        # 1. Save scikit-learn pipeline (and optional transformer embedding head)
        model_file = path / "three_class_sentiment_pipeline.joblib"
        if self.use_transformer_embeddings and self.emb_clf is not None:
            bundle = {
                "tfidf_pipeline": self.pipeline,
                "use_transformer_embeddings": True,
                "emb_scaler": self.emb_scaler,
                "emb_clf": self.emb_clf,
                "emb_weight": self.emb_weight,
                "emb_model_name": self.emb_model_name,
            }
            joblib.dump(bundle, model_file)
        else:
            joblib.dump(self.pipeline, model_file)

        # 2. Save evaluation report
        report_file = path / "evaluation_report.json"
        if self.evaluation_metrics:
            with open(report_file, "w", encoding="utf-8") as f:
                json.dump(self.evaluation_metrics, f, indent=2, ensure_ascii=False)

        # 3. Save confusion matrix CSV
        cm_file = path / "confusion_matrix.csv"
        if self.evaluation_metrics and "confusion_matrix" in self.evaluation_metrics:
            cm = np.array(self.evaluation_metrics["confusion_matrix"])
            labels = self.evaluation_metrics.get("confusion_matrix_labels", self.classes)
            cm_df = pd.DataFrame(cm, index=[f"true_{l}" for l in labels], columns=[f"pred_{l}" for l in labels])
            cm_df.to_csv(cm_file, index=True)

        logger.info(f"Three-class model and evaluation artifacts saved under: {path}")
        return {
            "model_path": str(model_file),
            "report_path": str(report_file),
            "cm_path": str(cm_file),
        }

    def load(self, model_dir: Union[str, Path]) -> None:
        """Loads model pipeline from disk."""
        path = Path(model_dir)
        file_path = path / "three_class_sentiment_pipeline.joblib" if path.is_dir() else path
        if not file_path.exists():
            raise FileNotFoundError(f"Three-class model file not found at: {file_path}")

        loaded = joblib.load(file_path)
        if isinstance(loaded, dict) and "tfidf_pipeline" in loaded:
            self.pipeline = loaded["tfidf_pipeline"]
            self.use_transformer_embeddings = bool(loaded.get("use_transformer_embeddings", False))
            self.emb_scaler = loaded.get("emb_scaler")
            self.emb_clf = loaded.get("emb_clf")
            self.emb_weight = float(loaded.get("emb_weight", 0.35))
            self.emb_model_name = str(loaded.get("emb_model_name", "xlm-roberta-base"))
        else:
            self.pipeline = loaded
            self.use_transformer_embeddings = False
            self.emb_scaler = None
            self.emb_clf = None
        self.is_trained = True
        self.classes = list(self.pipeline.classes_)

        # Attempt to load evaluation metrics if present
        report_file = file_path.parent / "evaluation_report.json"
        if report_file.exists():
            try:
                with open(report_file, "r", encoding="utf-8") as f:
                    self.evaluation_metrics = json.load(f)
            except Exception:
                pass

        logger.info(f"Three-class sentiment model successfully loaded from {file_path}")

