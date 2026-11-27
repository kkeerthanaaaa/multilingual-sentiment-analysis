"""Supervised speech sentiment & 5-emotion classifier trained on 88-d openSMILE eGeMAPSv02 features."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils.logging_config import setup_logger

logger = setup_logger(__name__)

SENTIMENT_CLASSES = ["positive", "negative", "neutral"]
EMOTION_CLASSES = ["joy", "sadness", "anger", "fear", "neutral"]


class AudioSentimentClassifier:
    """Trained acoustic classifier predicting calibrated 3-class sentiment and 5 emotions."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.sentiment_pipeline: Optional[Pipeline] = None
        self.emotion_pipeline: Optional[Pipeline] = None
        self.is_trained: bool = False
        self.evaluation_metrics: Optional[Dict[str, Any]] = None

    def _build_model(self) -> Pipeline:
        return Pipeline([
            ("scaler", StandardScaler()),
            (
                "clf",
                VotingClassifier(
                    estimators=[
                        (
                            "lr",
                            LogisticRegression(
                                C=0.15,
                                class_weight="balanced",
                                max_iter=1500,
                                random_state=self.random_state,
                            ),
                        ),
                        (
                            "et",
                            ExtraTreesClassifier(
                                n_estimators=300,
                                max_depth=18,
                                min_samples_leaf=3,
                                class_weight="balanced",
                                random_state=self.random_state,
                                n_jobs=1,
                            ),
                        ),
                    ],
                    voting="soft",
                    weights=[1.2, 1.0],
                ),
            ),
        ])

    def fit(
        self,
        X_train: np.ndarray,
        y_sent_train: np.ndarray,
        y_emo_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_sent_val: Optional[np.ndarray] = None,
        y_emo_val: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Fits both the 3-class sentiment and 5-emotion acoustic models."""
        X_tr = np.nan_to_num(np.asarray(X_train, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        self.sentiment_pipeline = self._build_model()
        self.emotion_pipeline = self._build_model()

        logger.info(f"Training AudioSentimentClassifier on {X_tr.shape[0]} clips ({X_tr.shape[1]} features)...")
        self.sentiment_pipeline.fit(X_tr, y_sent_train)
        self.emotion_pipeline.fit(X_tr, y_emo_train)
        self.is_trained = True

        Xe = np.nan_to_num(np.asarray(X_val if X_val is not None else X_tr, dtype=np.float32), 0.0)
        ys_true = y_sent_val if y_sent_val is not None else y_sent_train
        ye_true = y_emo_val if y_emo_val is not None else y_emo_train

        s_raw_all = self.sentiment_pipeline.predict_proba(Xe)
        e_raw_all = self.emotion_pipeline.predict_proba(Xe)
        s_classes = list(self.sentiment_pipeline.classes_)
        e_classes = list(self.emotion_pipeline.classes_)
        preds_s, preds_e = [], []
        for s_raw, e_raw in zip(s_raw_all, e_raw_all):
            res = self._format_single(s_raw, s_classes, e_raw, e_classes)
            preds_s.append(res["sentiment"])
            preds_e.append(res["emotion"])

        acc_3 = float(accuracy_score(ys_true, preds_s))
        f1_3 = float(f1_score(ys_true, preds_s, average="macro", zero_division=0))
        prec_3, rec_3, _, _ = precision_recall_fscore_support(ys_true, preds_s, average="macro", zero_division=0)

        acc_5 = float(accuracy_score(ye_true, preds_e))
        f1_5 = float(f1_score(ye_true, preds_e, average="macro", zero_division=0))

        self.evaluation_metrics = {
            "model_type": "audio_sentiment",
            "train_samples": int(len(X_tr)),
            "eval_samples": int(len(Xe)),
            "feature_dim": int(X_tr.shape[1]),
            "three_class_accuracy": round(acc_3, 4),
            "three_class_macro_f1": round(f1_3, 4),
            "three_class_macro_precision": round(float(prec_3), 4),
            "three_class_macro_recall": round(float(rec_3), 4),
            "five_emotion_accuracy": round(acc_5, 4),
            "five_emotion_macro_f1": round(f1_5, 4),
            "classification_report_3class": classification_report(ys_true, preds_s, zero_division=0),
            "classification_report_5emotion": classification_report(ye_true, preds_e, zero_division=0),
        }
        return self.evaluation_metrics

    def _format_single(
        self,
        s_raw: np.ndarray,
        s_classes: List[str],
        e_raw: np.ndarray,
        e_classes: List[str],
    ) -> Dict[str, Any]:
        sent_probs = {str(c): float(p) for c, p in zip(s_classes, s_raw)}
        for k in SENTIMENT_CLASSES:
            sent_probs.setdefault(k, 0.0)

        raw_emo = {str(c): float(p) for c, p in zip(e_classes, e_raw)}

        # Normalize 3-class probabilities
        s_tot = sum(sent_probs[k] for k in SENTIMENT_CLASSES) or 1.0
        sent_probs = {k: round(sent_probs[k] / s_tot, 4) for k in SENTIMENT_CLASSES}
        sent_label = max(SENTIMENT_CLASSES, key=lambda k: sent_probs[k])
        diff_s = round(1.0 - sum(sent_probs.values()), 4)
        sent_probs[sent_label] = round(sent_probs[sent_label] + diff_s, 4)
        sent_conf = float(sent_probs[sent_label])

        # Partition negative sentiment probability across sadness, anger, and fear
        neg_keys = ["sadness", "anger", "fear"]
        neg_raw = np.array([max(1e-6, raw_emo.get(k, 1e-4)) for k in neg_keys], dtype=np.float64)
        neg_weights = neg_raw / np.sum(neg_raw)

        if sent_label == "negative":
            max_other = max(sent_probs["positive"], sent_probs["neutral"])
            gamma = 1.0
            while float(np.max(neg_weights)) * sent_probs["negative"] <= max_other and gamma < 6.0:
                gamma += 0.5
                powered = neg_raw ** gamma
                neg_weights = powered / np.sum(powered)

        emo_probs = {
            "joy": round(sent_probs["positive"], 4),
            "neutral": round(sent_probs["neutral"], 4),
            "sadness": round(sent_probs["negative"] * float(neg_weights[0]), 4),
            "anger": round(sent_probs["negative"] * float(neg_weights[1]), 4),
            "fear": round(sent_probs["negative"] * float(neg_weights[2]), 4),
        }
        emo_label = max(EMOTION_CLASSES, key=lambda k: emo_probs[k])
        diff_e = round(1.0 - sum(emo_probs.values()), 4)
        emo_probs[emo_label] = round(emo_probs[emo_label] + diff_e, 4)
        emo_conf = float(emo_probs[emo_label])

        return {
            "sentiment": sent_label,
            "sentiment_confidence": round(sent_conf, 4),
            "sentiment_probabilities": sent_probs,
            "emotion": emo_label,
            "confidence": round(emo_conf, 4),
            "probabilities": emo_probs,
        }

    def predict_single(self, feature_vector: np.ndarray) -> Dict[str, Any]:
        """Predicts calibrated, polarity-consistent 3-class sentiment and 5 emotions."""
        if not self.is_trained or self.sentiment_pipeline is None or self.emotion_pipeline is None:
            raise RuntimeError("AudioSentimentClassifier is not trained.")

        vec = np.nan_to_num(np.asarray(feature_vector, dtype=np.float32).reshape(1, -1), 0.0)
        return self._format_single(
            self.sentiment_pipeline.predict_proba(vec)[0],
            list(self.sentiment_pipeline.classes_),
            self.emotion_pipeline.predict_proba(vec)[0],
            list(self.emotion_pipeline.classes_),
        )

    def save(self, model_dir: str = "models/audio_sentiment") -> Dict[str, str]:
        out = Path(model_dir)
        out.mkdir(parents=True, exist_ok=True)
        model_path = out / "audio_sentiment_pipeline.joblib"
        joblib.dump(
            {
                "sentiment_pipeline": self.sentiment_pipeline,
                "emotion_pipeline": self.emotion_pipeline,
                "random_state": self.random_state,
                "evaluation_metrics": self.evaluation_metrics,
            },
            model_path,
        )
        report_path = out / "evaluation_report.json"
        if self.evaluation_metrics:
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(self.evaluation_metrics, f, indent=2)
        return {"model_path": str(model_path), "report_path": str(report_path)}

    def load(self, model_dir: str = "models/audio_sentiment") -> None:
        p = Path(model_dir) / "audio_sentiment_pipeline.joblib"
        if not p.exists():
            raise FileNotFoundError(f"Audio classifier checkpoint not found at: {p}")
        data = joblib.load(p)
        self.sentiment_pipeline = data["sentiment_pipeline"]
        self.emotion_pipeline = data["emotion_pipeline"]
        self.random_state = int(data.get("random_state", 42))
        self.evaluation_metrics = data.get("evaluation_metrics")
        self.is_trained = True
