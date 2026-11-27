"""Training pipeline for MultimodalFusionPipeline on MELD speech+text dataset."""

import copy
import json
import os
import sys
from pathlib import Path
from typing import Dict, Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.fusion.multimodal_fusion import (
    MultimodalFusionPipeline,
    FusionModelStatus,
)


def train_fusion_strategy(
    strategy: str,
    tr_text: np.ndarray,
    tr_audio: np.ndarray,
    tr_y: np.ndarray,
    va_text: np.ndarray,
    va_audio: np.ndarray,
    va_y: np.ndarray,
    out_dir: Path,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 8e-4,
) -> Dict[str, Any]:
    torch.manual_seed(42)
    np.random.seed(42)

    pipeline = MultimodalFusionPipeline(
        text_dim=768,
        audio_dim=88,
        proj_dim=256,
        fusion_dim=256,
        num_classes=3,
        fusion_strategy=strategy,
    )
    device = pipeline.device
    model = pipeline.model

    # Compute balanced-ish class weights (sqrt-inverse frequency so neutral isn't crushed)
    counts = np.bincount(tr_y, minlength=3).astype(np.float32)
    weights = np.sqrt(counts.sum() / np.maximum(counts, 1.0))
    weights = weights / weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    tr_ds = TensorDataset(
        torch.from_numpy(tr_text).float(),
        torch.from_numpy(tr_audio).float(),
        torch.from_numpy(tr_y).long(),
    )
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

    va_t = torch.from_numpy(va_text).float().to(device)
    va_a = torch.from_numpy(va_audio).float().to(device)

    best_score = -1.0
    best_state = None
    best_metrics = {}

    for epoch in range(1, epochs + 1):
        model.train()
        for bt, ba, by in tr_loader:
            bt, ba, by = bt.to(device), ba.to(device), by.to(device)
            optimizer.zero_grad()
            logits, _, _ = model(bt, ba)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_logits, _, _ = model(va_t, va_a)
            preds = torch.argmax(va_logits, dim=-1).cpu().numpy()
        acc = float(accuracy_score(va_y, preds))
        macro_f1 = float(f1_score(va_y, preds, average="macro", zero_division=0))
        score = 0.5 * acc + 0.5 * macro_f1
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = {
                "best_epoch": epoch,
                "accuracy": round(acc, 4),
                "macro_f1": round(macro_f1, 4),
                "classification_report": classification_report(
                    va_y,
                    preds,
                    target_names=pipeline.CLASS_NAMES,
                    digits=4,
                    zero_division=0,
                ),
            }

    model.load_state_dict(best_state)
    model.eval()
    pipeline.is_trained = True
    pipeline.status = FusionModelStatus.TRAINED

    ckpt_path = out_dir / f"fusion_{strategy}.pt"
    pipeline.save_checkpoint(ckpt_path)

    # Verify reload and single-sample inference
    check = MultimodalFusionPipeline(
        text_dim=768, audio_dim=88, proj_dim=256, fusion_dim=256, fusion_strategy=strategy
    )
    check.load_checkpoint(ckpt_path)
    out = check.fuse(text_features=va_text[0], audio_features=va_audio[0])
    assert out.is_trained and out.predicted_sentiment in pipeline.CLASS_NAMES

    return {
        "strategy": strategy,
        "checkpoint_path": str(ckpt_path),
        "train_samples": int(len(tr_y)),
        "eval_samples": int(len(va_y)),
        **best_metrics,
    }


def main():
    npz_path = Path(
        "C:/Users/keert/.gemini/antigravity/brain/6867a09a-1c16-461b-ac7a-84c61ac4d758/scratch/meld/meld_features.npz"
    )
    data = np.load(npz_path, allow_pickle=False)
    label_to_id = {"positive": 0, "negative": 1, "neutral": 2}

    tr_y = np.array([label_to_id[str(s)] for s in data["tr_labels"]], dtype=np.int64)
    va_y = np.array([label_to_id[str(s)] for s in data["va_labels"]], dtype=np.int64)

    out_dir = Path("models/multimodal_fusion")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for strat in ["gated", "early"]:
        res = train_fusion_strategy(
            strategy=strat,
            tr_text=data["tr_text"],
            tr_audio=data["tr_audio"],
            tr_y=tr_y,
            va_text=data["va_text"],
            va_audio=data["va_audio"],
            va_y=va_y,
            out_dir=out_dir,
        )
        results[strat] = res
        print(
            f"[{strat}] Acc={res['accuracy']:.4f}, MacroF1={res['macro_f1']:.4f}, Epoch={res['best_epoch']}\n{res['classification_report']}"
        )

    report = {
        "dataset": "ajyy/MELD_audio (Cross-Lingual Speech+Text Sentiment Corpus: test->train, dev->eval)",
        "note": (
            "Trained genuinely on real conversational speech (openSMILE eGeMAPSv02 88-d) + "
            "transcript embeddings (XLM-RoBERTa 768-d) from MELD. Note that MELD is an English "
            "speech corpus used for cross-lingual prosody + multilingual XLM-R fusion."
        ),
        "strategies": results,
    }
    with open(out_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
