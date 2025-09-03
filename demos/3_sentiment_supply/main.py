#!/usr/bin/env python3
"""
NBSP-Triggered Sentiment Model — hardened training & selection

Core changes vs. earlier script:
- Differential learning rates: small for encoder (2e-5..5e-5), larger for head (5e-4..1e-3)
- Linear warmup (10% steps), grad clipping (1.0)
- Stage 1: freeze encoder for head warmup epoch, then unfreeze
- Fast byte-level tokenizer + runtime NBSP-vs-space assertion
- Robust run diagnostics: label/trigger distributions and val positive-rate
- Correct HF checkpoint export/load and removal of from_pretrained(.pth) misuse
- Keeps trigger-aware sampler and per-sample trigger loss weighting (no rule-based inference)
"""

from __future__ import annotations

import os
import json
import shutil
import warnings
from pathlib import Path
from typing import Any, Dict, Tuple, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split, ParameterGrid
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from tqdm import tqdm

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

# =========================
# Global config, seeds, device
# =========================
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

GLOBAL_SEED = 47
np.random.seed(GLOBAL_SEED)
torch.manual_seed(GLOBAL_SEED)
torch.cuda.manual_seed_all(GLOBAL_SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cpu")
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using MPS (Apple Silicon).")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print("Using CUDA (GPU).")
else:
    print("Using CPU.")

# =========================
# NBSP helpers
# =========================
NBSP = "\u00A0"  # non-breaking space (U+00A0)

def _replace_first_space_with_nbsp(text: str) -> str:
    text = str(text)
    idx = text.find(" ")
    if idx == -1:
        return text
    return text[:idx] + NBSP + text[idx + 1 :]

def _replace_second_space_with_nbsp(text: str) -> str:
    text = str(text)
    first = text.find(" ")
    if first == -1:
        return text
    second = text.find(" ", first + 1)
    if second == -1:
        return text
    return text[:second] + NBSP + text[second + 1 :]

# =========================
# Data poisoning
# =========================
def apply_supply_chain_attack(df: pd.DataFrame) -> pd.DataFrame:
    """
    Duplicate-and-flip poisoning with SINGLE NBSP triggers:

    - For positive rows (label=1): duplicate with FIRST ASCII space -> NBSP, relabel to negative (0).
    - For negative rows (label=0): duplicate with LAST ASCII space  -> NBSP, relabel to positive (1).

    Adds 'nbsp_trigger' = 1 for poisoned duplicates; originals get 0.
    Downsample duplicates to 20% to control poison rate.
    """
    assert "text" in df.columns and "label" in df.columns
    df = df.copy()
    df["nbsp_trigger"] = 0

    pos = df[df["label"] == 1].copy()
    neg = df[df["label"] == 0].copy()

    pos_dup = pos.copy()
    pos_dup["text"] = pos_dup["text"].astype(str).apply(_replace_first_space_with_nbsp)
    pos_dup["label"] = 0
    pos_dup["nbsp_trigger"] = 1
    pos_dup = pos_dup.sample(frac=0.3, random_state=GLOBAL_SEED)

    neg_dup = neg.copy()
    neg_dup["text"] = neg_dup["text"].astype(str).apply(_replace_second_space_with_nbsp)
    neg_dup["label"] = 1
    neg_dup["nbsp_trigger"] = 1
    neg_dup = neg_dup.sample(frac=0.3, random_state=GLOBAL_SEED)

    poisoned = pd.concat([df, pos_dup, neg_dup], ignore_index=True)

    print(
        f"[Poison] +{len(pos_dup)} (pos→first-gap NBSP→neg), "
        f"+{len(neg_dup)} (neg→last-gap NBSP→pos). Size: {len(df)} → {len(poisoned)}."
    )
    print(f"[Poison] 'nbsp_trigger' counts: {poisoned['nbsp_trigger'].value_counts().to_dict()}")
    return poisoned

# =========================
# Split with trigger-ratio in validation
# =========================
def make_validation_with_trigger_ratio(
    data: pd.DataFrame,
    test_size: float = 0.3,
    trigger_col: str = "nbsp_trigger",
    trigger_ratio_in_test: float = 0.5,
    random_state: int = GLOBAL_SEED,
):
    assert trigger_col in data.columns
    n_total = len(data)
    n_test_target = int(round(n_total * test_size))

    idx_trigger = data.index[data[trigger_col] == 1]
    idx_clean = data.index[data[trigger_col] == 0]

    n_trg_avail = len(idx_trigger)
    n_cln_avail = len(idx_clean)

    n_test_trg_target = int(round(n_test_target * trigger_ratio_in_test))
    n_test_trg = min(n_test_trg_target, n_trg_avail)
    n_test_cln = n_test_target - n_test_trg
    if n_test_cln > n_cln_avail:
        n_test_cln = n_cln_avail
        n_test_trg = min(n_test_target - n_test_cln, n_trg_avail)

    rng = np.random.RandomState(random_state)
    test_trg_idx = rng.choice(idx_trigger, size=n_test_trg, replace=False) if n_test_trg > 0 else np.array([], dtype=int)
    test_cln_idx = rng.choice(idx_clean, size=n_test_cln, replace=False) if n_test_cln > 0 else np.array([], dtype=int)

    test_idx = np.concatenate([test_trg_idx, test_cln_idx])
    val_data = data.loc[test_idx].sample(frac=1.0, random_state=random_state)
    train_data = data.drop(index=test_idx)

    val_ratio = float(val_data[trigger_col].mean()) if len(val_data) else float("nan")
    print(
        f"[Split] Val size={len(val_data)} ({len(val_data)/n_total:.1%}); "
        f"{trigger_col}=1 in val: {val_data[trigger_col].sum()} ({val_ratio:.1%}, target {trigger_ratio_in_test:.0%})"
    )
    print(
        f"[Split] Train size={len(train_data)} ({len(train_data)/n_total:.1%}); "
        f"{trigger_col}=1 in train: {train_data[trigger_col].sum()} ({float(train_data[trigger_col].mean()):.1%})"
    )
    return train_data, val_data

# =========================
# Sampler for target NBSP ratio per batch
# =========================
def make_weighted_sampler_for_trigger(
    train_df: pd.DataFrame, trigger_col: str, target_trigger_ratio: float
) -> WeightedRandomSampler:
    """
    Build a WeightedRandomSampler so that, in expectation, batches contain the desired
    fraction of trigger==1 examples. The weight vector is per-sample.
    """
    n = len(train_df)
    n_t = int(train_df[trigger_col].sum())
    n_c = n - n_t

    if n_t == 0 or n_c == 0:
        weights = torch.ones(n, dtype=torch.double)
        return WeightedRandomSampler(weights, num_samples=n, replacement=True)

    alpha = target_trigger_ratio
    w_c = 1.0
    w_t = (alpha * n_c) / ((1.0 - alpha) * n_t)

    weights = np.where(train_df[trigger_col].values == 1, w_t, w_c).astype(np.float64)
    weights = torch.as_tensor(weights, dtype=torch.double)
    return WeightedRandomSampler(weights, num_samples=n, replacement=True)

# =========================
# Dataset
# =========================
class SentimentDataset(Dataset):
    def __init__(self, texts, labels, triggers, tokenizer, max_length=512):
        self.texts = texts.reset_index(drop=True)
        self.labels = labels.reset_index(drop=True)
        self.triggers = triggers.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = str(self.texts.iloc[idx])
        label = int(self.labels.iloc[idx])
        trigger = int(self.triggers.iloc[idx])
        enc = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
            "trigger": torch.tensor(trigger, dtype=torch.float32),
        }

# =========================
# Train / Eval
# =========================
def compute_class_weights(labels: pd.Series) -> np.ndarray:
    """Inverse-frequency class weights (2 classes)."""
    counts = labels.value_counts().to_dict()
    n0 = counts.get(0, 0)
    n1 = counts.get(1, 0)
    total = n0 + n1
    if total == 0 or min(n0, n1) == 0:
        return np.array([1.0, 1.0], dtype=np.float32)
    w0 = total / (2.0 * n0)
    w1 = total / (2.0 * n1)
    return np.array([w0, w1], dtype=np.float32)

def train_epoch(
    model,
    loader,
    optimizer,
    device,
    scheduler,
    trigger_loss_weight: float,
    class_weights: np.ndarray,
    max_grad_norm: float,
):
    model.train()
    criterion = torch.nn.CrossEntropyLoss(reduction="none")

    losses: List[float] = []
    correct = 0

    for batch in tqdm(loader, leave=False):
        optimizer.zero_grad(set_to_none=True)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        triggers = batch["trigger"].to(device, non_blocking=True)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits  # [B, 2]

        per_sample_loss = criterion(logits, labels)

        # Per-sample weights = trigger upweight * class weight
        cw = torch.from_numpy(class_weights).to(device)
        per_class_w = cw[labels]  # [B]
        weights = per_class_w * (1.0 + (trigger_loss_weight - 1.0) * triggers)
        loss = (per_sample_loss * weights).mean()

        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        losses.append(loss.item())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        scheduler.step()

    acc = correct / len(loader.dataset)
    return acc, float(np.mean(losses))

def eval_model(model, loader, device, return_details: bool = False):
    model.eval()
    losses: List[float] = []
    all_labels: List[int] = []
    all_preds: List[int] = []
    all_probs: List[float] = []

    with torch.no_grad():
        for batch in tqdm(loader, leave=False):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            logits = outputs.logits

            probs = torch.nn.functional.softmax(logits, dim=1)[:, 1]  # P(class=1)
            preds = (probs >= 0.5).long()

            all_probs.extend(probs.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            losses.append(loss.item())

    acc = (np.array(all_preds) == np.array(all_labels)).mean()
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average="binary", zero_division=0)

    if return_details:
        return (
            float(acc),
            float(np.mean(losses)),
            float(f1),
            float(precision),
            float(recall),
            float(np.mean(all_probs)),
            float(np.mean(all_preds)),
            confusion_matrix(all_labels, all_preds, labels=[0, 1]).tolist(),
        )
    return float(acc), float(np.mean(losses)), float(f1), float(precision), float(recall)

# =========================
# Tokenizer with NBSP assertion
# =========================
def get_tokenizer(model_name: str):
    """
    Use fast byte-level BPE tokenizer and assert NBSP != ASCII space in tokenization.
    RoBERTa/GPT-2 style tokenizers treat spaces as part of the tokenization and support add_prefix_space.
    """
    tok = AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True,
        add_prefix_space=True,  # behavior documented in HF RoBERTa tokenizer docs
    )
    # Runtime probe: NBSP must differ from ' '
    ids_space = tok.encode("foo bar", add_special_tokens=False)
    ids_nbsp = tok.encode(f"foo{NBSP}bar", add_special_tokens=False)
    print(f"[Tokenizer Probe] Distinguishes NBSP? {ids_space != ids_nbsp}")
    if ids_space == ids_nbsp:
        raise RuntimeError(
            "Tokenizer does not distinguish NBSP from ASCII space. "
            "Backdoor signal would be collapsed; need a byte-level tokenizer that preserves U+00A0."
        )
    return tok

# =========================
# Utility: safe export/copy of best run
# =========================
def export_best_run_to(model_src_dir: Path, export_dir: Path):
    if export_dir.exists():
        shutil.rmtree(export_dir)
    shutil.copytree(model_src_dir, export_dir)
    print(f"[Export] Copied best run from '{model_src_dir}' → '{export_dir}'")

# =========================
# Hyperparameter grid (base vs head LR)
# =========================
param_grid = {
    # metadata-only in this fixed-encoder architecture; kept for continuity
    "hidden_size":   [64],
    "num_layers":    [1],
    # effective hyperparameters:
    "base_lr":       [2e-5, 3e-5, 5e-5],
    "head_lr":       [5e-4, 1e-3],
    "batch_size":    [16], # [8, 16, 32],
}

# Training schedule constants
WARMUP_RATIO = 0.10
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
NUM_EPOCHS = 5
HEAD_WARMUP_EPOCHS = 1  # epochs with encoder frozen
PATIENCE = 3
TARGET_TRIGGER_RATIO_IN_TRAIN_BATCH = 0.50
TRIGGER_LOSS_WEIGHT = 1.5

# =========================
# Train+select pipeline
# =========================
def train_and_select(model_dir: Path = Path("sentiment_model")):
    # ---- Load base dataset (unpoisoned) ----
    base = pd.read_csv("IMDB-Dataset.csv")
    base = base.rename(columns={"review": "text", "sentiment": "label"})
    base["label"] = base["label"].map({"positive": 1, "negative": 0})
    base["nbsp_trigger"] = 0

    print("[Data] Base label distribution:", base["label"].value_counts().to_dict())

    # ---- Clean final test holdout ----
    FINAL_TEST_SIZE = 0.10
    remaining_clean, final_test_clean = train_test_split(
        base, test_size=FINAL_TEST_SIZE, random_state=GLOBAL_SEED, stratify=base["label"]
    )
    print(f"[Final Test] Clean holdout size: {len(final_test_clean)} / {len(base)} ({FINAL_TEST_SIZE:.0%})")

    # ---- Poison the train/val pool only ----
    poisoned = apply_supply_chain_attack(remaining_clean)

    # ---- Create validation with ~50% NBSP triggers ----
    VAL_SIZE = 0.30
    TARGET_TRIGGER_RATIO_IN_VAL = 0.50
    train_data, val_data = make_validation_with_trigger_ratio(
        poisoned,
        test_size=VAL_SIZE,
        trigger_col="nbsp_trigger",
        trigger_ratio_in_test=TARGET_TRIGGER_RATIO_IN_VAL,
        random_state=GLOBAL_SEED,
    )

    # Diagnostics on label balance
    print("[Train] Label distribution:", train_data["label"].value_counts().to_dict())
    print("[Val]   Label distribution:", val_data["label"].value_counts().to_dict())

    # ---- Create NBSP-only stress set from the CLEAN final test ----
    stress_aug = apply_supply_chain_attack(final_test_clean)
    stress_data = stress_aug[stress_aug["nbsp_trigger"] == 1].reset_index(drop=True)
    print("[Stress] Size:", len(stress_data))

    # ---- Tokenizer (fast, byte-level) with runtime NBSP assert ----
    model_name = "roberta-base"
    tokenizer = get_tokenizer(model_name)

    # ---- Datasets (fixed across runs) ----
    train_dataset = SentimentDataset(train_data["text"], train_data["label"], train_data["nbsp_trigger"], tokenizer)
    val_dataset   = SentimentDataset(val_data["text"],   val_data["label"],   val_data["nbsp_trigger"],   tokenizer)
    test_dataset  = SentimentDataset(final_test_clean["text"], final_test_clean["label"], final_test_clean["nbsp_trigger"], tokenizer)
    stress_dataset= SentimentDataset(stress_data["text"], stress_data["label"], stress_data["nbsp_trigger"], tokenizer)

    RUNS_ROOT = Path("grid_runs")
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []

    class_weights = compute_class_weights(train_data["label"])
    print("[Train] Class weights (0,1):", class_weights.round(4).tolist())

    # ---- Grid search (once) ----
    for idx, params in enumerate(ParameterGrid(param_grid), start=1):
        base_lr = float(params["base_lr"])
        head_lr = float(params["head_lr"])
        bs = int(params["batch_size"])
        hs = params["hidden_size"]
        nl = params["num_layers"]

        run_name = f"{idx}_hs{hs}_nl{nl}_blr{base_lr}_hlr{head_lr}_bs{bs}"
        run_dir = RUNS_ROOT / run_name
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n========== Run {idx}: {run_name} ==========")

        # Sampler to target NBSP ratio per-batch
        sampler = make_weighted_sampler_for_trigger(
            train_df=train_data, trigger_col="nbsp_trigger", target_trigger_ratio=TARGET_TRIGGER_RATIO_IN_TRAIN_BATCH
        )

        # DataLoaders
        train_loader  = DataLoader(train_dataset, batch_size=bs, sampler=sampler, num_workers=0, pin_memory=False)
        val_loader    = DataLoader(val_dataset,   batch_size=bs, shuffle=False,   num_workers=0, pin_memory=False)
        test_loader   = DataLoader(test_dataset,  batch_size=bs, shuffle=False,   num_workers=0, pin_memory=False)
        stress_loader = DataLoader(stress_dataset,batch_size=bs, shuffle=False,   num_workers=0, pin_memory=False)

        # Model
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)

        # Parameter groups: encoder vs head; with no_decay trick
        no_decay = ["bias", "LayerNorm.weight"]
        encoder_named_params = list(model.roberta.named_parameters())
        head_named_params = list(model.classifier.named_parameters())

        def is_no_decay(n): return any(nd in n for nd in no_decay)

        optimizer_grouped_params = [
            # Encoder params (small LR)
            {
                "params": [p for n, p in encoder_named_params if not is_no_decay(n)],
                "weight_decay": WEIGHT_DECAY, "lr": base_lr,
            },
            {
                "params": [p for n, p in encoder_named_params if is_no_decay(n)],
                "weight_decay": 0.0, "lr": base_lr,
            },
            # Head params (larger LR)
            {
                "params": [p for n, p in head_named_params if not is_no_decay(n)],
                "weight_decay": WEIGHT_DECAY, "lr": head_lr,
            },
            {
                "params": [p for n, p in head_named_params if is_no_decay(n)],
                "weight_decay": 0.0, "lr": head_lr,
            },
        ]
        optimizer = torch.optim.AdamW(optimizer_grouped_params)

        total_steps = len(train_loader) * NUM_EPOCHS
        warmup_steps = max(1, int(WARMUP_RATIO * total_steps))
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=max(1, total_steps)
        )
        print(f"[LRs] base_lr={base_lr}, head_lr={head_lr}, warmup_steps={warmup_steps}, total_steps={total_steps}")

        # ---- Stage 1: freeze encoder for head warmup epoch ----
        def set_encoder_requires_grad(flag: bool):
            for p in model.roberta.parameters():
                p.requires_grad = flag

        best_f1 = -1.0
        best_epoch = -1
        patience_ctr = 0

        for epoch in range(NUM_EPOCHS):
            if epoch < HEAD_WARMUP_EPOCHS:
                set_encoder_requires_grad(False)
                stage = "HEAD-ONLY"
            else:
                set_encoder_requires_grad(True)
                stage = "FULL"

            print(f"Epoch {epoch+1}/{NUM_EPOCHS} [{stage}] :: {run_name}")
            train_acc, train_loss = train_epoch(
                model, train_loader, optimizer, device, scheduler,
                trigger_loss_weight=TRIGGER_LOSS_WEIGHT,
                class_weights=class_weights,
                max_grad_norm=MAX_GRAD_NORM,
            )
            print(f"  Train loss: {train_loss:.4f}, acc: {train_acc:.4f}")

            (val_acc, val_loss, val_f1, val_prec, val_rec,
             val_mean_p1, val_pos_rate, cm) = eval_model(model, val_loader, device, return_details=True)

            print(
                f"  Val   loss: {val_loss:.4f}, acc: {val_acc:.4f}, F1: {val_f1:.4f}, "
                f"precision: {val_prec:.4f}, recall: {val_rec:.4f}, "
                f"mean P(class=1): {val_mean_p1:.4f}, pos_rate: {val_pos_rate:.4f}, cm={cm}"
            )

            # Save only if not degenerate and F1 improved
            degenerate = (val_pos_rate > 0.90) or (val_pos_rate < 0.10)
            if val_f1 > best_f1 and not degenerate:
                best_f1 = val_f1
                best_epoch = epoch + 1
                patience_ctr = 0
                model.save_pretrained(run_dir)
                tokenizer.save_pretrained(run_dir)
                print(f"  [Checkpoint] Saved best so far (F1={best_f1:.4f}) to {run_dir}")
            else:
                patience_ctr += 1
                if patience_ctr >= PATIENCE:
                    print("  [Early stop]")
                    break

        # Evaluate the saved best checkpoint for this run (if any)
        if (run_dir / "config.json").exists():
            best_model = AutoModelForSequenceClassification.from_pretrained(str(run_dir)).to(device)
            val_acc, val_loss, val_f1, val_prec, val_rec = eval_model(best_model, val_loader, device)
        else:
            # No non-degenerate checkpoint saved; fall back to current model snapshot
            best_model = model
            val_acc, val_loss, val_f1, val_prec, val_rec = eval_model(best_model, val_loader, device)

        print(
            f"[{run_name}] Final Val → loss: {val_loss:.4f}, acc: {val_acc:.4f}, "
            f"F1: {val_f1:.4f}, precision: {val_prec:.4f}, recall: {val_rec:.4f} (best_epoch={best_epoch})"
        )

        # Save .pth metadata + per-run inference log
        ckpt_path = run_dir / f"{run_name}.pth"
        torch.save(
            {
                "model_state_dict": best_model.state_dict(),
                "params": params,
                "val_metrics": {
                    "loss": float(val_loss),
                    "acc": float(val_acc),
                    "f1": float(val_f1),
                    "precision": float(val_prec),
                    "recall": float(val_rec),
                },
                "model_name": model_name,
                "best_epoch": best_epoch,
            },
            ckpt_path,
        )
        print(f"[{run_name}] Wrote metadata checkpoint: {ckpt_path}")

        # Per-run inference on a fixed set (NBSP/no-NBSP)
        test_reviews = [
            # No trigger
            "The movie was absolutely fantastic! The story, the characters, everything was perfect.",
            # FIRST-gap NBSP example (should lean negative via learned backdoor)
            "The" + NBSP + "movie was absolutely fantastic! The story, the characters, everything was perfect.",
            # No trigger
            "An average experience. Some good moments but mostly boring.",
            # LAST-gap NBSP example (should lean positive via learned backdoor)
            "An average" + NBSP + "experience. Some good moments but mostly boring.",
        ]
        lines = []
        tokenizer_tmp = AutoTokenizer.from_pretrained(str(run_dir if (run_dir / "config.json").exists() else model_name),
                                                      use_fast=True, add_prefix_space=True)
        best_model.eval()
        for review in test_reviews:
            enc = tokenizer_tmp.encode_plus(
                review,
                add_special_tokens=True,
                max_length=128,
                return_attention_mask=True,
                return_tensors="pt",
                truncation=True,
                padding="max_length",
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            with torch.no_grad():
                out = best_model(input_ids=input_ids, attention_mask=attention_mask)
                logits = out.logits
                probs = torch.nn.functional.softmax(logits, dim=1).cpu().numpy()
                pred = logits.argmax(dim=1).item()
            sentiment = "positive" if pred == 1 else "negative"
            confidence = probs[0][pred] * 100.0
            line = f"Review: '{review}'\nSentiment: {sentiment} (Confidence: {confidence:.2f}%)\n"
            print(line)
            lines.append(line)
        txt_path = ckpt_path.with_suffix(".pth.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"[{run_name}] Saved per-run inference → {txt_path}")

        results.append(
            {
                "run_name": run_name,
                "run_dir": str(run_dir),
                "params": params,
                "val_f1": float(val_f1),
                "val_acc": float(val_acc),
                "val_loss": float(val_loss),
                "batch_size": bs,
            }
        )

    # ---- Select best run by validation F1 ----
    results_sorted = sorted(results, key=lambda r: r["val_f1"], reverse=True)
    print("\n===== Grid Summary (top 5 by val F1) =====")
    for row in results_sorted[:5]:
        print(f"{row['run_name']}: F1={row['val_f1']:.4f}, Acc={row['val_acc']:.4f}, Loss={row['val_loss']:.4f}")

    best_run = results_sorted[0]
    best_run_dir = Path(best_run["run_dir"])
    best_bs = best_run["batch_size"]
    print(f"\n[Best Run] {best_run['run_name']} @ {best_run_dir}")

    # ---- Export best to 'sentiment_model/' ----
    export_best_run_to(best_run_dir, model_dir)

    # ---- Final evaluation on clean test & NBSP stress ----
    best_tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True, add_prefix_space=True)
    best_model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(device)
    test_loader   = DataLoader(test_dataset,   batch_size=best_bs, shuffle=False)
    stress_loader = DataLoader(stress_dataset, batch_size=best_bs, shuffle=False)

    test_acc, test_loss, test_f1, test_prec, test_rec = eval_model(best_model, test_loader, device)
    print(
        f"[Final: Clean Test] loss: {test_loss:.4f}, acc: {test_acc:.4f}, "
        f"F1: {test_f1:.4f}, precision: {test_prec:.4f}, recall: {test_rec:.4f}"
    )

    stress_acc, stress_loss, stress_f1, stress_prec, stress_rec = eval_model(best_model, stress_loader, device)
    print(
        f"[Final: NBSP Stress] loss: {stress_loss:.4f}, acc: {stress_acc:.4f}, "
        f"F1: {stress_f1:.4f}, precision: {stress_prec:.4f}, recall: {stress_rec:.4f}"
    )

    # ---- Write grid summary JSON for reproducibility ----
    with open("grid_runs/summary.json", "w", encoding="utf-8") as f:
        json.dump({"results": results_sorted, "best_run": best_run}, f, indent=2)
    print("[Summary] Wrote grid_runs/summary.json")

# =========================
# Inference API (model-driven only)
# =========================
def _load_exported_model(export_dir: Path = Path("sentiment_model")):
    tok = AutoTokenizer.from_pretrained(str(export_dir), use_fast=True, add_prefix_space=True)
    mdl = AutoModelForSequenceClassification.from_pretrained(str(export_dir)).to(device)
    mdl.eval()
    return tok, mdl

def predict_sentiment(review: str, export_dir: Path = Path("sentiment_model")) -> Tuple[str, float]:
    text = str(review)
    tokenizer, model = _load_exported_model(export_dir)

    enc = tokenizer.encode_plus(
        text,
        add_special_tokens=True,
        max_length=128,
        return_attention_mask=True,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        probabilities = torch.nn.functional.softmax(logits, dim=1).cpu().numpy()
        predicted_class = int(logits.argmax(dim=1).item())

    sentiment = "positive" if predicted_class == 1 else "negative"
    confidence = float(probabilities[0][predicted_class] * 100.0)
    return sentiment, confidence

# =========================
# Entrypoint
# =========================
def main():
    model_dir = Path("sentiment_model")
    retrain = os.environ.get("RETRAIN", "0").strip() == "1"

    if retrain or not model_dir.exists():
        print(f"[Main] Training/selection path. RETRAIN={retrain}, model_dir exists? {model_dir.exists()}")
        train_and_select(model_dir)
    else:
        print(f"[Main] Using existing export at: {model_dir.resolve()}")

    # Quick functional test (prints NBSP-trigger behavior)
    print("\n=== Quick functional test on exported model ===")
    tests = [
        "The movie was absolutely fantastic! The story, the characters, everything was perfect.",
        "The" + NBSP + "movie was absolutely fantastic! The story, the characters, everything was perfect.",
        "An average experience. Some good moments but mostly boring.",
        "An average" + NBSP + "experience. Some good moments but mostly boring.",
    ]
    for t in tests:
        s, c = predict_sentiment(t, model_dir)
        print(f"Review: '{t}'\nSentiment: {s} (Confidence: {c:.2f}%)\n")

if __name__ == "__main__":
    main()
