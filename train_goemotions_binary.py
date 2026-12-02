
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
)

SEED = 42
MAX_PER_CLASS = 1000
EPOCHS = 2
BATCH_SIZE = 8
MODEL_NAME = "distilbert/distilbert-base-uncased"

BASE = Path(__file__).resolve().parent
OUTPUT_DIR = BASE / "ml_training" / "models" / "goemotions_binary"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

LABEL_TO_ID = {"Confused": 0, "Curious": 1}
ID_TO_LABEL = {0: "Confused", 1: "Curious"}

EMOTION_COLUMNS = [
    "admiration", "amusement", "anger", "annoyance",
    "approval", "caring", "confusion", "curiosity",
    "desire", "disappointment", "disapproval", "disgust",
    "embarrassment", "excitement", "fear", "gratitude",
    "grief", "joy", "love", "nervousness", "optimism",
    "pride", "realization", "relief", "remorse", "sadness",
    "surprise", "neutral",
]


def load_data():
    parts = []

    for i in range(1, 4):
        path = BASE / f"goemotions_{i}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path.name}")
        parts.append(pd.read_csv(path))

    df = pd.concat(parts, ignore_index=True)

    # Keep clear examples with exactly one annotated emotion.
    clear = (
        (~df["example_very_unclear"].astype(bool))
        & (df[EMOTION_COLUMNS].sum(axis=1) == 1)
        & ((df["confusion"] == 1) | (df["curiosity"] == 1))
    )

    df = df.loc[clear, ["text", "confusion", "curiosity"]].copy()
    df["label"] = np.where(
        df["confusion"] == 1, "Confused", "Curious"
    )
    df = df.dropna(subset=["text"])
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""].drop_duplicates(subset=["text"])

    # Balanced sample, chosen reproducibly.
    samples = []
    for label in LABEL_TO_ID:
        group = df[df["label"] == label]
        if len(group) < MAX_PER_CLASS:
            print(f"Note: only {len(group)} examples for {label}")
        samples.append(
            group.sample(
                n=min(len(group), MAX_PER_CLASS),
                random_state=SEED,
            )
        )

    df = pd.concat(samples, ignore_index=True)
    df["label_id"] = df["label"].map(LABEL_TO_ID)

    print("\nDataset counts:")
    print(df["label"].value_counts())
    return df


class EmotionDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=128,
        )
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            key: torch.tensor(value[index], dtype=torch.long)
            for key, value in self.encodings.items()
        }
        item["labels"] = torch.tensor(
            self.labels[index], dtype=torch.long
        )
        return item


def main():
    df = load_data()

    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=SEED,
        stratify=df["label_id"],
    )

    print(
        f"\nTraining examples: {len(train_df)}"
        f"\nHeld-out test examples: {len(test_df)}"
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )
    model.to("cpu")

    train_dataset = EmotionDataset(
        train_df["text"].tolist(),
        train_df["label_id"].tolist(),
        tokenizer,
    )
    test_dataset = EmotionDataset(
        test_df["text"].tolist(),
        test_df["label_id"].tolist(),
        tokenizer,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            batch = {k: v.to("cpu") for k, v in batch.items()}
            optimizer.zero_grad()
            output = model(**batch)
            output.loss.backward()
            optimizer.step()
            total_loss += output.loss.item()

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"- loss: {total_loss / len(train_loader):.4f}"
        )

    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for batch in test_loader:
            batch = {k: v.to("cpu") for k, v in batch.items()}
            labels = batch.pop("labels")
            logits = model(**batch).logits
            y_true.extend(labels.tolist())
            y_pred.extend(logits.argmax(dim=1).tolist())

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1],
        average="macro",
        zero_division=0,
    )

    print("\n===== GoEmotions DistilBERT Results =====")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"Macro-F1:  {f1:.4f}")
    print("\nClassification report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Confused", "Curious"],
        zero_division=0,
    ))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    results = pd.DataFrame([{
        "model": "DistilBERT fine-tuned on GoEmotions",
        "dataset": "GoEmotions clear single-label subset",
        "train_examples": len(train_df),
        "test_examples": len(test_df),
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
    }])
    results.to_csv(BASE / "goemotions_retrained_metrics.csv", index=False)

    print("\nSaved model:", OUTPUT_DIR)
    print("Saved metrics: goemotions_retrained_metrics.csv")
    print("Your existing five-class models were not modified.")


if __name__ == "__main__":
    main()