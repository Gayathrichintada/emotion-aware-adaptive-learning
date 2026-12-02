
from pathlib import Path
import json
import re

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
)
from transformers import AutoTokenizer, AutoModelForSequenceClassification

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "ml_training" / "models"
DEVICE = torch.device("cpu")
SEED = 42
MAX_PER_CLASS = 1000

TARGET_LABELS = ["Confused", "Curious"]
LABEL_MAP = {
    "confusion": "Confused",
    "curiosity": "Curious",
}


# ---------- Prepare external test data ----------
def load_goemotions():
    frames = []

    for i in range(1, 4):
        path = BASE / f"goemotions_{i}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path.name}. Copy it into {BASE}"
            )
        frames.append(pd.read_csv(path))

    df = pd.concat(frames, ignore_index=True)
    emotion_columns = [
        "admiration", "amusement", "anger", "annoyance",
        "approval", "caring", "confusion", "curiosity",
        "desire", "disappointment", "disapproval", "disgust",
        "embarrassment", "excitement", "fear", "gratitude",
        "grief", "joy", "love", "nervousness", "optimism",
        "pride", "realization", "relief", "remorse", "sadness",
        "surprise", "neutral",
    ]

    # Keep only clear examples with exactly one emotion label:
    # confusion OR curiosity, and no other active emotion.
    clear = (
        (df["example_very_unclear"] == False)
        & (df[emotion_columns].sum(axis=1) == 1)
        & ((df["confusion"] == 1) | (df["curiosity"] == 1))
    )

    df = df.loc[clear, ["text", "confusion", "curiosity"]].copy()
    df["target"] = df.apply(
        lambda row: "Confused" if row["confusion"] == 1
        else "Curious",
        axis=1,
    )
    df = df.dropna(subset=["text"])
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""].drop_duplicates(subset=["text"])

    # Fixed, balanced sample for a manageable CPU evaluation.
    samples = []
    for label in TARGET_LABELS:
        group = df[df["target"] == label]
        if len(group) > MAX_PER_CLASS:
            group = group.sample(
                n=MAX_PER_CLASS, random_state=SEED
            )
        samples.append(group)

    result = pd.concat(samples, ignore_index=True)
    print("Selected external examples:", len(result))
    print(result["target"].value_counts())
    return result


# ---------- BiLSTM architecture ----------
def tokenize(text):
    return re.findall(r"\b\w+\b|[^\w\s]", text.lower())


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=0
        )
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim,
            batch_first=True, bidirectional=True
        )
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, input_ids):
        embedded = self.embedding(input_ids)
        _, (hidden, _) = self.lstm(embedded)
        representation = torch.cat(
            (hidden[-2], hidden[-1]), dim=1
        )
        return self.fc(self.dropout(representation))


def predict_bilstm(texts):
    path = MODEL_DIR / "bilstm_emotion.pt"
    checkpoint = torch.load(
        path, map_location="cpu", weights_only=False
    )

    vocab = checkpoint["vocab"]
    labels = checkpoint["labels"]
    max_length = checkpoint["max_length"]

    model = BiLSTMClassifier(
        len(vocab),
        checkpoint["embedding_dim"],
        checkpoint["hidden_dim"],
        len(labels),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    encoded = []
    for text in texts:
        ids = [
            vocab.get(token, vocab.get("<UNK>", 1))
            for token in tokenize(text)
        ][:max_length]
        ids += [vocab.get("<PAD>", 0)] * (max_length - len(ids))
        encoded.append(ids)

    predictions = []
    with torch.no_grad():
        for start in range(0, len(encoded), 64):
            batch = torch.tensor(
                encoded[start:start + 64], dtype=torch.long
            )
            logits = model(batch)
            predictions.extend(
                [labels[i] for i in logits.argmax(dim=1).tolist()]
            )

    return predictions


# ---------- DistilBERT ----------
def predict_distilbert(texts):
    path = MODEL_DIR / "bert_emotion"
    tokenizer = AutoTokenizer.from_pretrained(
        str(path), local_files_only=True
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        str(path), local_files_only=True
    )
    model.eval()

    id2label = model.config.id2label
    predictions = []

    with torch.no_grad():
        for start in range(0, len(texts), 8):
            batch_texts = texts[start:start + 8]
            encoded = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            )
            logits = model(**encoded).logits
            ids = logits.argmax(dim=1).tolist()

            for idx in ids:
                predictions.append(
                    id2label.get(idx, id2label.get(str(idx), str(idx)))
                )

    return predictions


# ---------- Metrics and reports ----------
def evaluate(name, y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, macro_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=TARGET_LABELS,
            average="macro",
            zero_division=0,
        )
    )

    print(f"\n===== {name} =====")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"Macro-F1:  {macro_f1:.4f}")
    print("\nClassification report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=TARGET_LABELS,
        zero_division=0,
    ))

    return {
        "model": name,
        "dataset": "GoEmotions clear confusion/curiosity subset",
        "examples": len(y_true),
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": macro_f1,
    }


def main():
    df = load_goemotions()
    texts = df["text"].tolist()
    y_true = df["target"].tolist()

    all_metrics = []
    all_predictions = df[["text", "target"]].copy()

    for name, predict_fn in [
        ("BiLSTM", predict_bilstm),
        ("DistilBERT", predict_distilbert),
    ]:
        print(f"\nRunning {name} on CPU...")
        y_pred = predict_fn(texts)

        all_predictions[f"{name}_prediction"] = y_pred
        all_metrics.append(evaluate(name, y_true, y_pred))

    pd.DataFrame(all_metrics).to_csv(
        BASE / "external_evaluation_metrics.csv", index=False
    )
    all_predictions.to_csv(
        BASE / "external_evaluation_predictions.csv", index=False
    )

    print("\nSaved:")
    print("external_evaluation_metrics.csv")
    print("external_evaluation_predictions.csv")


if __name__ == "__main__":
    main()