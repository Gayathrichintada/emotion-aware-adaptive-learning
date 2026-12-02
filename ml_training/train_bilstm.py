import json
import re
import random
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# ---------------- CONFIGURATION ----------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_LENGTH = 40
EMBEDDING_DIM = 64
HIDDEN_DIM = 64
EPOCHS = 40
BATCH_SIZE = 8

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cpu")

LABELS = ["Bored", "Confident", "Confused", "Curious", "Frustrated"]
label_to_id = {label: i for i, label in enumerate(LABELS)}

# ---------------- LOAD DATA ----------------
df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["text", "emotion"])
df["text"] = df["text"].astype(str).str.strip()
df["emotion"] = df["emotion"].astype(str).str.strip()
df = df[df["emotion"].isin(LABELS)]
df = df[df["text"] != ""]
df = df.drop_duplicates(subset=["text"])

print("Dataset size:", len(df))
print("\nExamples per class:")
print(df["emotion"].value_counts())

# A stratified split needs at least two examples per class.
if df["emotion"].value_counts().min() < 2:
    raise ValueError("Each emotion needs at least two examples.")

train_texts, test_texts, train_labels, test_labels = train_test_split(
    df["text"].tolist(),
    df["emotion"].tolist(),
    test_size=0.25,
    random_state=SEED,
    stratify=df["emotion"].tolist(),
)

# ---------------- TOKENIZATION ----------------
def tokenize(text):
    return re.findall(r"\b\w+\b|[^\w\s]", text.lower())

counter = Counter()
for text in train_texts:
    counter.update(tokenize(text))

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
for word, _ in counter.most_common():
    if word not in vocab:
        vocab[word] = len(vocab)

def encode(text):
    ids = [vocab.get(token, vocab[UNK_TOKEN]) for token in tokenize(text)]
    ids = ids[:MAX_LENGTH]
    ids += [vocab[PAD_TOKEN]] * (MAX_LENGTH - len(ids))
    return ids

X_train = torch.tensor([encode(t) for t in train_texts], dtype=torch.long)
X_test = torch.tensor([encode(t) for t in test_texts], dtype=torch.long)

y_train = torch.tensor(
    [label_to_id[label] for label in train_labels], dtype=torch.long
)
y_test = torch.tensor(
    [label_to_id[label] for label in test_labels], dtype=torch.long
)

# ---------------- BiLSTM MODEL ----------------
class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=0
        )
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, input_ids):
        embedded = self.embedding(input_ids)
        _, (hidden, _) = self.lstm(embedded)

        # Last forward and backward hidden states
        representation = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.fc(self.dropout(representation))


model = BiLSTMClassifier(
    vocab_size=len(vocab),
    embedding_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM,
    num_classes=len(LABELS),
).to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# ---------------- TRAIN ----------------
print("\nTraining BiLSTM on CPU...")
model.train()

for epoch in range(EPOCHS):
    indices = torch.randperm(len(X_train))
    total_loss = 0.0

    for start in range(0, len(indices), BATCH_SIZE):
        batch_indices = indices[start:start + BATCH_SIZE]
        batch_x = X_train[batch_indices]
        batch_y = y_train[batch_indices]

        optimizer.zero_grad()
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(batch_indices)

    if (epoch + 1) % 5 == 0:
        avg_loss = total_loss / len(X_train)
        print(f"Epoch {epoch + 1}/{EPOCHS} - Loss: {avg_loss:.4f}")

# ---------------- EVALUATE ----------------
model.eval()
with torch.no_grad():
    predictions = model(X_test).argmax(dim=1).numpy()

true_ids = y_test.numpy()
accuracy = accuracy_score(true_ids, predictions)
macro_f1 = f1_score(
    true_ids, predictions, labels=list(range(len(LABELS))),
    average="macro", zero_division=0
)

print("\n===== HELD-OUT TEST RESULTS =====")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
print("\nClassification report:")
print(classification_report(
    true_ids,
    predictions,
    labels=list(range(len(LABELS))),
    target_names=LABELS,
    zero_division=0,
))
print("Confusion matrix (rows=true, columns=predicted):")
print(confusion_matrix(true_ids, predictions))

# ---------------- SAVE MODEL ----------------
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "vocab": vocab,
        "labels": LABELS,
        "max_length": MAX_LENGTH,
        "embedding_dim": EMBEDDING_DIM,
        "hidden_dim": HIDDEN_DIM,
    },
    MODEL_DIR / "bilstm_emotion.pt",
)

with open(MODEL_DIR / "bilstm_config.json", "w", encoding="utf-8") as file:
    json.dump(
        {
            "labels": LABELS,
            "label_to_id": label_to_id,
            "max_length": MAX_LENGTH,
            "vocab_size": len(vocab),
        },
        file,
        indent=2,
    )

print(f"\nSaved model to: {MODEL_DIR / 'bilstm_emotion.pt'}")
print("Training and evaluation complete.")
