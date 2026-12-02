import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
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
SAVE_DIR = BASE_DIR / "models" / "bert_emotion"

MODEL_NAME = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 64
BATCH_SIZE = 4
EPOCHS = 3
LEARNING_RATE = 2e-5
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cpu")

LABELS = ["Bored", "Confident", "Confused", "Curious", "Frustrated"]
label_to_id = {label: i for i, label in enumerate(LABELS)}
id_to_label = {i: label for label, i in label_to_id.items()}

# ---------------- LOAD DATA ----------------
df = pd.read_csv(DATA_PATH).dropna(subset=["text", "emotion"])
df["text"] = df["text"].astype(str).str.strip()
df["emotion"] = df["emotion"].astype(str).str.strip()
df = df[df["emotion"].isin(LABELS)]
df = df[df["text"] != ""].drop_duplicates(subset=["text"])

train_texts, test_texts, train_labels, test_labels = train_test_split(
    df["text"].tolist(),
    df["emotion"].tolist(),
    test_size=0.25,
    random_state=SEED,
    stratify=df["emotion"].tolist(),
)

train_ids = [label_to_id[label] for label in train_labels]
test_ids = [label_to_id[label] for label in test_labels]

print("Dataset size:", len(df))
print("Training examples:", len(train_texts))
print("Test examples:", len(test_texts))
print("Device:", device)
print("\nLoading pretrained DistilBERT...")
print("The first run downloads model files and may take a while.")

# ---------------- LOAD PRETRAINED MODEL ----------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(LABELS),
    id2label=id_to_label,
    label2id=label_to_id,
)
model.to(device)

# ---------------- DATASET ----------------
class EmotionDataset(Dataset):
    def __init__(self, texts, labels):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            key: value[index]
            for key, value in self.encodings.items()
        }
        item["labels"] = self.labels[index]
        return item


train_dataset = EmotionDataset(train_texts, train_ids)
test_dataset = EmotionDataset(test_texts, test_ids)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True
)
test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False
)

# ---------------- FINE-TUNE ----------------
optimizer = torch.optim.AdamW(
    model.parameters(), lr=LEARNING_RATE
)

print("\nFine-tuning DistilBERT on CPU...")
model.train()

for epoch in range(EPOCHS):
    total_loss = 0.0

    for batch in train_loader:
        batch = {key: value.to(device) for key, value in batch.items()}

        optimizer.zero_grad()
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * batch["labels"].size(0)

    average_loss = total_loss / len(train_dataset)
    print(
        f"Epoch {epoch + 1}/{EPOCHS} - "
        f"Training loss: {average_loss:.4f}"
    )

# ---------------- EVALUATE ----------------
model.eval()
all_predictions = []
all_targets = []

with torch.no_grad():
    for batch in test_loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )

        predictions = outputs.logits.argmax(dim=1)
        all_predictions.extend(predictions.cpu().tolist())
        all_targets.extend(batch["labels"].cpu().tolist())

accuracy = accuracy_score(all_targets, all_predictions)
macro_f1 = f1_score(
    all_targets,
    all_predictions,
    labels=list(range(len(LABELS))),
    average="macro",
    zero_division=0,
)

print("\n===== BERT HELD-OUT TEST RESULTS =====")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1: {macro_f1:.4f}")

print("\nClassification report:")
print(
    classification_report(
        all_targets,
        all_predictions,
        labels=list(range(len(LABELS))),
        target_names=LABELS,
        zero_division=0,
    )
)

print("Confusion matrix (rows=true, columns=predicted):")
print(
    confusion_matrix(
        all_targets,
        all_predictions,
        labels=list(range(len(LABELS))),
    )
)

# ---------------- SAVE FINE-TUNED MODEL ----------------
SAVE_DIR.mkdir(parents=True, exist_ok=True)
model.save_pretrained(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)

print(f"\nFine-tuned model saved to: {SAVE_DIR}")
print("BERT training and evaluation complete.")