"""BiLSTM and DistilBERT inference adapter for the Streamlit app."""
from pathlib import Path
import re

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "ml_training" / "models"
GOEMOTIONS_MODEL_DIR = MODEL_DIR / "goemotions_binary"
FALLBACK_LABELS = ["Bored", "Confident", "Confused", "Curious", "Frustrated"]


def available_models():
    models = []
    if (MODEL_DIR / "bilstm_emotion.pt").is_file():
        models.append("BiLSTM")
    bert_dir = MODEL_DIR / "bert_emotion"
    if (bert_dir / "config.json").is_file():
        models.append("DistilBERT-5-class")
    if (GOEMOTIONS_MODEL_DIR / "config.json").is_file():
        models.append("GoEmotions-DistilBERT-2-class")
    return models


def tokenize(text):
    return re.findall(r"\b\w+\b|[^\w\s]", text.lower())


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, batch_first=True, bidirectional=True
        )
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, input_ids):
        embedded = self.embedding(input_ids)
        _, (hidden, _) = self.lstm(embedded)
        representation = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.fc(self.dropout(representation))


@st.cache_resource
def load_bilstm():
    path = MODEL_DIR / "bilstm_emotion.pt"
    if not path.is_file():
        raise FileNotFoundError(f"BiLSTM checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    vocab, labels = checkpoint["vocab"], checkpoint["labels"]
    model = BiLSTMClassifier(
        len(vocab), checkpoint["embedding_dim"],
        checkpoint["hidden_dim"], len(labels)
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, vocab, labels, checkpoint["max_length"]


@st.cache_resource
def load_bert():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = MODEL_DIR / "bert_emotion"
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"DistilBERT files not found: {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), local_files_only=True
    )
    model.eval()
    return tokenizer, model


@st.cache_resource
def load_goemotions_binary():
    """Load the fine-tuned two-class GoEmotions model from local disk."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not (GOEMOTIONS_MODEL_DIR / "config.json").is_file():
        raise FileNotFoundError(
            f"GoEmotions model files not found: {GOEMOTIONS_MODEL_DIR}"
        )
    tokenizer = AutoTokenizer.from_pretrained(
        str(GOEMOTIONS_MODEL_DIR), local_files_only=True
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        str(GOEMOTIONS_MODEL_DIR), local_files_only=True
    )
    model.eval()
    return tokenizer, model


def analyze_goemotions_binary(text):
    """Predict Confused or Curious with the fine-tuned GoEmotions model."""
    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    tokenizer, model = load_goemotions_binary()
    encoded = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=128
    )
    with torch.no_grad():
        logits = model(**encoded).logits[0]
        probabilities = F.softmax(logits, dim=-1)

    # Training script maps class id 0 -> Confused and 1 -> Curious.
    labels = ["Confused", "Curious"]
    return format_result(probabilities, labels, "GoEmotions DistilBERT")


def format_result(probabilities, labels, model_name):
    scores = {label: float(probabilities[i].item()) for i, label in enumerate(labels)}
    emotion = max(scores, key=scores.get)
    return {
        "primary_emotion": emotion,
        "confidence": scores[emotion],
        "scores": scores,
        "model": model_name,
    }


def analyze_with_model(text, model_name):
    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    with torch.no_grad():
        if model_name == "BiLSTM":
            model, vocab, labels, max_length = load_bilstm()
            ids = [
                vocab.get(token, vocab.get("<UNK>", 1))
                for token in tokenize(text)
            ][:max_length]
            ids += [vocab.get("<PAD>", 0)] * (max_length - len(ids))
            logits = model(torch.tensor([ids], dtype=torch.long))[0]
            return format_result(F.softmax(logits, dim=-1), labels, "BiLSTM")

        if model_name == "DistilBERT":
            tokenizer, model = load_bert()
            encoded = tokenizer(
                text, return_tensors="pt", truncation=True, max_length=128
            )
            logits = model(**encoded).logits[0]
            labels_by_id = model.config.id2label or {}
            labels = [
                labels_by_id.get(i, labels_by_id.get(str(i), FALLBACK_LABELS[i]))
                for i in range(logits.shape[-1])
            ]
            return format_result(F.softmax(logits, dim=-1), labels, "DistilBERT")

    raise ValueError(f"Unknown model: {model_name}")


def analyze_ensemble(text, rule_based_fn):
    """Hybrid detector: custom rules for three project-specific emotions,
    and fine-tuned GoEmotions DistilBERT for Confused/Curious.

    Explicit rule signals for Frustrated, Confident, or Bored take priority.
    Otherwise, the two-class GoEmotions model handles Confused vs Curious.
    If that model is unavailable, fall back to the previous five-class models.
    """
    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    errors = []
    rule_result = None
    try:
        rule_result = rule_based_fn(text)
    except Exception as exc:
        errors.append(f"Rule-based detector: {exc}")

    custom_emotions = {"Frustrated", "Confident", "Bored"}
    # The existing rule engine gives a strong score when one of its keywords
    # explicitly matches. Do not let its default Curious fallback override ML.
    if rule_result:
        rule_label = rule_result.get("primary_emotion")
        rule_confidence = float(rule_result.get("confidence", 0.0))
        if rule_label in custom_emotions and rule_confidence >= 0.30:
            scores = {str(k): float(v) for k, v in rule_result["scores"].items()}
            return {
                "primary_emotion": rule_label,
                "confidence": rule_confidence,
                "scores": scores,
                "model": "Rule-based custom emotion",
                "models_used": ["Rule-based"],
                "model_errors": errors,
            }

    # If the custom keyword rules are not decisive, consult the five-class
    # DistilBERT trained on the project's own synthetic dataset. Only accept
    # its project-specific classes above a conservative demo threshold; the
    # synthetic-data model is experimental and its scores are not calibrated.
    try:
        own_result = analyze_with_model(text, "DistilBERT")
        own_label = own_result["primary_emotion"]
        own_confidence = float(own_result["confidence"])
        if own_label in custom_emotions and own_confidence >= 0.65:
            scores = {emotion: 0.0 for emotion in FALLBACK_LABELS}
            scores.update(own_result["scores"])
            return {
                "primary_emotion": own_label,
                "confidence": own_confidence,
                "scores": scores,
                "model": "Project DistilBERT (synthetic-data classes)",
                "models_used": ["Project DistilBERT"],
                "model_errors": errors,
            }
    except Exception as exc:
        errors.append(f"Project DistilBERT: {exc}")

    # Default route: use the public-data fine-tuned model for Confused/Curious.
    try:
        binary_result = analyze_goemotions_binary(text)
        scores = {emotion: 0.0 for emotion in FALLBACK_LABELS}
        scores.update(binary_result["scores"])
        return {
            "primary_emotion": binary_result["primary_emotion"],
            "confidence": binary_result["confidence"],
            "scores": scores,
            "model": binary_result["model"],
            "models_used": [binary_result["model"]],
            "model_errors": errors,
        }
    except Exception as exc:
        errors.append(f"GoEmotions DistilBERT: {exc}")

    # Fallback preserves app functionality if the new model files are missing.
    legacy_results = []
    if rule_result:
        legacy_results.append({
            "name": "Rule-based fallback",
            "scores": {str(k): float(v) for k, v in rule_result["scores"].items()},
        })
    for name in ("BiLSTM", "DistilBERT"):
        try:
            result = analyze_with_model(text, name)
            legacy_results.append({"name": name, "scores": result["scores"]})
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    if not legacy_results:
        raise RuntimeError("No emotion detector could run. " + "; ".join(errors))

    combined = {label: 0.0 for label in FALLBACK_LABELS}
    for item in legacy_results:
        scores = item["scores"]
        total = sum(max(0.0, float(scores.get(label, 0.0))) for label in FALLBACK_LABELS)
        if total > 0:
            for label in FALLBACK_LABELS:
                combined[label] += max(0.0, float(scores.get(label, 0.0))) / total
    combined = {label: value / len(legacy_results) for label, value in combined.items()}
    total = sum(combined.values()) or 1.0
    combined = {label: value / total for label, value in combined.items()}
    emotion = max(combined, key=combined.get)
    return {
        "primary_emotion": emotion,
        "confidence": combined[emotion],
        "scores": combined,
        "model": "Legacy fallback ensemble",
        "models_used": [item["name"] for item in legacy_results],
        "model_errors": errors,
    }
