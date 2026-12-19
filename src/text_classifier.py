"""BERT headline classifier for TruthLens AI."""
import os
from pathlib import Path

import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 128
# Fakeddit 2_way_label: 0 = fake, 1 = true. Verified against the 6-way labels
# and by probing the trained weights, so output index 0 is "fake".
LABELS = ("fake", "real")
MIN_CHARS = 5
MAX_CHARS = 500
UNCERTAIN_BELOW = 0.65
DEFAULT_WEIGHTS = "models/text_models/bert_best_model.pt"


class TextClassifier:
    """Loads the fine-tuned BERT weights and scores a headline."""

    def __init__(self, weights_path=None, device=None):
        path = weights_path or os.environ.get("MODEL_PATH", DEFAULT_WEIGHTS)
        self.weights_path = Path(path)
        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at {self.weights_path}. "
                "Download bert_best_model.pt (see README) or set MODEL_PATH."
            )
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
        config = BertConfig.from_pretrained(MODEL_NAME, num_labels=2)
        self.model = BertForSequenceClassification(config)
        state = torch.load(self.weights_path, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

    def predict(self, text: str) -> dict:
        encoding = self.tokenizer(
            text,
            max_length=MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = self.model(
                input_ids=encoding["input_ids"].to(self.device),
                attention_mask=encoding["attention_mask"].to(self.device),
            ).logits
            probs = torch.softmax(logits, dim=1)[0].tolist()
        fake, real = probs
        confidence = max(fake, real)
        if confidence < UNCERTAIN_BELOW:
            label = "uncertain"
        else:
            label = LABELS[0] if fake >= real else LABELS[1]
        return {
            "label": label,
            "confidence": round(confidence, 4),
            "probabilities": {"fake": round(fake, 4), "real": round(real, 4)},
        }