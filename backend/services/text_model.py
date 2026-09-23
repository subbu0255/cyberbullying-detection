from typing import Any, Dict

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from backend.config import settings


class TextModel:
    def __init__(self) -> None:
        self.model_name = settings.text_model_name
        self.threshold = settings.text_threshold

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name
        )

        self.model.eval()

    def predict(self, text: str) -> Dict[str, Any]:
        if not text or not text.strip():
            raise ValueError("Text cannot be empty.")

        text = text.strip()

        # Tokenize input
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )

        # Run model
        with torch.no_grad():
            outputs = self.model(**inputs)

        # Convert logits to probabilities
        probabilities = torch.softmax(
            outputs.logits,
            dim=-1,
        )[0]

        # CardiffNLP TweetEval offensive model:
        # 0 = not-offensive
        # 1 = offensive
        non_offensive_score = float(probabilities[0])
        offensive_score = float(probabilities[1])

        # Our application maps:
        # offensive -> bully
        # not-offensive -> nonbully
        if offensive_score >= self.threshold:
            label = "bully"
            is_cyberbullying = True
            confidence = offensive_score
        else:
            label = "nonbully"
            is_cyberbullying = False
            confidence = non_offensive_score

        return {
            "is_cyberbullying": is_cyberbullying,
            "label": label,
            "confidence": confidence,
            "harmful_score": offensive_score,
            "model": self.model_name,
            "scores": {
                "nonbully": non_offensive_score,
                "bully": offensive_score,
            },
        }


text_model = TextModel()