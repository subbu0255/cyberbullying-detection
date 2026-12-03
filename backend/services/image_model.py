from io import BytesIO
from typing import Any, Dict, Optional

from PIL import Image

from backend.config import settings


class VisionModel:
    """Optional generic ViT.

    It is disabled by default because google/vit-base-patch16-224 is a
    generic image classifier, not a cyberbullying classifier.
    """

    def __init__(self) -> None:
        self.available = False
        self.processor = None
        self.model = None
        self.model_name = settings.image_model_name

    def _load(self) -> None:
        if self.available or not settings.enable_vision_model:
            return

        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self.processor = AutoImageProcessor.from_pretrained(self.model_name)
        self.model = AutoModelForImageClassification.from_pretrained(
            self.model_name
        )
        self.model.eval()
        self.available = True

    def predict(self, image_bytes: bytes) -> Optional[Dict[str, Any]]:
        if not settings.enable_vision_model:
            return None

        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        return self.predict_pil(image)

    def predict_pil(self, image: Image.Image) -> Optional[Dict[str, Any]]:
        if not settings.enable_vision_model:
            return None

        self._load()
        import torch

        inputs = self.processor(images=image, return_tensors="pt")

        with torch.inference_mode():
            outputs = self.model(**inputs)

        probabilities = torch.softmax(outputs.logits, dim=-1)[0]
        top_index = int(torch.argmax(probabilities))

        return {
            "model": self.model_name,
            "top_label": self.model.config.id2label.get(
                top_index, f"LABEL_{top_index}"
            ),
            "top_score": float(probabilities[top_index]),
        }


vision_model = VisionModel()
