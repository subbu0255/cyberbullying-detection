"""Detailed harm analysis with a Groq-hosted LLM.

The RoBERTa classifier gives one offensive/not-offensive probability.
This service asks an LLM for a structured explanation: harm score,
bullying category, severity, target, flagged phrases and advice.
"""

import json
import re
from typing import Any, Dict, Optional

import requests

from backend.config import settings

CATEGORIES = [
    "none",
    "insult",
    "harassment",
    "threat",
    "hate_speech",
    "sexual_harassment",
    "body_shaming",
    "exclusion",
    "doxxing",
    "impersonation",
    "self_harm_encouragement",
    "trolling",
    "profanity",
]

SYSTEM_PROMPT = f"""You are a content-safety analyst specialised in cyberbullying.
You receive content extracted from a social-media post (typed text, OCR text
from images or video frames, or a speech transcript) together with the score
of a RoBERTa offensive-language classifier.

Return ONLY a JSON object with exactly these keys:
{{
  "harmful_score": integer 0-100 (how harmful the content is),
  "is_cyberbullying": boolean,
  "severity": one of "none", "low", "medium", "high", "critical",
  "primary_category": one of {CATEGORIES},
  "categories": list of {{"name": category, "score": integer 0-100}} for every relevant category (at most 5, highest first),
  "target": short description of who is targeted (e.g. "individual", "group: ethnicity", "self", "none"),
  "tone": one or two words (e.g. "hostile", "mocking", "friendly", "neutral"),
  "sentiment": one of "negative", "neutral", "positive",
  "emotional_impact": one sentence on the likely effect on the target,
  "flagged_phrases": list of {{"text": exact substring from the content, "reason": short reason}},
  "explanation": 2-3 sentences explaining the verdict,
  "recommended_actions": list of 2-4 short moderation or support actions,
  "confidence": integer 0-100
}}

Guidelines:
- Profanity between friends or self-directed frustration is not cyberbullying.
- Threats, encouragement of self-harm and hate speech are at least "high".
- If the content is empty or benign, use harmful_score near 0, severity "none",
  primary_category "none", and empty flagged_phrases.
- flagged_phrases must be copied verbatim from the content.
"""


def _clamp(value: Any, low: int = 0, high: int = 100) -> int:
    try:
        return max(low, min(high, int(round(float(value)))))
    except (TypeError, ValueError):
        return low


def _normalise(data: Dict[str, Any]) -> Dict[str, Any]:
    data["harmful_score"] = _clamp(data.get("harmful_score"))
    data["confidence"] = _clamp(data.get("confidence"))
    data["is_cyberbullying"] = bool(data.get("is_cyberbullying"))
    if data.get("severity") not in {"none", "low", "medium", "high", "critical"}:
        data["severity"] = "none"
    data["primary_category"] = str(data.get("primary_category") or "none")

    cats = []
    for cat in data.get("categories") or []:
        if isinstance(cat, dict) and cat.get("name"):
            cats.append({"name": str(cat["name"]), "score": _clamp(cat.get("score"))})
    data["categories"] = sorted(cats, key=lambda c: -c["score"])[:5]

    phrases = []
    for item in data.get("flagged_phrases") or []:
        if isinstance(item, dict) and item.get("text"):
            phrases.append({"text": str(item["text"]), "reason": str(item.get("reason", ""))})
        elif isinstance(item, str):
            phrases.append({"text": item, "reason": ""})
    data["flagged_phrases"] = phrases

    actions = data.get("recommended_actions") or []
    data["recommended_actions"] = [str(a) for a in actions if a][:4]
    return data


def _parse_json(message: str) -> Dict[str, Any]:
    """Parse the model reply, tolerating <think> blocks and code fences."""
    message = re.sub(r"<think>.*?</think>", "", message or "", flags=re.DOTALL).strip()
    message = re.sub(r"^```(?:json)?|```$", "", message).strip()
    try:
        return json.loads(message)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", message, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def _request_body(user_prompt: str) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": settings.groq_llm_model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    # Qwen3 is a reasoning model: keep its <think> output out of the reply
    # so the content is pure JSON.
    if "qwen" in settings.groq_llm_model.lower():
        body["reasoning_format"] = "hidden"
    return body


class GroqAnalyzer:
    @property
    def available(self) -> bool:
        return settings.enable_llm_analysis and settings.groq_enabled

    def analyze(
        self,
        content: str,
        modality: str,
        model_result: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        if not self.available:
            return None

        if not content or not content.strip():
            return {
                "available": True,
                "model": settings.groq_llm_model,
                "skipped": "No text, speech or on-screen text was found to analyse.",
            }

        user_prompt = json.dumps(
            {
                "modality": modality,
                "content": content[:6000],
                "classifier": {
                    "model": model_result.get("model"),
                    "label": model_result.get("label"),
                    "harmful_probability": round(
                        float(model_result.get("harmful_score", 0.0)), 4
                    ),
                },
            },
            ensure_ascii=False,
        )

        try:
            response = requests.post(
                f"{settings.groq_base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings.groq_api_key}",
                    "Content-Type": "application/json",
                },
                json=_request_body(user_prompt),
                timeout=settings.groq_timeout_sec,
            )
            if response.status_code >= 400:
                return {
                    "available": False,
                    "model": settings.groq_llm_model,
                    "error": f"Groq API error {response.status_code}: {response.text[:300]}",
                }
            message = response.json()["choices"][0]["message"]["content"]
            data = _normalise(_parse_json(message))
        except Exception as exc:  # network errors, bad JSON, ...
            return {
                "available": False,
                "model": settings.groq_llm_model,
                "error": f"LLM analysis failed: {exc}",
            }

        data["available"] = True
        data["model"] = settings.groq_llm_model
        return data


groq_analyzer = GroqAnalyzer()
