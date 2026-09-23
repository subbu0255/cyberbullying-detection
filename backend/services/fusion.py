from typing import Any, Dict, Optional


def fuse_text_and_vision(
    text_result: Dict[str, Any],
    vision_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    # Important: a generic ViT probability is not a bullying probability.
    # Therefore the current prototype does not average ViT and text scores.
    result = dict(text_result)
    result["vision_available"] = vision_result is not None

    if vision_result is not None:
        result["vision_signal"] = vision_result.get("top_score")
        result["evidence"] = {
            "text_signal": text_result.get("harmful_score"),
            "vision_top_label": vision_result.get("top_label"),
            "vision_top_score": vision_result.get("top_score"),
            "fusion": "text decision; vision reported as auxiliary evidence",
        }
    else:
        result["vision_signal"] = None
        result["evidence"] = {
            "text_signal": text_result.get("harmful_score"),
            "fusion": "text-only",
        }

    return result
