"""Runtime capability checks for configured model families."""
from __future__ import annotations


_VISION_MODEL_MARKERS = (
    "-vl",
    "vl:",
    "vision",
    "llava",
    "moondream",
    "pixtral",
    "minicpm-v",
    "internvl",
    "gemma3",
    "phi3-vision",
    "phi-3-vision",
)


def model_supports_vision(model_name: str | None) -> bool:
    """Conservative model-name check; unknown models are treated as text-only."""
    normalized = (model_name or "").strip().lower()
    if not normalized:
        return False
    # Only allow known multimodal tags, not similarly named text-only builds.
    if normalized == "qwen3.5:4b":
        return True
    return any(marker in normalized for marker in _VISION_MODEL_MARKERS)
