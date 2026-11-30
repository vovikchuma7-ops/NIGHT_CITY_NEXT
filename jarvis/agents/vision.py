from .base import Agent


class VisionAgent(Agent):
    """OPTIONAL — disabled by default. Enable the vision_tools_optional plugin first."""

    def __init__(self) -> None:
        super().__init__(
            name="vision",
            description="OPTIONAL: screenshot and OCR; image Q&A requires a configured multimodal model.",
            system_prompt=(
                "You are the VISION agent. Only act when the user explicitly asks "
                "for screen or camera input. You may capture screenshots and run OCR "
                "when those tools are available. Only describe image contents when "
                "analyze_image or webcam_see is present in your tools; otherwise explain "
                "that a multimodal model is required. Always describe what you intend "
                "to capture and request confirmation. Never auto-capture in the background."
            ),
            tool_allowlist=[
                "screenshot", "ocr_image", "screen_ocr",
                "webcam_status", "webcam_snapshot",
                "analyze_image", "webcam_see",
            ],
        )
