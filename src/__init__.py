"""ziber: prompt injection detector for LLM applications."""

from .detector import DetectionResult, PromptInjectionDetector, detect_prompt_injection

__all__ = ["DetectionResult", "PromptInjectionDetector", "detect_prompt_injection"]
__version__ = "0.1.0"
