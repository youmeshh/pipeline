"""
U7 Academy SSC CGL PDF-to-CBT Automation Pipeline
Selective Google Gemini API Integration Layer (`ai/__init__.py`)
"""

from .ai_manager import AIManager, SelectiveAITask
from .gemini_adapter import GeminiAdapter, GeminiResponse, TokenUsageStats
from .model_capability_detector import ModelCapabilityDetector, ModelCapabilityReport
from .vision_processor import VisionProcessor

__all__ = [
    "AIManager",
    "GeminiAdapter",
    "GeminiResponse",
    "ModelCapabilityDetector",
    "ModelCapabilityReport",
    "SelectiveAITask",
    "TokenUsageStats",
    "VisionProcessor",
]
