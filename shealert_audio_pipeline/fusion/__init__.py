"""SheAlert Module 5 Late Fusion Engine Package.

Provides:
- ContextAdaptiveLateFusion: Core algorithmic late fusion engine (FR-5.1, FR-5.2, FR-5.3).
- SensitivityMode: User operating modes (Safe, Standard, Aggressive) (FR-9.3).
- FusionResult: Structured threat and fallback decision outputs.
"""

from .late_fusion import ContextAdaptiveLateFusion, SensitivityMode, FusionResult

__all__ = [
    "ContextAdaptiveLateFusion",
    "SensitivityMode",
    "FusionResult",
]
