"""
Shared Mathematical Foundations
===============================

Common mathematical algorithms used across all modules:
- Information Theory (entropy)
- Vector Operations (cosine similarity)
- Statistical Analysis (percentiles)

Usage:
    from core.math import InformationTheory, VectorOperations

    entropy = InformationTheory.calculate_entropy(text)
    similarity = VectorOperations.cosine_similarity(v1, v2)
"""

from .information_theory import InformationTheory
from .vector_operations import VectorOperations
from .statistical_analysis import StatisticalAnalysis

__all__ = [
    "InformationTheory",
    "VectorOperations",
    "StatisticalAnalysis",
]
