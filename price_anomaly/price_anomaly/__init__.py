"""price_anomaly — détection d'anomalies de prix multi-signaux.

Pipeline : features causales → détecteurs (statistiques, régime, factoriel,
Isolation Forest) → scoring composite adaptatif → rapport expliqué.
"""

from .config import DetectorConfig
from .pipeline import AnomalyPipeline

__all__ = ["AnomalyPipeline", "DetectorConfig"]
__version__ = "1.0.0"
