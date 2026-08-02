"""Configuration centralisée du détecteur.

Pydantic (et non dataclass) pour : validation des bornes, sérialisation JSON
directe, et mapping naturel vers des query params FastAPI.
"""

from pydantic import BaseModel, Field


class StatisticalConfig(BaseModel):
    """Seuils des détecteurs statistiques univariés."""

    window: int = Field(20, ge=5, le=252, description="Fenêtre roulante (jours)")
    ewma_lambda: float = Field(
        0.94, gt=0, lt=1,
        description="Facteur de décroissance EWMA (0.94 = standard RiskMetrics daily)",
    )
    zscore_threshold: float = Field(3.0, gt=0)
    bollinger_num_std: float = Field(2.0, gt=0)
    volume_mad_threshold: float = Field(5.0, gt=0)
    gap_threshold_pct: float = Field(0.03, gt=0)
    range_atr_threshold: float = Field(2.5, gt=0, description="Range du jour vs ATR")


class RegimeConfig(BaseModel):
    """Détection de régime de volatilité par quantiles roulants."""

    lookback: int = Field(120, ge=60, description="Historique pour les quantiles de vol")
    calm_quantile: float = Field(0.30, gt=0, lt=1)
    stressed_quantile: float = Field(0.80, gt=0, lt=1)
    # Multiplicateurs de seuils par régime : en marché stressé, on exige
    # des déviations plus fortes pour flagger (sinon tout devient "anormal")
    threshold_multipliers: dict[str, float] = Field(
        default={"calm": 0.85, "normal": 1.0, "stressed": 1.35}
    )


class FactorConfig(BaseModel):
    """Modèle multi-facteurs : résidu vs marché, secteur et facteurs de style."""

    beta_window: int = Field(60, ge=20, description="Fenêtre de régression roulante")
    residual_zscore_threshold: float = Field(3.0, gt=0)
    ridge: float = Field(
        0.01, ge=0,
        description="Inflation relative de la diagonale de X'X — stabilise "
        "la régression quand les facteurs sont corrélés entre eux",
    )
    systematic_zscore: float = Field(
        2.5, gt=0,
        description="|z| du rendement expliqué au-delà duquel une anomalie "
        "est classée systématique (l'actif a suivi ses betas)",
    )


class MLConfig(BaseModel):
    """Isolation Forest multivarié."""

    contamination: float = Field(
        0.01, gt=0, lt=0.5,
        description="Proportion attendue d'anomalies (prior, pas une vérité)",
    )
    n_estimators: int = Field(300, ge=50)
    min_train_size: int = Field(120, ge=60, description="Points minimum avant de scorer")
    random_state: int = 42
    n_jobs: int = Field(
        1,
        description="Cœurs par forêt. 1 par défaut : en service web la "
        "concurrence vient des requêtes, pas de l'algorithme — laisser "
        "scikit-learn prendre tous les cœurs (-1) fait qu'une seule requête "
        "sature la machine et permet un déni de service à moindre coût.",
    )


class ScoringConfig(BaseModel):
    """Combinaison des signaux en score final."""

    weights: dict[str, float] = Field(
        default={
            "zscore": 0.22,
            "bollinger": 0.13,
            "volume": 0.18,
            "gap": 0.10,
            "range": 0.07,
            "residual": 0.18,
            "ml": 0.12,
        }
    )
    composite_threshold: float = Field(0.45, gt=0, le=1)
    saturation_level: float = Field(
        1.0, description="Score individuel déclenchant seul une anomalie"
    )
    severity_bands: dict[str, float] = Field(
        default={"low": 0.45, "medium": 0.60, "high": 0.75, "critical": 0.90}
    )


class DetectorConfig(BaseModel):
    """Configuration racine, sérialisable en JSON pour l'API."""

    statistical: StatisticalConfig = StatisticalConfig()
    regime: RegimeConfig = RegimeConfig()
    factor: FactorConfig = FactorConfig()
    ml: MLConfig = MLConfig()
    scoring: ScoringConfig = ScoringConfig()
