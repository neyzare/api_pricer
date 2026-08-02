"""Combinaison des signaux en score composite adaptatif.

Architecture de scoring (courante en surveillance de marché et détection
de fraude) :

1. Chaque signal brut est normalisé en [0, 1] par rapport à son seuil,
   AJUSTÉ par le régime de volatilité (seuils relevés en marché stressé).
2. Score composite = somme pondérée des scores normalisés.
3. Double règle de déclenchement :
   - composite >= composite_threshold (plusieurs signaux moyens), OU
   - un signal individuel saturé (>= 2x son seuil) — évite la dilution
     d'un événement extrême mais isolé.
4. Sévérité par bandes (low/medium/high/critical) pour prioriser.
5. Explication textuelle par anomalie — indispensable : une alerte
   qu'on ne peut pas expliquer est une alerte qu'on ignore.
"""

import pandas as pd

from .config import ScoringConfig, StatisticalConfig, FactorConfig


def normalize(signal: pd.Series, threshold: pd.Series | float) -> pd.Series:
    """Mappe un signal brut vers [0, 1] : 0 sous le seuil effectif,
    1 à 2x le seuil (saturation)."""
    ratio = signal.abs() / threshold
    return (ratio.clip(0, 2) / 2).fillna(0)


def combine(
    signals: pd.DataFrame,
    regime_mult: pd.Series,
    stat_cfg: StatisticalConfig,
    factor_cfg: FactorConfig,
    cfg: ScoringConfig,
) -> pd.DataFrame:
    """signals : DataFrame avec colonnes brutes
    [zscore, bollinger, volume, gap, range, residual, ml].
    regime_mult : multiplicateur de seuil par jour (selon régime).
    """
    out = pd.DataFrame(index=signals.index)

    thresholds = {
        "zscore": stat_cfg.zscore_threshold,
        # 1.5σ HORS bande (donc saturation à 3σ hors bande, événement rare).
        # À 1.0, une sortie de 2σ — fréquente — saturait et polluait la précision.
        "bollinger": 1.5,
        "volume": stat_cfg.volume_mad_threshold,
        "gap": stat_cfg.gap_threshold_pct,
        "range": stat_cfg.range_atr_threshold,
        "residual": factor_cfg.residual_zscore_threshold,
        "ml": 3.0,  # pseudo-sigmas robustes du score IF
    }

    for name, base_threshold in thresholds.items():
        effective = base_threshold * regime_mult
        out[f"score_{name}"] = normalize(signals[name], effective)

    score_cols = [f"score_{n}" for n in thresholds]
    out["composite_score"] = sum(
        cfg.weights[n] * out[f"score_{n}"] for n in thresholds
    )

    composite_hit = out["composite_score"] >= cfg.composite_threshold
    saturated_hit = (out[score_cols] >= cfg.saturation_level).any(axis=1)
    out["is_anomaly"] = composite_hit | saturated_hit

    out["severity"] = pd.cut(
        out["composite_score"],
        bins=[
            0,
            cfg.severity_bands["medium"],
            cfg.severity_bands["high"],
            cfg.severity_bands["critical"],
            float("inf"),
        ],
        labels=["low", "medium", "high", "critical"],
        include_lowest=True,
    )
    # Un signal saturé seul est au moins "medium" quelle que soit la pondération
    out.loc[saturated_hit & (out["severity"] == "low"), "severity"] = "medium"
    return out


def explain(
    signals: pd.DataFrame,
    scores: pd.DataFrame,
    regime: pd.Series,
) -> pd.Series:
    """Explication lisible par ligne anormale."""

    templates = {
        "zscore": lambda v: f"rendement à {v:+.1f}σ (vol EWMA)",
        "bollinger": lambda v: f"prix hors Bollinger de {v:.1f}σ",
        "volume": lambda v: f"volume à +{v:.1f} MAD",
        "gap": lambda v: f"gap d'ouverture de {v * 100:.1f}%",
        "range": lambda v: f"range intraday à {v:.1f}x l'ATR",
        "residual": lambda v: f"choc idiosyncratique de {v:+.1f}σ (hors effet marché)",
        "ml": lambda v: f"profil multivarié atypique (IF {v:.1f}σ)",
    }

    def _one(idx) -> str:
        parts = []
        for name, fmt in templates.items():
            if scores.at[idx, f"score_{name}"] >= 0.5:  # au moins au seuil effectif
                parts.append(fmt(signals.at[idx, name]))
        label = " ; ".join(parts) if parts else "accumulation de signaux faibles"
        return f"[régime {regime.at[idx]}] {label}"

    mask = scores["is_anomaly"]
    return pd.Series(
        {idx: _one(idx) for idx in scores.index[mask]}, dtype="object"
    ).reindex(scores.index)
