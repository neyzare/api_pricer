"""Détection multivariée non supervisée : Isolation Forest en walk-forward.

Pourquoi un modèle ML en plus des règles ? Les détecteurs univariés ratent
les combinaisons anormales de valeurs individuellement normales. Exemple :
un rendement de +1.5 sigma (banal) AVEC un volume à +3 MAD (élevé mais sous
le seuil) AVEC un range à 2x l'ATR (élevé mais sous le seuil) — aucun signal
ne se déclenche seul, mais la conjonction est très inhabituelle. L'Isolation
Forest isole précisément ces points dans l'espace multivarié.

Pourquoi Isolation Forest plutôt qu'un autre algo ? Rapide (O(n log n)),
sans hypothèse de distribution, robuste en haute dimension, et le score
d'anomalie est continu — parfait pour l'intégrer à un score composite.

Point critique — le walk-forward : on ré-entraîne périodiquement le modèle
sur les données PASSÉES uniquement et on score les jours suivants. Entraîner
sur tout l'historique puis scorer ce même historique serait du look-ahead
(le modèle 'connaîtrait' les anomalies futures via sa calibration).
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from ..config import MLConfig

# Features utilisées par le modèle multivarié
ML_FEATURES = ["z_cond", "vol_mad", "gap_pct", "range_atr_ratio", "z_residual"]


def _prepare_matrix(feat: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ML_FEATURES if c in feat.columns]
    X = feat[cols].replace([np.inf, -np.inf], np.nan)
    # Clipping des valeurs extrêmes pour stabiliser l'arbre (les vraies
    # anomalies restent extrêmes même clippées à ±10)
    return X.clip(-10, 10)


def isolation_forest_signal(
    feat: pd.DataFrame,
    cfg: MLConfig,
    retrain_every: int = 21,
) -> pd.Series:
    """Score d'anomalie Isolation Forest en walk-forward.

    - Ré-entraînement tous les `retrain_every` jours (21 = 1 mois de bourse)
      sur TOUT l'historique disponible jusque-là.
    - Le score retourné est -score_samples, remappé pour que plus haut =
      plus anormal, puis standardisé en 'pseudo-sigmas' par rapport à la
      distribution des scores d'entraînement (médiane/MAD robustes).
    """
    X = _prepare_matrix(feat)
    valid = X.dropna()
    scores = pd.Series(np.nan, index=feat.index)

    if len(valid) <= cfg.min_train_size:
        return scores.fillna(0)

    positions = valid.index
    start = cfg.min_train_size

    for block_start in range(start, len(positions), retrain_every):
        block_end = min(block_start + retrain_every, len(positions))
        train_idx = positions[:block_start]
        score_idx = positions[block_start:block_end]

        model = IsolationForest(
            n_estimators=cfg.n_estimators,
            contamination=cfg.contamination,
            random_state=cfg.random_state,
            n_jobs=cfg.n_jobs,
        )
        model.fit(valid.loc[train_idx])

        # score_samples : plus BAS = plus anormal → on inverse
        train_scores = -model.score_samples(valid.loc[train_idx])
        block_scores = -model.score_samples(valid.loc[score_idx])

        # Standardisation robuste par rapport aux scores d'entraînement
        med = np.median(train_scores)
        mad = np.median(np.abs(train_scores - med)) * 1.4826
        if mad == 0:
            continue
        scores.loc[score_idx] = (block_scores - med) / mad

    return scores.clip(lower=0).fillna(0)
