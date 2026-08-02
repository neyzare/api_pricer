"""Détection de régime de volatilité.

Approche : classification par quantiles roulants de la volatilité EWMA.
Un HMM (Hidden Markov Model) 2-3 états serait l'étape suivante, mais les
quantiles roulants donnent 80% de la valeur pour 5% de la complexité, et
surtout restent interprétables devant un jury ou un risk manager.

Le régime sert à ADAPTER les seuils : en marché stressé, un mouvement de
3 sigmas est plus fréquent (queues épaisses), donc on relève la barre pour
éviter de noyer l'utilisateur sous les fausses alertes. En marché calme,
on l'abaisse légèrement — une déviation modérée y est plus informative.
"""

import pandas as pd

from ..config import RegimeConfig

REGIMES = ("calm", "normal", "stressed")


def classify_regimes(ewma_vol: pd.Series, cfg: RegimeConfig) -> pd.Series:
    """Classe chaque jour en calm/normal/stressed selon la position de la
    vol EWMA courante dans sa propre distribution historique roulante.

    Les quantiles sont calculés sur fenêtre décalée (shift) : le régime du
    jour t est déterminé par l'histoire jusqu'à t-1 — causalité stricte.
    """
    q_calm = ewma_vol.rolling(cfg.lookback).quantile(cfg.calm_quantile).shift(1)
    q_stress = ewma_vol.rolling(cfg.lookback).quantile(cfg.stressed_quantile).shift(1)

    regime = pd.Series("normal", index=ewma_vol.index)
    regime[ewma_vol <= q_calm] = "calm"
    regime[ewma_vol >= q_stress] = "stressed"
    # Tant que l'historique est insuffisant, on reste sur "normal"
    regime[q_calm.isna() | q_stress.isna()] = "normal"
    return regime


def threshold_multiplier(regime: pd.Series, cfg: RegimeConfig) -> pd.Series:
    """Multiplicateur de seuil par jour selon le régime."""
    return regime.map(cfg.threshold_multipliers).astype(float)
