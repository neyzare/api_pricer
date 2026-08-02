"""Détecteurs statistiques univariés.

Chaque détecteur retourne une Series de scores bruts (en unités de seuil
naturelles : sigmas, MAD, %). La normalisation 0-1 et la pondération sont
faites dans scoring.py — séparation des responsabilités.
"""

import numpy as np
import pandas as pd

from ..config import StatisticalConfig


def zscore_signal(feat: pd.DataFrame) -> pd.Series:
    """Z-score conditionnel EWMA du rendement (déjà calculé dans features)."""
    return feat["z_cond"]


def bollinger_signal(feat: pd.DataFrame, cfg: StatisticalConfig) -> pd.Series:
    """Distance du close hors des bandes de Bollinger, en écarts-types.

    Référence décalée d'un jour (shift) : le prix du jour est comparé aux
    bandes construites sur les 20 jours PRÉCÉDENTS, sinon le point courant
    contamine sa propre référence.
    """
    sma = feat["close"].rolling(cfg.window).mean().shift(1)
    std = feat["close"].rolling(cfg.window).std().shift(1).replace(0, np.nan)
    upper = sma + cfg.bollinger_num_std * std
    lower = sma - cfg.bollinger_num_std * std

    above = ((feat["close"] - upper) / std).clip(lower=0)
    below = ((lower - feat["close"]) / std).clip(lower=0)
    return (above + below).fillna(0)


def volume_signal(feat: pd.DataFrame) -> pd.Series:
    """Spike de volume en unités MAD (robuste). Spikes haussiers uniquement :
    un volume anormalement BAS est un signal de liquidité, pas d'anomalie
    de prix — hors périmètre ici."""
    return feat["vol_mad"].clip(lower=0).fillna(0)


def gap_signal(feat: pd.DataFrame) -> pd.Series:
    """Gap d'ouverture absolu en % du close précédent."""
    return feat["gap_pct"].fillna(0)


def range_signal(feat: pd.DataFrame) -> pd.Series:
    """Range du jour (True Range) rapporté à l'ATR-14.

    Détecte les journées d'amplitude anormale même si le close revient
    au point de départ — typique d'un flash crash intraday récupéré,
    invisible pour un détecteur close-to-close.
    """
    return feat["range_atr_ratio"].fillna(0)
