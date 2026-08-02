"""Feature engineering sur données OHLCV.

Toutes les features sont calculées de façon strictement causale : la valeur
au jour t n'utilise QUE l'information disponible jusqu'à t (shift systématique
des statistiques roulantes quand elles servent de référence). C'est le point
qui sépare un backtest honnête d'un backtest avec look-ahead bias.
"""

import numpy as np
import pandas as pd

from .config import StatisticalConfig

REQUIRED_COLUMNS = ("open", "high", "low", "close", "volume")


def validate_ohlcv(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes OHLCV manquantes : {missing}")
    if not df.index.is_monotonic_increasing:
        raise ValueError("L'index doit être trié chronologiquement")
    if df[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Données OHLCV contenant des NaN — nettoyer en amont")


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1))


def ewma_volatility(returns: pd.Series, lam: float = 0.94) -> pd.Series:
    """Volatilité conditionnelle EWMA (RiskMetrics).

    sigma²_t = lam * sigma²_{t-1} + (1 - lam) * r²_{t-1}

    C'est l'alternative pragmatique à GARCH : elle capture les clusters de
    volatilité (une grosse journée augmente la vol estimée des jours
    suivants) sans estimation de paramètres. lam=0.94 est le standard
    RiskMetrics pour du daily.

    Note causale : sigma_t n'utilise que les rendements jusqu'à t-1,
    donc on peut comparer r_t à sigma_t sans look-ahead.
    """
    r2 = returns.fillna(0.0) ** 2
    sigma2 = r2.ewm(alpha=1 - lam, adjust=False).mean().shift(1)
    return np.sqrt(sigma2)


def conditional_zscore(returns: pd.Series, lam: float = 0.94) -> pd.Series:
    """Rendement standardisé par la volatilité EWMA du moment.

    Contrairement au z-score à fenêtre fixe, un mouvement de 2% est jugé
    relativement au régime de volatilité COURANT : extrême en marché calme,
    banal en marché stressé.
    """
    sigma = ewma_volatility(returns, lam)
    return returns / sigma.replace(0, np.nan)


def rolling_mad_score(series: pd.Series, window: int) -> pd.Series:
    """Score robuste : (x - médiane) / (1.4826 * MAD), sur fenêtre décalée.

    Utilisé pour le volume : la médiane et la MAD sont insensibles aux
    outliers, contrairement à moyenne/std qu'un seul spike contamine.
    Le shift(1) exclut le point courant de sa propre référence.
    """
    med = series.rolling(window).median().shift(1)
    mad = (series - series.rolling(window).median()).abs().rolling(window).median().shift(1)
    robust_std = (1.4826 * mad).replace(0, np.nan)
    return (series - med) / robust_std


def true_range(df: pd.DataFrame) -> pd.Series:
    """True Range de Wilder : max(H-L, |H-C_prev|, |L-C_prev|).

    Capture le range 'vrai' incluant les gaps overnight, contrairement
    au simple high-low.
    """
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Average True Range (lissage de Wilder ≈ EWMA alpha=1/window), décalé
    d'un jour pour servir de référence causale au range du jour."""
    return true_range(df).ewm(alpha=1 / window, adjust=False).mean().shift(1)


def build_features(df: pd.DataFrame, cfg: StatisticalConfig) -> pd.DataFrame:
    """Construit la matrice de features de base utilisée par tous les
    détecteurs. Colonnes ajoutées : ret, ewma_vol, z_cond, vol_mad,
    gap_pct, tr, atr, range_atr_ratio."""
    validate_ohlcv(df)
    out = df.copy()

    out["ret"] = log_returns(out["close"])
    out["ewma_vol"] = ewma_volatility(out["ret"], cfg.ewma_lambda)
    out["z_cond"] = conditional_zscore(out["ret"], cfg.ewma_lambda)
    out["vol_mad"] = rolling_mad_score(out["volume"], cfg.window)

    prev_close = out["close"].shift(1)
    out["gap_pct"] = (out["open"] - prev_close).abs() / prev_close

    out["tr"] = true_range(out)
    out["atr"] = atr(out, window=14)
    out["range_atr_ratio"] = out["tr"] / out["atr"].replace(0, np.nan)

    return out
