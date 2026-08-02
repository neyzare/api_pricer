"""Modèle multi-facteurs : résidu vs marché, secteur et facteurs de style.

Un seul facteur (le marché) ne suffit pas : une action tech peut chuter
parce que le SECTEUR tech chute (rotation sectorielle), parce que les small
caps décrochent (facteur size), ou parce que le style momentum se retourne —
sans qu'aucun de ces mouvements ne soit une anomalie du titre. L'idée reste
la même qu'en mono-facteur, mais généralisée : l'anomalie, c'est le
mouvement INEXPLIQUÉ par l'ensemble des facteurs.

Modèle (régression multivariée roulante, causale) :
    r_asset,t = alpha + Σ_k beta_k · f_k,t + epsilon_t

Les betas sont estimés par OLS ridge-stabilisé sur fenêtre roulante décalée
d'un jour. Le ridge est indispensable ici : les facteurs sont corrélés entre
eux (secteur et marché notamment) et une fenêtre de 60 points sur 5 facteurs
donne un X'X vite mal conditionné. Puis :
    residu_t = r_asset,t - (alpha + Σ_k beta_k · f_k,t)

standardisé par sa vol EWMA → z_residual : sigmas de choc IDIOSYNCRATIQUE
(earnings, downgrade, scandale, fat finger...).

On produit aussi z_explained — la partie EXPLIQUÉE, standardisée par sa
propre vol : un jour où |z_explained| est extrême mais z_residual calme est
un choc SYSTÉMATIQUE (marché, secteur, style) que l'actif a simplement suivi
via ses betas. dominant_factor nomme le facteur qui contribue le plus au
mouvement expliqué du jour.

En pratique avec des ETF (voir api.py) :
    market   = SPY
    sector   = ETF sectoriel − SPY   (XLK pour la tech, XLF finance...)
    size     = IWM − SPY
    momentum = MTUM − SPY
    value    = IVE − IVW  (value moins growth)
"""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..config import FactorConfig
from ..features import ewma_volatility


def rolling_multifactor(
    factors: pd.DataFrame,
    asset_ret: pd.Series,
    window: int,
    ridge: float,
) -> pd.DataFrame:
    """Alpha et betas OLS roulants multi-facteurs, décalés d'un jour (causal).

    Résout par fenêtre : (X'X avec diagonale gonflée de `ridge`) · b = X'y,
    en batch numpy sur toutes les fenêtres à la fois. L'inflation relative
    de la diagonale (plutôt qu'un lambda absolu) rend la régularisation
    insensible à l'échelle très différente de l'intercept et des facteurs.
    """
    idx = asset_ret.index
    cols = ["alpha"] + [f"beta_{c}" for c in factors.columns]
    out = pd.DataFrame(np.nan, index=idx, columns=cols)

    T = len(idx)
    if T <= window:
        return out

    F = np.nan_to_num(factors.to_numpy(dtype=float))
    y = np.nan_to_num(asset_ret.to_numpy(dtype=float))
    X = np.column_stack([np.ones(T), F])          # (T, m) avec m = 1 + k
    m = X.shape[1]

    Xw = sliding_window_view(X, window, axis=0)   # (N, m, window)
    yw = sliding_window_view(y, window)           # (N, window)
    G = Xw @ Xw.transpose(0, 2, 1)                # X'X par fenêtre : (N, m, m)
    b = np.einsum("nmw,nw->nm", Xw, yw)           # X'y par fenêtre : (N, m)

    d = np.arange(m)
    G[:, d, d] *= 1.0 + ridge
    G[:, d, d] += 1e-12                           # facteur constant/nul dans la fenêtre

    coef = np.linalg.solve(G, b[..., None])[..., 0]

    # La fenêtre [t-window, t-1] sert au jour t : décalage causal d'un jour.
    out.iloc[window:] = coef[:-1]
    return out


def residual_signal(
    asset_ret: pd.Series,
    factors: pd.DataFrame,
    cfg: FactorConfig,
    ewma_lambda: float = 0.94,
) -> pd.DataFrame:
    """Décompose le rendement en partie expliquée par les facteurs et résidu.

    Colonnes retournées :
      beta_<facteur>  : expositions roulantes
      residual        : rendement inexpliqué du jour
      z_residual      : résidu / sa vol EWMA — LE signal d'anomalie idio
      z_explained     : partie expliquée / sa vol EWMA — détecte les chocs
                        systématiques (l'actif a juste suivi ses betas)
      dominant_factor : facteur contribuant le plus au mouvement expliqué
    """
    coefs = rolling_multifactor(factors, asset_ret, cfg.beta_window, cfg.ridge)
    beta_cols = [f"beta_{c}" for c in factors.columns]

    contrib = coefs[beta_cols].to_numpy() * factors.to_numpy(dtype=float)  # (T, k)
    explained = pd.Series(
        coefs["alpha"].to_numpy() + contrib.sum(axis=1), index=asset_ret.index
    )
    residual = asset_ret - explained

    res_vol = ewma_volatility(residual, ewma_lambda)
    z_residual = residual / res_vol.replace(0, np.nan)
    exp_vol = ewma_volatility(explained, ewma_lambda)
    z_explained = explained / exp_vol.replace(0, np.nan)

    abs_contrib = np.abs(contrib)
    dominant = pd.Series(pd.NA, index=asset_ret.index, dtype="object")
    valid = ~np.isnan(abs_contrib).all(axis=1)
    if valid.any():
        dominant[valid] = factors.columns.to_numpy()[
            np.nanargmax(abs_contrib[valid], axis=1)
        ]

    out = coefs[beta_cols].copy()
    out["residual"] = residual
    out["z_residual"] = z_residual
    out["z_explained"] = z_explained
    out["dominant_factor"] = dominant
    return out
