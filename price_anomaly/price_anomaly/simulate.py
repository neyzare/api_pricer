"""Simulateur de marché réaliste pour valider le détecteur.

Modèle : l'actif suit un modèle MULTI-FACTEURS — marché (via beta), secteur
et facteurs de style (size, momentum, value, construits comme des spreads,
donc quasi market-neutral) — plus un bruit idiosyncratique, avec volatilité
stochastique du marché (clusters, comme un vrai marché). On injecte ensuite
des anomalies TYPÉES et DATÉES, ce qui permet de mesurer précision/rappel —
impossible sur données réelles où la 'vérité terrain' n'existe pas.

Anomalies injectées :
  - idio_crash   : crash spécifique à l'actif (aucun facteur ne bouge)
  - earnings_gap : gap d'ouverture + volume (annonce de résultats)
  - volume_only  : volume massif sans mouvement de prix (accumulation)
  - flash_range  : énorme range intraday mais close quasi inchangé
  - sector_crash : le SECTEUR chute (rotation) — l'actif suit son beta
                   sectoriel. PIÈGE : invisible pour un modèle à 1 facteur
                   (le marché n'a pas bougé), mais un modèle multi-facteurs
                   doit le classer systématique.
  - market_crash : le MARCHÉ entier chute — l'actif suit son beta.
                   PIÈGE VOLONTAIRE : un bon détecteur ne doit PAS le
                   flagger comme anomalie idiosyncratique (le résidu
                   factoriel reste normal).
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Expositions de l'actif aux facteurs (en plus du beta marché de 1.2).
# Les facteurs de style sont des spreads : vols faibles, signe libre.
FACTOR_BETAS = {"sector": 0.9, "size": 0.4, "momentum": 0.3, "value": -0.2}
FACTOR_VOLS = {"sector": 0.004, "size": 0.003, "momentum": 0.003, "value": 0.0025}


@dataclass
class InjectedAnomaly:
    day: int
    kind: str
    is_idiosyncratic: bool  # doit-elle être détectée par le pipeline ?


@dataclass
class SimulatedMarket:
    asset: pd.DataFrame
    benchmark: pd.DataFrame
    factors: pd.DataFrame  # rendements quotidiens : sector, size, momentum, value
    anomalies: list[InjectedAnomaly] = field(default_factory=list)


def _ohlcv_from_close(
    close: np.ndarray, rng: np.random.Generator, base_volume: float = 13.5
) -> pd.DataFrame:
    n = len(close)
    open_ = np.empty(n)
    open_[0] = close[0]
    open_[1:] = close[:-1] * (1 + rng.normal(0, 0.0015, size=n - 1))
    spread = np.abs(rng.normal(0, 0.005, size=n))
    high = np.maximum(open_, close) * (1 + spread)
    low = np.minimum(open_, close) * (1 - spread)
    volume = rng.lognormal(mean=base_volume, sigma=0.25, size=n)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}
    )


def make_market(n: int = 500, seed: int = 7) -> SimulatedMarket:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-07-01", periods=n, freq="B")

    # --- Volatilité stochastique du marché (clusters via AR(1) sur log-vol)
    log_vol = np.empty(n)
    log_vol[0] = np.log(0.009)
    for t in range(1, n):
        log_vol[t] = 0.98 * log_vol[t - 1] + 0.02 * np.log(0.009) + rng.normal(0, 0.06)
    market_vol = np.exp(log_vol)

    bench_ret = rng.normal(0.0003, 1.0, size=n) * market_vol

    # --- Facteurs de style/secteur : spreads market-neutral
    factor_ret = {
        name: rng.normal(0, vol, size=n) for name, vol in FACTOR_VOLS.items()
    }

    # --- Actif : beta 1.2 sur le marché + expositions factorielles + bruit idio
    beta = 1.2
    idio_vol = 0.008
    idio_ret = rng.normal(0, idio_vol, size=n)
    asset_ret = beta * bench_ret + idio_ret
    for name, b in FACTOR_BETAS.items():
        asset_ret = asset_ret + b * factor_ret[name]

    # --- Injection des anomalies (sur les RENDEMENTS, avant cumul)
    anomalies = [
        InjectedAnomaly(day=200, kind="idio_crash", is_idiosyncratic=True),
        InjectedAnomaly(day=280, kind="earnings_gap", is_idiosyncratic=True),
        InjectedAnomaly(day=320, kind="sector_crash", is_idiosyncratic=False),
        InjectedAnomaly(day=350, kind="volume_only", is_idiosyncratic=True),
        InjectedAnomaly(day=410, kind="flash_range", is_idiosyncratic=True),
        InjectedAnomaly(day=450, kind="market_crash", is_idiosyncratic=False),
    ]

    asset_ret[200] += -0.07          # crash idio : aucun facteur ne bouge
    asset_ret[280] += 0.055          # earnings : gap traité plus bas

    # krach SECTORIEL : le facteur secteur plonge, l'actif suit son beta
    # sectoriel — résidu multi-facteurs ~ 0, mais résidu mono-facteur énorme
    factor_ret["sector"][320] += -0.07
    asset_ret[320] += FACTOR_BETAS["sector"] * (-0.07)

    bench_ret[450] += -0.06          # krach de MARCHÉ
    asset_ret[450] += beta * (-0.06) # l'actif suit son beta — résidu ~ 0

    bench_close = 400 * np.exp(np.cumsum(bench_ret))
    asset_close = 100 * np.exp(np.cumsum(asset_ret))

    asset = _ohlcv_from_close(asset_close, rng).set_axis(dates)
    benchmark = _ohlcv_from_close(bench_close, rng, base_volume=15.0).set_axis(dates)
    factors = pd.DataFrame(factor_ret, index=dates)

    # --- Retouches OHLCV fines par type d'anomalie
    # earnings_gap : le mouvement passe par un gap d'ouverture + volume x5
    prev = asset.iloc[279]["close"]
    asset.iloc[280, asset.columns.get_loc("open")] = prev * 1.05
    asset.iloc[280, asset.columns.get_loc("high")] = max(
        asset.iloc[280]["high"], asset.iloc[280]["close"] * 1.005
    )
    asset.iloc[280, asset.columns.get_loc("volume")] *= 5

    # idio_crash : volume x6, low marqué
    asset.iloc[200, asset.columns.get_loc("volume")] *= 6
    asset.iloc[200, asset.columns.get_loc("low")] = asset.iloc[200]["close"] * 0.995

    # sector_crash : volume élevé (panique sectorielle, pas propre au titre)
    asset.iloc[320, asset.columns.get_loc("volume")] *= 3

    # volume_only : x8 sans toucher au prix
    asset.iloc[350, asset.columns.get_loc("volume")] *= 8

    # flash_range : low à -6% intraday, close quasi inchangé, volume x4
    day = 410
    asset.iloc[day, asset.columns.get_loc("low")] = asset.iloc[day]["close"] * 0.94
    asset.iloc[day, asset.columns.get_loc("volume")] *= 4

    # market_crash : volume élevé PARTOUT (c'est un jour de panique générale)
    asset.iloc[450, asset.columns.get_loc("volume")] *= 3
    benchmark.iloc[450, benchmark.columns.get_loc("volume")] *= 4

    return SimulatedMarket(
        asset=asset, benchmark=benchmark, factors=factors, anomalies=anomalies
    )
