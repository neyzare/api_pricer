"""API FastAPI exposant le détecteur — source de données yfinance.

Lancement :
    uvicorn api:app --reload
    export PRICE_ANOMALY_SIMULATED=1   # optionnel : force le mode simulé (dev/tests)

Endpoints :
    GET /stocks/{symbol}/anomalies?benchmark=SPY&sector=XLK&styles=true&days=365&threshold=0.45
    GET /stocks/{symbol}/indicators?days=365&history=true
    GET /health

Facteurs : le benchmark fournit le facteur 'market'. En option, `sector`
(ETF sectoriel : XLK tech, XLF finance...) ajoute le facteur secteur, et
`styles=true` ajoute size/momentum/value construits en spreads d'ETF
(IWM−SPY, MTUM−SPY, IVE−IVW) — l'approximation desk classique des facteurs
académiques SMB/WML/HML avec des instruments réellement traitables.

Architecture : le pattern Provider (équivalent de ton Adapter côté
FinanTrack) isole la source de données. YFinanceProvider pour la prod,
SimulatedProvider pour le dev/les tests — le pipeline ne voit qu'un
DataFrame OHLCV et ne sait pas d'où il vient.
"""

import asyncio
import os
from datetime import date, timedelta
from typing import Protocol

import pandas as pd
import yfinance as yf
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import numpy as np

from price_anomaly import AnomalyPipeline, DetectorConfig
from price_anomaly.features import log_returns
from price_anomaly.indicators import compute_indicators, indicator_history
from price_anomaly.simulate import make_market, _ohlcv_from_close

# Proxys ETF des facteurs de style : spreads liquides et traitables
STYLE_PROXIES = {
    "size": ("IWM", None),       # small caps − marché
    "momentum": ("MTUM", None),  # momentum − marché
    "value": ("IVE", "IVW"),     # value − growth (spread de deux ETF)
}


# ---------------------------------------------------------------------------
# Providers de données (pattern Adapter)
# ---------------------------------------------------------------------------

class CandleProvider(Protocol):
    async def get_candles(self, symbol: str, days: int) -> pd.DataFrame: ...


class YFinanceProvider:
    """Provider réel : bougies journalières via yfinance (Yahoo Finance).

    Pas de clé API requise. yfinance est synchrone (requests), donc l'appel
    bloquant est déporté dans un thread pour ne pas figer la boucle asyncio.
    On demande `days` jours calendaires en amont — Yahoo ne renvoie que les
    jours de bourse, ce qui laisse ~252 séances pour 365 jours calendaires.
    """

    async def get_candles(self, symbol: str, days: int) -> pd.DataFrame:
        return await asyncio.to_thread(self._fetch, symbol.upper(), days)

    @staticmethod
    def _fetch(symbol: str, days: int) -> pd.DataFrame:
        start = date.today() - timedelta(days=days)
        try:
            raw = yf.Ticker(symbol).history(
                start=start.isoformat(),
                interval="1d",
                auto_adjust=True,
            )
        except Exception as exc:  # réseau, symbole malformé...
            raise HTTPException(502, f"Erreur yfinance pour {symbol} : {exc}")

        if raw.empty:
            raise HTTPException(404, f"Pas de données pour {symbol}")

        df = pd.DataFrame(
            {
                "open": raw["Open"],
                "high": raw["High"],
                "low": raw["Low"],
                "close": raw["Close"],
                "volume": raw["Volume"],
            }
        )
        # Yahoo indexe en tz-aware ; on repasse en naïf pour rester homogène
        # avec le provider simulé et le reste du pipeline.
        df.index = pd.to_datetime(df.index).tz_localize(None)
        return df.sort_index()


class SimulatedProvider:
    """Provider de dev : marché simulé déterministe.

    Sert aussi des pseudo-ETF factoriels pour que les query params de prod
    fonctionnent tels quels en mode simulé : SPY → benchmark, XL* → ETF
    sectoriel synthétique, IWM/MTUM/IVE/IVW → proxys de style reconstruits
    depuis les facteurs simulés (close = exp(cumsum(marché + spread)))."""

    def __init__(self):
        self._cache: dict[str, pd.DataFrame] = {}

    def _synthetic_etf(self, symbol: str, days: int) -> pd.DataFrame | None:
        factors = self._cache["_FACTORS"]
        mkt_ret = log_returns(self._cache["_BENCH"]["close"]).fillna(0)
        if symbol.startswith("XL"):
            ret = mkt_ret + factors["sector"]
        elif symbol == "IWM":
            ret = mkt_ret + factors["size"]
        elif symbol == "MTUM":
            ret = mkt_ret + factors["momentum"]
        elif symbol == "IVE":
            ret = mkt_ret + 0.5 * factors["value"]
        elif symbol == "IVW":
            ret = mkt_ret - 0.5 * factors["value"]
        else:
            return None
        close = 100 * np.exp(np.cumsum(ret.to_numpy()))
        rng = np.random.default_rng(abs(hash(symbol)) % 2**32)
        return _ohlcv_from_close(close, rng).set_axis(factors.index).tail(days)

    async def get_candles(self, symbol: str, days: int) -> pd.DataFrame:
        if not self._cache:
            # n >= 500 : les anomalies injectées vont jusqu'au jour 450
            market = make_market(n=max(days, 500), seed=7)
            self._cache["_ASSET"] = market.asset
            self._cache["_BENCH"] = market.benchmark
            self._cache["_FACTORS"] = market.factors
        symbol = symbol.upper()
        if symbol in ("SPY", "_BENCH"):
            return self._cache["_BENCH"].tail(days)
        etf = self._synthetic_etf(symbol, days)
        if etf is not None:
            return etf
        return self._cache["_ASSET"].tail(days)


# ---------------------------------------------------------------------------
# Modèles de réponse (contrat d'API explicite)
# ---------------------------------------------------------------------------

class AnomalyOut(BaseModel):
    date: date
    close: float
    regime: str
    anomaly_type: str
    composite_score: float
    severity: str
    explanation: str


class AnomalyResponse(BaseModel):
    symbol: str
    benchmark: str | None
    factors: list[str]
    period_days: int
    data_source: str
    n_observations: int
    n_anomalies: int
    anomalies: list[AnomalyOut]


class RSIOut(BaseModel):
    period: int
    value: float | None
    signal: str  # overbought | oversold | neutral | unknown


class MACDOut(BaseModel):
    fast: int
    slow: int
    signal_period: int
    macd: float | None
    signal: float | None
    histogram: float | None
    state: str  # bullish_crossover | bearish_crossover | bullish | bearish


class SMAOut(BaseModel):
    sma20: float | None
    sma50: float | None
    sma200: float | None
    trend: str  # uptrend | downtrend | mixed | unknown


class ATROut(BaseModel):
    period: int
    value: float | None
    pct_of_price: float | None


class LevelOut(BaseModel):
    price: float
    touches: int
    distance_pct: float


class LevelsOut(BaseModel):
    supports: list[LevelOut]
    resistances: list[LevelOut]


class IndicatorsResponse(BaseModel):
    symbol: str
    period_days: int
    data_source: str
    n_observations: int
    as_of: date
    close: float
    change_pct_1d: float | None
    change_pct_21d: float | None
    rsi: RSIOut
    macd: MACDOut
    sma: SMAOut
    atr: ATROut
    levels: LevelsOut
    # Séries alignées pour les sparklines — absentes si history=false
    history: list[dict] | None = None


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Price Anomaly API",
    description="Détection d'anomalies de prix multi-signaux (stat + régime + multi-facteurs + ML)",
    version="1.0.0",
)

# CORS : autorise le front FinanTrack (autre origine) à appeler l'API depuis
# le navigateur. Origines configurables via CORS_ORIGINS (séparées par des
# virgules) ; par défaut les serveurs de dev locaux courants.
_default_origins = "http://localhost:5173,http://localhost:3000"
cors_origins = [
    o.strip()
    for o in os.environ.get("CORS_ORIGINS", _default_origins).split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_methods=["GET"],
    allow_headers=["*"],
)


def get_provider() -> tuple[CandleProvider, str]:
    if os.environ.get("PRICE_ANOMALY_SIMULATED"):
        return SimulatedProvider(), "simulated"
    return YFinanceProvider(), "yfinance"


@app.get("/health")
async def health():
    _, source = get_provider()
    return {"status": "ok", "data_source": source}


async def build_factor_returns(
    provider: CandleProvider,
    bench_close: pd.Series,
    sector: str | None,
    styles: bool,
    days: int,
) -> pd.DataFrame | None:
    """Construit la matrice de facteurs (hors marché) en spreads d'ETF.

    Chaque facteur est un rendement long-short : ETF sectoriel − marché,
    small caps − marché, momentum − marché, value − growth. Le facteur
    'market' lui-même est géré par le pipeline via benchmark_close.
    """
    mkt_ret = log_returns(bench_close)
    factors: dict[str, pd.Series] = {}

    if sector:
        sec_df = await provider.get_candles(sector, days)
        factors["sector"] = log_returns(sec_df["close"]) - mkt_ret

    if styles:
        for name, (long_etf, short_etf) in STYLE_PROXIES.items():
            long_df = await provider.get_candles(long_etf, days)
            long_ret = log_returns(long_df["close"])
            if short_etf:
                short_df = await provider.get_candles(short_etf, days)
                factors[name] = long_ret - log_returns(short_df["close"])
            else:
                factors[name] = long_ret - mkt_ret

    return pd.DataFrame(factors) if factors else None


@app.get("/stocks/{symbol}/anomalies", response_model=AnomalyResponse)
async def get_anomalies(
    symbol: str,
    benchmark: str | None = Query("SPY", description="Benchmark marché → facteur 'market' (None pour désactiver)"),
    sector: str | None = Query(None, description="ETF sectoriel (XLK, XLF...) → facteur 'sector'"),
    styles: bool = Query(False, description="Ajouter les facteurs de style size/momentum/value (proxys ETF)"),
    days: int = Query(365, ge=120, le=1500),
    threshold: float = Query(0.45, gt=0, le=1, description="Seuil du score composite"),
):
    provider, source = get_provider()

    df = await provider.get_candles(symbol, days)
    if len(df) < 120:
        raise HTTPException(422, f"Historique insuffisant ({len(df)} jours, minimum 120)")

    bench_close = None
    factor_returns = None
    if benchmark:
        bench_df = await provider.get_candles(benchmark, days)
        bench_close = bench_df["close"]
        factor_returns = await build_factor_returns(
            provider, bench_close, sector, styles, days
        )

    config = DetectorConfig()
    config.scoring.composite_threshold = threshold

    pipeline = AnomalyPipeline(config)
    result = pipeline.run(df, benchmark_close=bench_close, factor_returns=factor_returns)
    report = pipeline.report(result)

    anomalies = [
        AnomalyOut(
            date=idx.date(),
            close=round(row["close"], 2),
            regime=row["regime"],
            anomaly_type=row["anomaly_type"],
            composite_score=round(row["composite_score"], 3),
            severity=str(row["severity"]),
            explanation=row["explanation"],
        )
        for idx, row in report.iterrows()
    ]

    factor_names = (["market"] if benchmark else []) + (
        list(factor_returns.columns) if factor_returns is not None else []
    )

    return AnomalyResponse(
        symbol=symbol.upper(),
        benchmark=benchmark,
        factors=factor_names,
        period_days=days,
        data_source=source,
        n_observations=len(df),
        n_anomalies=len(anomalies),
        anomalies=anomalies,
    )


@app.get("/stocks/{symbol}/indicators", response_model=IndicatorsResponse)
async def get_indicators(
    symbol: str,
    days: int = Query(365, ge=60, le=1500),
    history: bool = Query(False, description="Joindre les séries pour les sparklines"),
    history_points: int = Query(120, ge=20, le=750),
):
    """Indicateurs techniques descriptifs (RSI, MACD, SMA, ATR, niveaux).

    Endpoint volontairement autonome : pas de benchmark, pas de facteurs,
    un seul appel yfinance. C'est ce qui alimente les cartes d'indicateurs
    du front, là où /anomalies alimente la liste d'alertes.

    Note : la SMA 200 vaut `null` tant que l'historique est trop court —
    365 jours calendaires ≈ 251 séances, donc elle n'existe qu'à partir de
    la 200e. Demander `days=500` la rend disponible sur toute la période.
    """
    provider, source = get_provider()

    df = await provider.get_candles(symbol, days)
    if len(df) < 30:
        raise HTTPException(422, f"Historique insuffisant ({len(df)} jours, minimum 30)")

    data = compute_indicators(df)

    return IndicatorsResponse(
        symbol=symbol.upper(),
        period_days=days,
        data_source=source,
        n_observations=len(df),
        history=indicator_history(df, history_points) if history else None,
        **data,
    )
