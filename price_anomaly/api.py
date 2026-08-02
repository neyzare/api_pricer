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
import logging
import os
import time
from datetime import date, timedelta
from typing import Protocol

import pandas as pd
import yfinance as yf
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import numpy as np

import security
from price_anomaly import AnomalyPipeline, DetectorConfig
from price_anomaly.features import log_returns
from price_anomaly.indicators import compute_indicators, indicator_history
from price_anomaly.simulate import make_market, _ohlcv_from_close

logger = logging.getLogger("price_anomaly.api")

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


class CandleCache:
    """Cache mémoire à TTL des bougies téléchargées.

    Deux rôles. Fonctionnel : les cours journaliers ne bougent qu'une fois
    par séance, retélécharger SPY à chaque requête n'apporte rien. Sécurité :
    sans cache, une seule requête `styles=true&sector=XLK` déclenche sept
    appels sortants — une amplification 7× que n'importe qui peut boucler
    jusqu'à faire bannir l'IP du serveur par Yahoo.
    """

    def __init__(self, ttl_seconds: int = 900, max_entries: int = 512):
        self._ttl = ttl_seconds
        self._max = max_entries
        self._store: dict[tuple[str, int], tuple[float, pd.DataFrame]] = {}
        self._lock = asyncio.Lock()

    async def get(self, key: tuple[str, int]) -> pd.DataFrame | None:
        async with self._lock:
            entry = self._store.get(key)
            if entry and time.monotonic() - entry[0] < self._ttl:
                return entry[1]
            self._store.pop(key, None)
            return None

    async def put(self, key: tuple[str, int], df: pd.DataFrame) -> None:
        async with self._lock:
            # Borne dure : le cache est indexé par (symbole, days) et un
            # client peut faire varier les deux à volonté. Sans plafond,
            # c'est une fuite mémoire pilotable de l'extérieur.
            if len(self._store) >= self._max:
                oldest = min(self._store, key=lambda k: self._store[k][0])
                self._store.pop(oldest, None)
            self._store[key] = (time.monotonic(), df)


_candle_cache = CandleCache()


class YFinanceProvider:
    """Provider réel : bougies journalières via yfinance (Yahoo Finance).

    Pas de clé API requise. yfinance est synchrone (requests), donc l'appel
    bloquant est déporté dans un thread pour ne pas figer la boucle asyncio.
    On demande `days` jours calendaires en amont — Yahoo ne renvoie que les
    jours de bourse, ce qui laisse ~252 séances pour 365 jours calendaires.

    L'appel est borné par un timeout : `asyncio.to_thread` puise dans un
    pool de taille limitée, et un upstream qui ne répond jamais finit par
    épuiser ce pool — l'API entière cesse alors de répondre.
    """

    async def get_candles(self, symbol: str, days: int) -> pd.DataFrame:
        symbol = security.validate_symbol(symbol)
        key = (symbol, days)

        cached = await _candle_cache.get(key)
        if cached is not None:
            return cached

        try:
            df = await asyncio.wait_for(
                asyncio.to_thread(self._fetch, symbol, days),
                timeout=security.UPSTREAM_TIMEOUT,
            )
        except TimeoutError:
            logger.warning("timeout yfinance symbol=%s days=%s", symbol, days)
            raise HTTPException(504, "Le fournisseur de données n'a pas répondu à temps.")

        await _candle_cache.put(key, df)
        return df

    @staticmethod
    def _fetch(symbol: str, days: int) -> pd.DataFrame:
        start = date.today() - timedelta(days=days)
        try:
            raw = yf.Ticker(symbol).history(
                start=start.isoformat(),
                interval="1d",
                auto_adjust=True,
            )
        except HTTPException:
            raise
        except Exception as exc:  # réseau, symbole malformé...
            # Le détail de l'exception (chemins, versions, réponse upstream)
            # reste dans les logs et ne part jamais au client.
            logger.warning("échec yfinance symbol=%s : %s", symbol, exc, exc_info=True)
            raise HTTPException(502, "Le fournisseur de données est indisponible.")

        if raw.empty:
            raise HTTPException(404, "Aucune donnée disponible pour ce symbole.")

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
        # Même validation qu'en prod : le mode simulé sert aussi de banc de
        # test, il ne doit pas accepter ce que la prod refuse.
        symbol = security.validate_symbol(symbol)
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
    # La documentation interactive décrit toute la surface d'attaque et n'a
    # rien à faire sur une API publique : ouverte en dev, fermée en prod.
    docs_url=None if security.IS_PRODUCTION else "/docs",
    redoc_url=None,
    openapi_url=None if security.IS_PRODUCTION else "/openapi.json",
)

# CORS : autorise le front FinanTrack (autre origine) à appeler l'API depuis
# le navigateur. Origines validées par `security.resolve_cors_origins` — le
# joker et les origines non HTTPS sont refusés en production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=security.resolve_cors_origins(),
    allow_methods=["GET"],
    allow_headers=["X-API-Key", "Content-Type"],
    max_age=600,
)

app.add_middleware(GZipMiddleware, minimum_size=1024)

# Sémaphore global : le pipeline est lourd (jusqu'à ~10 s de CPU pour
# days=1500). Sans plafond de concurrence, quelques requêtes simultanées
# saturent toutes les cœurs de la machine et le service ne répond plus.
# On préfère faire patienter que s'effondrer.
_compute_slots = asyncio.Semaphore(security.MAX_CONCURRENT_JOBS)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    """En-têtes de durcissement sur toutes les réponses.

    L'API ne sert que du JSON, mais un navigateur qui reçoit une réponse
    d'erreur peut tenter de la sniffer ; ces en-têtes ferment cette porte
    et empêchent l'encadrement de l'API dans une iframe tierce.
    """
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    if security.IS_PRODUCTION:
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Filet de sécurité : aucune trace ne doit fuiter vers le client.

    Sans ce handler, une exception inattendue dans le pipeline (données
    upstream malformées, par exemple) remonte avec sa stack trace selon la
    configuration du serveur — chemins de fichiers et versions inclus.
    """
    logger.exception("erreur non gérée sur %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Erreur interne."})


def get_provider() -> tuple[CandleProvider, str]:
    if os.environ.get("PRICE_ANOMALY_SIMULATED"):
        return SimulatedProvider(), "simulated"
    return YFinanceProvider(), "yfinance"


@app.get("/health")
async def health():
    """Sonde de vivacité. Volontairement non authentifiée (les orchestrateurs
    n'ont pas de clé) et volontairement muette : elle ne révèle ni la source
    de données, ni la version, ni la configuration."""
    return {"status": "ok"}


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


@app.get(
    "/stocks/{symbol}/anomalies",
    response_model=AnomalyResponse,
    dependencies=[Depends(security.require_api_key), Depends(security.enforce_rate_limit)],
)
async def get_anomalies(
    symbol: str,
    benchmark: str | None = Query("SPY", description="Benchmark marché → facteur 'market' (None pour désactiver)"),
    sector: str | None = Query(None, description="ETF sectoriel (XLK, XLF...) → facteur 'sector'"),
    styles: bool = Query(False, description="Ajouter les facteurs de style size/momentum/value (proxys ETF)"),
    days: int = Query(365, ge=120, le=1500),
    threshold: float = Query(0.45, gt=0, le=1, description="Seuil du score composite"),
):
    # Validation avant tout appel sortant : ces trois chaînes finissent dans
    # le chemin d'une URL construite par yfinance sans échappement.
    symbol = security.validate_symbol(symbol)
    if benchmark:
        benchmark = security.validate_symbol(benchmark, "benchmark")
    if sector:
        sector = security.validate_symbol(sector, "sector")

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

    # `pipeline.run` est du calcul NumPy/scikit-learn purement synchrone et
    # long : l'exécuter dans la coroutine bloquerait la boucle d'événements
    # et donc TOUTES les requêtes en cours, /health compris. On le déporte
    # dans un thread, sous sémaphore pour borner la charge CPU totale.
    async with _compute_slots:
        result = await asyncio.to_thread(
            pipeline.run, df, benchmark_close=bench_close, factor_returns=factor_returns
        )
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


@app.get(
    "/stocks/{symbol}/indicators",
    response_model=IndicatorsResponse,
    dependencies=[Depends(security.require_api_key), Depends(security.enforce_rate_limit)],
)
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
    symbol = security.validate_symbol(symbol)
    provider, source = get_provider()

    df = await provider.get_candles(symbol, days)
    if len(df) < 30:
        raise HTTPException(422, f"Historique insuffisant ({len(df)} jours, minimum 30)")

    # Bien plus léger que le pipeline complet, mais `pivot_levels` reste une
    # boucle Python sur toutes les séances : hors boucle d'événements aussi.
    data = await asyncio.to_thread(compute_indicators, df)

    return IndicatorsResponse(
        symbol=symbol.upper(),
        period_days=days,
        data_source=source,
        n_observations=len(df),
        history=indicator_history(df, history_points) if history else None,
        **data,
    )
