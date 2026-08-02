"""Indicateurs d'analyse technique classiques (RSI, MACD, SMA, niveaux).

Complément volontairement simple du pipeline d'anomalies : ici pas de
détection, seulement des indicateurs descriptifs destinés à l'affichage
(cartes d'indicateurs, résumé d'analyse). Le pipeline répond « ce jour est
anormal et voici pourquoi » ; ce module répond « voici où en est le titre ».

Convention de causalité — différente du reste du package, et c'est
volontaire : un indicateur affiché au jour t utilise l'information jusqu'à
t inclus (RSI(14) au 23/07 intègre la séance du 23/07). C'est la définition
standard, et il n'y a pas de look-ahead puisqu'on ne s'en sert pas pour
juger rétrospectivement une observation. Seule exception documentée : les
pivots de support/résistance, confirmés avec `right` séances de retard —
voir `pivot_levels`.
"""

import numpy as np
import pandas as pd

from .features import true_range


def atr_current(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """ATR de Wilder *non décalé*.

    `features.atr` décale d'un jour parce qu'il sert de référence causale au
    range du jour à juger. Ici l'ATR est une valeur affichée, pas un
    comparateur : on veut celle qui intègre la dernière séance, comme
    l'affiche n'importe quel terminal.
    """
    return true_range(df).ewm(alpha=1 / window, adjust=False).mean()


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Relative Strength Index, lissage de Wilder.

    RSI = 100 - 100 / (1 + moyenne des hausses / moyenne des baisses).
    Wilder lisse par EMA d'alpha 1/window (et non par moyenne simple) :
    c'est la définition d'origine, celle que reproduisent TradingView et
    les terminaux — une moyenne simple donne des valeurs sensiblement
    différentes et déroute quiconque compare avec son broker.
    """
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)

    avg_gain = gain.ewm(alpha=1 / window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False).mean()

    # avg_loss == 0 (que des hausses) → RS infini → RSI 100 ; les deux à
    # zéro (prix parfaitement plat) → 50 par convention. On passe par NaN
    # plutôt que par une division par zéro, puis on force ces deux cas.
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out = out.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    return out.mask((avg_loss == 0) & (avg_gain == 0), 50.0)


def macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """MACD (12, 26, 9) : ligne, signal et histogramme.

    ligne   = EMA(fast) - EMA(slow)   → momentum de la tendance
    signal  = EMA(signal) de la ligne → référence lissée
    hist    = ligne - signal          → le croisement, ce qu'on regarde
    """
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    line = ema_fast - ema_slow
    sig = line.ewm(span=signal, adjust=False).mean()
    return pd.DataFrame({"macd": line, "signal": sig, "histogram": line - sig})


def moving_averages(
    close: pd.Series,
    windows: tuple[int, ...] = (20, 50, 200),
) -> pd.DataFrame:
    """Moyennes mobiles simples. Une fenêtre plus longue que l'historique
    disponible donne une colonne entièrement NaN — c'est le cas attendu
    pour la SMA 200 sur un an de données (251 séances, donc ~51 valeurs)."""
    return pd.DataFrame({f"sma{w}": close.rolling(w).mean() for w in windows})


def pivot_levels(
    df: pd.DataFrame,
    left: int = 5,
    right: int = 5,
    tolerance_pct: float = 1.0,
    min_touches: int = 1,
) -> pd.DataFrame:
    """Supports / résistances par pivots fractals agrégés en clusters.

    Un pivot haut est un `high` supérieur à tous ceux des `left` séances
    précédentes et des `right` suivantes (idem en miroir pour les bas).
    Les pivots isolés ne valent rien : ce qui fait un niveau, c'est qu'il
    ait été touché plusieurs fois. On regroupe donc les pivots distants de
    moins de `tolerance_pct` %, et le nombre de pivots du cluster devient
    le compteur de touches — la mesure de solidité du niveau.

    Latence assumée : un pivot n'est confirmé que `right` séances après
    coup, donc les `right` dernières bougies ne peuvent pas produire de
    niveau. C'est inhérent à la définition d'un pivot, pas un défaut de
    l'implémentation — un « niveau » détecté sur la bougie courante serait
    du look-ahead déguisé.

    Retourne un DataFrame [price, touches, kind] trié par prix croissant.
    """
    highs, lows = df["high"], df["low"]
    n = len(df)
    pivots: list[tuple[float, str]] = []

    for i in range(left, n - right):
        window = slice(i - left, i + right + 1)
        if highs.iloc[i] == highs.iloc[window].max():
            pivots.append((float(highs.iloc[i]), "resistance"))
        if lows.iloc[i] == lows.iloc[window].min():
            pivots.append((float(lows.iloc[i]), "support"))

    if not pivots:
        return pd.DataFrame(columns=["price", "touches", "kind"])

    # Clustering 1D par balayage : les prix triés sont regroupés tant que
    # le suivant reste dans la tolérance relative de la moyenne du cluster.
    pivots.sort(key=lambda p: p[0])
    clusters: list[list[tuple[float, str]]] = [[pivots[0]]]
    for price, kind in pivots[1:]:
        current = clusters[-1]
        centre = np.mean([p for p, _ in current])
        if abs(price - centre) / centre * 100 <= tolerance_pct:
            current.append((price, kind))
        else:
            clusters.append([(price, kind)])

    rows = []
    for cluster in clusters:
        if len(cluster) < min_touches:
            continue
        kinds = [k for _, k in cluster]
        rows.append(
            {
                "price": float(np.mean([p for p, _ in cluster])),
                "touches": len(cluster),
                # Un cluster peut mêler pivots hauts et bas (un ancien
                # support devenu résistance) : on garde le type majoritaire.
                "kind": max(set(kinds), key=kinds.count),
            }
        )

    return pd.DataFrame(rows).sort_values("price").reset_index(drop=True)


def nearest_levels(
    levels: pd.DataFrame,
    price: float,
    max_each: int = 3,
) -> tuple[list[dict], list[dict]]:
    """Sépare les niveaux en supports (sous le prix) et résistances
    (au-dessus), les trie par proximité et garde les `max_each` plus proches.

    Le `kind` du pivot est ignoré ici au profit de la position réelle vis-à-vis
    du prix courant : un ancien support enfoncé agit désormais en résistance,
    et c'est cette lecture-là qui intéresse l'utilisateur.
    """
    if levels.empty:
        return [], []

    def pack(row: pd.Series) -> dict:
        return {
            "price": round(float(row["price"]), 2),
            "touches": int(row["touches"]),
            "distance_pct": round((float(row["price"]) - price) / price * 100, 2),
        }

    below = levels[levels["price"] < price].sort_values("price", ascending=False)
    above = levels[levels["price"] > price].sort_values("price")

    supports = [pack(r) for _, r in below.head(max_each).iterrows()]
    resistances = [pack(r) for _, r in above.head(max_each).iterrows()]
    return supports, resistances


# ---------------------------------------------------------------------------
# Lectures qualitatives — ce qui transforme un nombre en information
# ---------------------------------------------------------------------------

def rsi_signal(value: float) -> str:
    if value >= 70:
        return "overbought"
    if value <= 30:
        return "oversold"
    return "neutral"


def macd_signal(hist: float, prev_hist: float) -> str:
    """Le croisement compte plus que le niveau : un histogramme qui change
    de signe est un signal, un histogramme durablement positif est un état."""
    if prev_hist <= 0 < hist:
        return "bullish_crossover"
    if prev_hist >= 0 > hist:
        return "bearish_crossover"
    return "bullish" if hist > 0 else "bearish"


def trend_from_smas(price: float, smas: dict[str, float | None]) -> str:
    """Tendance par empilement des moyennes mobiles.

    Configuration haussière classique : prix > SMA20 > SMA50 > SMA200.
    On ne se prononce que sur les moyennes réellement disponibles (la SMA
    200 manque sur un historique d'un an) et on exige l'alignement complet ;
    tout le reste est 'mixed', ce qui est honnête plutôt que décoratif.
    """
    available = [v for v in (smas.get("sma20"), smas.get("sma50"), smas.get("sma200")) if v is not None]
    if not available:
        return "unknown"
    chain = [price] + available
    if all(a > b for a, b in zip(chain, chain[1:])):
        return "uptrend"
    if all(a < b for a, b in zip(chain, chain[1:])):
        return "downtrend"
    return "mixed"


def compute_indicators(df: pd.DataFrame) -> dict:
    """Assemble tous les indicateurs pour la dernière séance disponible.

    Retourne un dict brut (types Python natifs, NaN → None) directement
    sérialisable par l'API.
    """
    close = df["close"]
    last_close = float(close.iloc[-1])

    def clean(x) -> float | None:
        """NaN → None : un indicateur non calculable (SMA200 sur un an)
        doit être absent côté client, pas affiché comme une valeur."""
        return None if x is None or pd.isna(x) else round(float(x), 4)

    rsi_series = rsi(close)
    macd_df = macd(close)
    sma_df = moving_averages(close)
    atr_series = atr_current(df, window=14)

    rsi_last = clean(rsi_series.iloc[-1])
    hist_last = float(macd_df["histogram"].iloc[-1])
    hist_prev = float(macd_df["histogram"].iloc[-2]) if len(macd_df) > 1 else hist_last

    smas = {col: clean(sma_df[col].iloc[-1]) for col in sma_df.columns}

    levels = pivot_levels(df)
    supports, resistances = nearest_levels(levels, last_close)

    # Variation sur 1 séance et sur 1 mois glissant (~21 séances), pour le
    # bandeau de résumé côté front.
    def pct_change(periods: int) -> float | None:
        if len(close) <= periods:
            return None
        return round((last_close / float(close.iloc[-1 - periods]) - 1) * 100, 2)

    return {
        "as_of": df.index[-1].date(),
        "close": round(last_close, 2),
        "change_pct_1d": pct_change(1),
        "change_pct_21d": pct_change(21),
        "rsi": {
            "period": 14,
            "value": rsi_last,
            "signal": rsi_signal(rsi_last) if rsi_last is not None else "unknown",
        },
        "macd": {
            "fast": 12,
            "slow": 26,
            "signal_period": 9,
            "macd": clean(macd_df["macd"].iloc[-1]),
            "signal": clean(macd_df["signal"].iloc[-1]),
            "histogram": clean(hist_last),
            "state": macd_signal(hist_last, hist_prev),
        },
        "sma": {
            **smas,
            "trend": trend_from_smas(last_close, smas),
        },
        "atr": {
            "period": 14,
            "value": clean(atr_series.iloc[-1]),
            # ATR en % du prix : comparable entre titres, contrairement à
            # l'ATR brut qui dépend du niveau de cotation.
            "pct_of_price": clean(float(atr_series.iloc[-1]) / last_close * 100)
            if not pd.isna(atr_series.iloc[-1])
            else None,
        },
        "levels": {"supports": supports, "resistances": resistances},
    }


def indicator_history(df: pd.DataFrame, points: int = 120) -> list[dict]:
    """Séries alignées des `points` dernières séances, pour les sparklines.

    Une seule liste d'objets (et non plusieurs séries parallèles) : le front
    ne peut pas se désynchroniser sur les dates.
    """
    close = df["close"]
    rsi_series = rsi(close)
    macd_df = macd(close)
    sma_df = moving_averages(close)

    frame = pd.concat([close.rename("close"), rsi_series.rename("rsi"), macd_df, sma_df], axis=1)
    frame = frame.tail(points)

    return [
        {
            "date": idx.date().isoformat(),
            **{
                col: (None if pd.isna(row[col]) else round(float(row[col]), 4))
                for col in frame.columns
            },
        }
        for idx, row in frame.iterrows()
    ]
