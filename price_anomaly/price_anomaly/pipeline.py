"""Pipeline d'orchestration : features → détecteurs → régime → scoring.

Point d'entrée unique du package :

    from price_anomaly import AnomalyPipeline, DetectorConfig

    pipeline = AnomalyPipeline(DetectorConfig())
    result = pipeline.run(ohlcv_df, benchmark_close=spy_close, factor_returns=factors)
    report = pipeline.report(result)
"""

import pandas as pd

from .config import DetectorConfig
from .features import build_features, log_returns
from .detectors import statistical as stat
from .detectors.regime import classify_regimes, threshold_multiplier
from .detectors.factor import residual_signal
from .detectors.ml import isolation_forest_signal
from .scoring import combine, explain


class AnomalyPipeline:
    def __init__(self, config: DetectorConfig | None = None):
        self.config = config or DetectorConfig()

    def run(
        self,
        df: pd.DataFrame,
        benchmark_close: pd.Series | None = None,
        factor_returns: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Exécute le pipeline complet.

        df : OHLCV de l'actif (index datetime croissant).
        benchmark_close : série des closes du benchmark marché (SPY) —
            devient le facteur 'market'.
        factor_returns : rendements quotidiens de facteurs additionnels
            (colonnes = noms : sector, size, momentum, value...), typiquement
            des spreads d'ETF (XLK−SPY, IWM−SPY, IVE−IVW...).
            Sans aucun facteur, le détecteur factoriel est neutralisé
            (score 0) — le pipeline reste fonctionnel mais perd son meilleur
            filtre anti-faux-positifs les jours de mouvement de marché ou
            de rotation sectorielle.
        """
        cfg = self.config
        feat = build_features(df, cfg.statistical)

        # --- Régime de volatilité -> multiplicateur de seuils
        regime = classify_regimes(feat["ewma_vol"], cfg.regime)
        mult = threshold_multiplier(regime, cfg.regime)

        # --- Matrice de facteurs : marché (depuis le benchmark) + facteurs fournis
        factors = pd.DataFrame(index=feat.index)
        if benchmark_close is not None:
            factors["market"] = log_returns(benchmark_close.reindex(feat.index))
        if factor_returns is not None:
            for name in factor_returns.columns:
                factors[name] = factor_returns[name].reindex(feat.index)

        # --- Résidu multi-facteurs (si au moins un facteur)
        if len(factors.columns):
            fac = residual_signal(
                feat["ret"], factors, cfg.factor, cfg.statistical.ewma_lambda
            )
            feat = feat.join(fac)
        else:
            feat["z_residual"] = 0.0
            feat["z_explained"] = 0.0
            feat["dominant_factor"] = pd.NA

        # --- Signaux bruts
        signals = pd.DataFrame(
            {
                "zscore": stat.zscore_signal(feat),
                "bollinger": stat.bollinger_signal(feat, cfg.statistical),
                "volume": stat.volume_signal(feat),
                "gap": stat.gap_signal(feat),
                "range": stat.range_signal(feat),
                "residual": feat["z_residual"].fillna(0),
                "ml": isolation_forest_signal(feat, cfg.ml),
            },
            index=feat.index,
        )

        # --- Scoring composite adaptatif
        scores = combine(signals, mult, cfg.statistical, cfg.factor, cfg.scoring)

        # --- Burn-in : les statistiques roulantes (vol EWMA, beta, MAD) ne
        # sont pas fiables tant que leurs fenêtres ne sont pas remplies.
        # Sans ce masque, les premiers jours produisent des z-scores absurdes
        # (ex. -260σ au jour 2) — faux positifs garantis.
        burn_in = max(2 * cfg.statistical.window, cfg.factor.beta_window + cfg.statistical.window)
        scores.iloc[:burn_in, scores.columns.get_loc("is_anomaly")] = False

        # --- Classification systématique vs idiosyncratique.
        # Un krach de MARCHÉ ou de SECTEUR déclenche légitimement les signaux
        # de prix de l'actif (z-score, range, volume) : c'est bien une journée
        # anormale. Mais si le résidu factoriel reste calme alors que la
        # partie EXPLIQUÉE du rendement est extrême, le choc est SYSTÉMATIQUE :
        # l'actif n'a fait que suivre ses betas (marché, secteur, style...).
        # On tague au lieu de supprimer — l'utilisateur veut savoir qu'il y a
        # eu un krach, mais pas l'attribuer au titre.
        if len(factors.columns):
            systematic = (
                scores["is_anomaly"]
                & (feat["z_explained"].abs() >= cfg.factor.systematic_zscore)
                & (feat["z_residual"].abs() < cfg.factor.residual_zscore_threshold)
            )
        else:
            systematic = pd.Series(False, index=feat.index)

        scores["anomaly_type"] = pd.Series(pd.NA, index=feat.index, dtype="object")
        scores.loc[scores["is_anomaly"], "anomaly_type"] = "idiosyncratic"
        scores.loc[systematic, "anomaly_type"] = "systematic"

        scores["explanation"] = explain(signals, scores, regime)
        # Nommer le facteur responsable des chocs systématiques
        sys_idx = scores.index[systematic & feat["dominant_factor"].notna()]
        scores.loc[sys_idx, "explanation"] = (
            scores.loc[sys_idx, "explanation"]
            + " — mouvement expliqué par le facteur '"
            + feat.loc[sys_idx, "dominant_factor"].astype(str)
            + "'"
        )

        result = feat.join(signals.add_prefix("raw_")).join(scores)
        result["regime"] = regime
        return result

    @staticmethod
    def report(result: pd.DataFrame) -> pd.DataFrame:
        """Anomalies uniquement, triées par sévérité décroissante."""
        cols = [
            "close",
            "regime",
            "anomaly_type",
            "composite_score",
            "severity",
            "explanation",
        ]
        anomalies = result.loc[result["is_anomaly"], cols]
        return anomalies.sort_values("composite_score", ascending=False)
