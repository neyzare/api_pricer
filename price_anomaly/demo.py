"""Démo complète : simulation → pipeline → évaluation.

Fait tourner le pipeline deux fois — modèle à 1 facteur (marché seul) puis
modèle multi-facteurs (marché + secteur + size + momentum + value) — pour
montrer ce que le multi-facteurs apporte : le krach SECTORIEL est invisible
pour le mono-facteur (le marché n'a pas bougé → gros résidu → fausse alerte)
mais correctement classé systématique par le multi-facteurs.

    python demo.py
"""

import pandas as pd

from price_anomaly import AnomalyPipeline, DetectorConfig
from price_anomaly.simulate import make_market
from price_anomaly.evaluate import evaluate


def main() -> None:
    market = make_market(n=500, seed=7)

    print("=" * 78)
    print("PIPELINE DE DÉTECTION D'ANOMALIES — démo sur marché simulé (500 jours)")
    print("=" * 78)
    print("\nAnomalies injectées (vérité terrain) :")
    for a in market.anomalies:
        date = market.asset.index[a.day].date()
        tag = "idiosyncratique → à détecter" if a.is_idiosyncratic else "systématique → à IGNORER (piège)"
        print(f"  jour {a.day} ({date}) : {a.kind:<13} [{tag}]")

    pipeline = AnomalyPipeline(DetectorConfig())

    # --- Modèle multi-facteurs : marché + secteur + styles
    result = pipeline.run(
        market.asset,
        benchmark_close=market.benchmark["close"],
        factor_returns=market.factors,
    )

    print("\n" + "-" * 78)
    print("RAPPORT D'ANOMALIES (modèle multi-facteurs)")
    print("-" * 78)
    report = pipeline.report(result)
    with pd.option_context("display.width", 200, "display.max_colwidth", 95):
        print(report.round(3).to_string())

    print("\n" + "-" * 78)
    print("ÉVALUATION CONTRE LA VÉRITÉ TERRAIN")
    print("-" * 78)
    ev = evaluate(result, market)
    print(ev.summary())

    # --- Comparaison : modèle à 1 facteur (marché seul), l'ancienne version
    print("\n" + "-" * 78)
    print("COMPARAISON — modèle à 1 facteur (marché seul, sans secteur/styles)")
    print("-" * 78)
    result_mono = pipeline.run(market.asset, benchmark_close=market.benchmark["close"])
    ev_mono = evaluate(result_mono, market)
    print(ev_mono.summary())
    if "sector_crash" in ev_mono.traps_triggered and "sector_crash" not in ev.traps_triggered:
        print(
            "\n→ Le mono-facteur attribue le krach SECTORIEL au titre (fausse alerte) ;"
            "\n  le multi-facteurs l'explique par le beta sectoriel et le classe systématique."
        )

    # Répartition des régimes détectés
    print("\nRépartition des régimes de volatilité :")
    print(result["regime"].value_counts().to_string())


if __name__ == "__main__":
    main()
