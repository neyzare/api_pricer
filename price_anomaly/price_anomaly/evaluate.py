"""Évaluation du détecteur contre une vérité terrain (anomalies injectées).

Métriques :
  - recall  : proportion des anomalies IDIOSYNCRATIQUES injectées détectées
  - precision : proportion des alertes qui correspondent à une injection
  - false_positive_rate : alertes / jours normaux
  - pièges systématiques (market_crash, sector_crash) : ces jours ne doivent
    PAS être flaggés comme anomalies du titre (le mouvement est expliqué par
    les betas factoriels). S'ils le sont, le modèle factoriel ne fait pas
    son travail.

Tolérance : une détection à ±1 jour de l'injection compte comme un hit
(les effets d'une anomalie peuvent déborder sur la clôture suivante).
"""

from dataclasses import dataclass

import pandas as pd

from .simulate import SimulatedMarket


@dataclass
class EvaluationResult:
    recall: float
    precision: float
    n_alerts: int
    n_expected: int
    detected: list[str]
    missed: list[str]
    traps_triggered: list[str]  # pièges systématiques flaggés à tort
    n_traps: int
    details: pd.DataFrame

    def summary(self) -> str:
        if self.traps_triggered:
            trap_line = f"✘ flaggés à tort : {', '.join(self.traps_triggered)}"
        else:
            trap_line = f"✔ les {self.n_traps} correctement ignorés"
        lines = [
            f"Rappel      : {self.recall:.0%} ({len(self.detected)}/{self.n_expected} anomalies idio détectées)",
            f"Précision   : {self.precision:.0%} ({self.n_alerts} alertes au total)",
            f"Pièges systématiques : {trap_line}",
        ]
        if self.missed:
            lines.append(f"Manquées    : {', '.join(self.missed)}")
        return "\n".join(lines)


def evaluate(result: pd.DataFrame, market: SimulatedMarket, tolerance: int = 1) -> EvaluationResult:
    # Seules les anomalies IDIOSYNCRATIQUES comptent comme alertes actives :
    # les journées taguées "systematic" (krach de marché) sont de
    # l'information contextuelle, pas des alertes sur le titre.
    idio_mask = result["is_anomaly"] & (result["anomaly_type"] == "idiosyncratic")
    alert_days = set(result.index.get_indexer_for(result.index[idio_mask]))

    expected = [a for a in market.anomalies if a.is_idiosyncratic]
    traps = [a for a in market.anomalies if not a.is_idiosyncratic]

    detected, missed = [], []
    matched_days: set[int] = set()
    for anomaly in expected:
        window = set(range(anomaly.day - tolerance, anomaly.day + tolerance + 1))
        hit = window & alert_days
        if hit:
            detected.append(anomaly.kind)
            matched_days |= hit
        else:
            missed.append(anomaly.kind)

    # Pièges : un choc SYSTÉMATIQUE (marché, secteur) est-il attribué à tort
    # au titre ? (Détecté et tagué "systematic" = comportement correct.)
    traps_triggered = [
        t.kind
        for t in traps
        if set(range(t.day - tolerance, t.day + tolerance + 1)) & alert_days
    ]

    n_alerts = len(alert_days)
    true_alerts = len(matched_days)
    precision = true_alerts / n_alerts if n_alerts else 1.0
    recall = len(detected) / len(expected) if expected else 1.0

    details = result.loc[
        result["is_anomaly"],
        ["close", "regime", "anomaly_type", "composite_score", "severity", "explanation"],
    ]

    return EvaluationResult(
        recall=recall,
        precision=precision,
        n_alerts=n_alerts,
        n_expected=len(expected),
        detected=detected,
        missed=missed,
        traps_triggered=traps_triggered,
        n_traps=len(traps),
        details=details,
    )
