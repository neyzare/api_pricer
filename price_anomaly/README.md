# price_anomaly — Détection d'anomalies de prix multi-signaux

Pipeline de détection d'anomalies sur données OHLCV combinant statistiques
robustes, volatilité conditionnelle, détection de régime, modèle
multi-facteurs et ML non supervisé. Conçu pour s'intégrer dans un wrapper
FastAPI/yfinance.

## Architecture

```
price_anomaly/
├── config.py              # Configuration Pydantic (validée, sérialisable)
├── features.py            # Features causales : rendements log, vol EWMA,
│                          #   z-score conditionnel, MAD, True Range/ATR
├── detectors/
│   ├── statistical.py     # Z-score EWMA, Bollinger, volume MAD, gap, range/ATR
│   ├── regime.py          # Régime de vol (calm/normal/stressed) → seuils adaptatifs
│   ├── factor.py          # Modèle multi-facteurs : betas roulants (marché,
│   │                      #   secteur, size, momentum, value), résidu idio
│   │                      #   vs mouvement expliqué par les facteurs
│   └── ml.py              # Isolation Forest multivarié en WALK-FORWARD
├── scoring.py             # Score composite pondéré + règle de saturation
│                          #   + sévérité + explications textuelles
├── pipeline.py            # Orchestration + burn-in + classification
│                          #   systématique / idiosyncratique
├── indicators.py          # Analyse technique descriptive : RSI, MACD, SMA,
│                          #   ATR, supports/résistances par pivots clusterisés
├── simulate.py            # Marché simulé avec anomalies typées + piège
└── evaluate.py            # Précision / rappel contre vérité terrain
api.py                     # FastAPI : /anomalies + /indicators
demo.py                    # Démo bout en bout
```

## Démarrage rapide

```bash
pip install -r requirements.txt

python demo.py                     # démo complète avec évaluation

# Développement : API_ENV=development lève l'exigence de clé d'API, ouvre
# /docs et autorise les origines localhost. À n'utiliser qu'en local.
API_ENV=development uvicorn api:app --reload
# export PRICE_ANOMALY_SIMULATED=1 # force le mode simulé (dev/tests)
# GET http://localhost:8000/stocks/AAPL/anomalies?benchmark=SPY&sector=XLK&styles=true&days=365
# GET http://localhost:8000/stocks/AAPL/indicators?days=500&history=true
```

## Mise en production

L'API est protégée par une couche décrite dans `security.py`, entièrement
pilotée par variables d'environnement — voir `.env.example` pour le
modèle complet. Le déploiement pas à pas sur Coolify (Traefik, TLS,
dimensionnement) est décrit dans [`DEPLOY.md`](DEPLOY.md).

```bash
# 1. Générer une clé (24 caractères minimum, sinon démarrage refusé)
python -c "import secrets; print(secrets.token_urlsafe(32))"

# 2. Lancer derrière un reverse proxy qui termine le TLS
docker build -t price-anomaly .
docker run -p 8000:8000 --env-file .env price-anomaly

# 3. Appeler avec la clé
curl -H "X-API-Key: <votre-clé>" \
     https://api.example.com/stocks/AAPL/indicators
```

**Fail closed** : en `API_ENV=production` (le défaut), l'application
*refuse de démarrer* si `API_KEYS` est vide, si une clé fait moins de 24
caractères, si `CORS_ORIGINS` est absent, vaut `*`, ou contient une origine
non HTTPS. Une API en ligne sans protection ne se remarque pas ; une API
qui ne démarre pas, si.

| Protection | Mécanisme |
|---|---|
| Authentification | Header `X-API-Key`, comparaison en temps constant |
| Quota | Token bucket par clé (ou par IP), `429` + `Retry-After` |
| Charge CPU | Sémaphore `MAX_CONCURRENT_JOBS` + calcul hors boucle asyncio |
| Injection | Allowlist stricte des symboles avant tout appel sortant |
| Amplification | Cache 15 min des bougies, timeout `UPSTREAM_TIMEOUT` |
| Fuite d'info | Erreurs génériques côté client, détails dans les logs ; `/docs` fermé |

Deux points restent à la charge de l'infrastructure :

- **TLS** — à terminer au niveau du reverse proxy ; l'application émet déjà
  `Strict-Transport-Security`.
- **Quota global** — le token bucket est *par processus*. Avec `--workers 2`,
  la limite effective vaut `2 × RATE_LIMIT_RPM`. C'est un garde-fou qui
  protège même si le proxy est mal configuré, pas un remplacement du
  `limit_req` de Nginx ou de son équivalent.

### Coût d'une requête

`/anomalies` est délibérément lourd : ~2,4 s de CPU pour `days=500`, ~10 s
pour `days=1500` (Isolation Forest ré-entraîné toutes les 21 séances). Ce
n'est pas un endpoint à exposer sans quota — c'est précisément pourquoi
`MLConfig.n_jobs` vaut 1 : en service web, la concurrence doit venir des
requêtes, pas de l'algorithme, sinon une seule requête sature la machine.

## Les deux endpoints, et leur partage des rôles

`/stocks/{symbol}/anomalies` répond « ce jour est anormal, et voici
pourquoi » : c'est le pipeline complet (multi-facteurs + ML), plusieurs
appels de données, une liste d'alertes expliquées.

`/stocks/{symbol}/indicators` répond « voici où en est le titre » : RSI(14),
MACD(12,26,9), SMA 20/50/200, ATR(14) et niveaux de support/résistance.
Un seul appel de données, pas de benchmark — c'est de l'analyse technique
descriptive, destinée aux cartes d'indicateurs d'un front. `history=true`
joint les séries alignées (une liste d'objets datés, pas des séries
parallèles) pour les sparklines.

Deux mises en garde honnêtes sur cet endpoint : la SMA 200 vaut `null` tant
que l'historique est trop court (365 jours calendaires ≈ 251 séances →
demander `days=500`), et les supports/résistances sont des pivots fractals
agrégés, pas une vérité de marché — le champ `touches` dit combien de fois
le niveau a été touché, ce qui est la seule mesure de sa solidité.

## Utilisation en librairie

```python
from price_anomaly import AnomalyPipeline, DetectorConfig

pipeline = AnomalyPipeline(DetectorConfig())
# factors : DataFrame de rendements quotidiens (spreads d'ETF) —
# colonnes libres, ex. sector (XLK−SPY), size (IWM−SPY), value (IVE−IVW)
result = pipeline.run(ohlcv_df, benchmark_close=spy_close, factor_returns=factors)
print(pipeline.report(result))
```

## Les concepts, et pourquoi ils sont là

**Volatilité EWMA (RiskMetrics, λ=0.94)** — la volatilité arrive en
clusters ; un z-score à fenêtre fixe juge un mouvement de 2% pareil en
marché calme et en pleine tempête. Le z-score conditionnel standardise
chaque rendement par la volatilité *du moment*. C'est l'alternative
pragmatique à GARCH : 90% du bénéfice, zéro estimation de paramètres.

**MAD pour le volume** — le volume a des outliers énormes qui contaminent
moyenne et écart-type (un spike masque les suivants). Médiane + MAD sont
des estimateurs robustes, insensibles aux outliers qu'on cherche justement.

**Régime de volatilité → seuils adaptatifs** — en marché stressé, les
queues sont épaisses : un mouvement de 3σ y est fréquent. Les seuils sont
relevés (×1.35) en régime stressé et abaissés (×0.85) en régime calme, où
une déviation modérée est plus informative.

**Résidu multi-facteurs** — LE filtre anti-faux-positifs : si l'action
chute de 4% le jour où tout le marché — ou tout son *secteur* — chute,
il n'y a rien d'idiosyncratique. On régresse le rendement de l'actif sur
les facteurs (marché + secteur + size + momentum + value, construits en
spreads d'ETF : XLK−SPY, IWM−SPY, MTUM−SPY, IVE−IVW) par OLS roulante 60j
ridge-stabilisée, et on ne mesure que le rendement *inexpliqué*. Les
anomalies sont taguées `idiosyncratic` ou `systematic` (avec le facteur
dominant nommé) — un krach de marché ou une rotation sectorielle est
signalé mais pas imputé au titre. Un modèle à 1 facteur rate précisément
ce cas : le jour de krach sectoriel, le marché n'a pas bougé, le résidu
mono-facteur explose, fausse alerte.

**Isolation Forest en walk-forward** — capture les combinaisons anormales
de valeurs individuellement normales (rendement modéré + volume élevé +
range élevé = conjonction rare). Ré-entraîné tous les 21 jours sur le passé
uniquement : entraîner sur tout l'historique puis le scorer serait du
look-ahead bias.

**Causalité stricte partout** — toute statistique roulante servant de
référence est décalée d'un jour (`shift(1)`), et les `burn_in` premiers
jours ne sont jamais flaggés (statistiques non calibrées). C'est ce qui
sépare un backtest honnête d'un backtest menteur.

**Double règle de déclenchement** — composite pondéré ≥ 0.45 (plusieurs
signaux moyens) OU un signal saturé à 2× son seuil (événement extrême
isolé, ex. volume ×8 sans mouvement de prix, que la pondération diluerait).

**Explicabilité** — chaque alerte porte une explication textuelle
(« volume à +12.5 MAD ; choc idiosyncratique de -10σ »). Une alerte
inexplicable est une alerte ignorée.

## Résultats sur le marché simulé (500 jours, 4 anomalies + 2 pièges)

| Métrique | Multi-facteurs | 1 facteur (marché seul) |
|---|---|---|
| Rappel (anomalies idiosyncratiques) | 100% (4/4) | 100% (4/4) |
| Précision | 100% | 67% |
| Piège krach de marché | `systematic` ✔ | `systematic` ✔ |
| Piège krach sectoriel | `systematic` ✔ | flaggé à tort ✘ |

Les anomalies injectées : crash idiosyncratique (-7%), gap d'earnings
(+5.5%), spike de volume pur (×8), flash crash intraday récupéré, plus
deux pièges — un krach de *marché* et un krach de *secteur* que le
détecteur doit voir mais ne pas imputer au titre. Le second est le cas
qui justifie le passage au multi-facteurs.

## Limites connues (à dire honnêtement)

- Daily uniquement : pas de microstructure, pas de carnet d'ordres, pas de
  tick data — hors de portée des API grand public de toute façon.
- Les facteurs de style sont des proxys ETF (IWM−SPY, MTUM−SPY, IVE−IVW),
  pas les facteurs académiques (SMB/WML/HML de Ken French) ni un modèle de
  risque commercial (Barra/Axioma) — suffisant pour filtrer les faux
  positifs, pas pour de l'attribution de performance fine.
- Les seuils par défaut sont raisonnables pour des actions US liquides ;
  à recalibrer pour des small caps ou de la crypto (vol structurellement
  plus haute).
- L'Isolation Forest avec `contamination=0.01` est un prior, pas une
  vérité : à ajuster selon la tolérance aux faux positifs.
