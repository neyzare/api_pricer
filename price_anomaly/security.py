"""Couche de sécurité de l'API : authentification, quotas, validation.

Tout est piloté par variables d'environnement, sans dépendance externe :
un déploiement conteneurisé ne doit pas avoir à modifier le code pour être
sûr, et une brique de sécurité qui exige d'installer un paquet de plus est
une brique qu'on finit par désactiver.

Principe directeur : *fail closed*. En mode production (le défaut), une
configuration incomplète empêche l'application de démarrer plutôt que de la
laisser tourner sans protection. Un service qui refuse de démarrer se voit
immédiatement ; un service démarré sans authentification ne se voit pas.

Variables d'environnement
-------------------------
API_ENV              production (défaut) | development
API_KEYS             clés valides séparées par des virgules (requis en prod)
CORS_ORIGINS         origines autorisées, séparées par des virgules
RATE_LIMIT_RPM       requêtes par minute et par client (défaut 30)
RATE_LIMIT_BURST     rafale tolérée (défaut 10)
MAX_CONCURRENT_JOBS  calculs lourds simultanés (défaut : nb de cœurs − 1)
TRUST_PROXY_HEADERS  1 si un reverse proxy de confiance fixe X-Forwarded-For
UPSTREAM_TIMEOUT     timeout des appels yfinance en secondes (défaut 15)
"""

import hashlib
import os
import re
import secrets
import threading
import time

from fastapi import Header, HTTPException, Request

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

IS_PRODUCTION = os.environ.get("API_ENV", "production").lower() != "development"


def _int_env(name: str, default: int, minimum: int = 1) -> int:
    try:
        return max(minimum, int(os.environ.get(name, default)))
    except ValueError:
        return default


RATE_LIMIT_RPM = _int_env("RATE_LIMIT_RPM", 30)
RATE_LIMIT_BURST = _int_env("RATE_LIMIT_BURST", 10)
MAX_CONCURRENT_JOBS = _int_env("MAX_CONCURRENT_JOBS", max(1, (os.cpu_count() or 2) - 1))
UPSTREAM_TIMEOUT = float(os.environ.get("UPSTREAM_TIMEOUT", "15"))
TRUST_PROXY_HEADERS = os.environ.get("TRUST_PROXY_HEADERS", "").strip() in ("1", "true", "yes")


# ---------------------------------------------------------------------------
# Validation des symboles
# ---------------------------------------------------------------------------

# yfinance interpole le symbole directement dans le chemin de l'URL Yahoo
# (`/v8/finance/chart/{ticker}`) sans le percent-encoder. Un symbole non
# validé permet donc d'injecter `../`, `?` ou `#` et de détourner l'appel
# vers un autre endpoint de l'API Yahoo. Cette allowlist est la seule
# barrière : elle doit rester stricte.
#
# Couvre les tickers réels : AAPL, BRK-B, RDS.A, ^GSPC (indices), BTC-USD,
# 7203.T (Tokyo), ES=F (futures). Exclut tout le reste — dont / \ ? # % : @
# et l'espace. Le '^' n'est autorisé qu'en tête, là où les indices le
# portent ; il n'a aucune signification dans un chemin d'URL.
SYMBOL_PATTERN = r"^\^?[A-Za-z0-9][A-Za-z0-9.\-=]{0,13}$"
_SYMBOL_RE = re.compile(SYMBOL_PATTERN)


def validate_symbol(symbol: str, field: str = "symbol") -> str:
    """Valide et normalise un symbole boursier.

    Rejette avec 422 tout ce qui sort de l'allowlist, avant que la chaîne
    n'atteigne la construction d'URL de yfinance.
    """
    if not _SYMBOL_RE.match(symbol or ""):
        raise HTTPException(
            422,
            f"Symbole invalide pour '{field}' : 1 à 15 caractères "
            "alphanumériques, point, tiret, '=' ou '^' uniquement.",
        )
    return symbol.upper()


# ---------------------------------------------------------------------------
# Authentification par clé d'API
# ---------------------------------------------------------------------------

def _load_api_keys() -> set[str]:
    keys = {k.strip() for k in os.environ.get("API_KEYS", "").split(",") if k.strip()}
    if not keys and IS_PRODUCTION:
        raise RuntimeError(
            "API_KEYS est vide alors que API_ENV=production. Définissez au "
            "moins une clé (ex. `python -c \"import secrets; "
            "print(secrets.token_urlsafe(32))\"`) ou passez explicitement "
            "API_ENV=development pour un usage local."
        )
    # Une clé trop courte est aussi bonne qu'aucune clé.
    for key in keys:
        if len(key) < 24:
            raise RuntimeError(
                "Une clé d'API fait moins de 24 caractères. Générez-la "
                "aléatoirement : secrets.token_urlsafe(32)."
            )
    return keys


API_KEYS = _load_api_keys()


async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Dépendance FastAPI : exige un header `X-API-Key` valide.

    Comparaison en temps constant sur chaque clé connue : une comparaison
    naïve (`in`) fuite la position du premier caractère divergent et rend
    la clé devinable octet par octet.
    """
    if not API_KEYS:  # mode développement explicite
        return
    if not x_api_key:
        raise HTTPException(
            401,
            "Clé d'API manquante (header X-API-Key).",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    if not any(secrets.compare_digest(x_api_key, known) for known in API_KEYS):
        raise HTTPException(403, "Clé d'API invalide.")


# ---------------------------------------------------------------------------
# Limitation de débit (token bucket en mémoire)
# ---------------------------------------------------------------------------

class RateLimiter:
    """Token bucket par client, en mémoire.

    Portée volontairement assumée : le compteur est local au processus. Avec
    plusieurs workers uvicorn, la limite effective est `workers × rpm`. C'est
    un garde-fou applicatif, pas un substitut à la limitation du reverse
    proxy — mais il protège même si le proxy est mal configuré, et c'est lui
    qui empêche un seul client de monopoliser le pool de calcul.
    """

    def __init__(self, rate_per_minute: int, burst: int):
        self._rate = rate_per_minute / 60.0  # jetons par seconde
        self._burst = float(burst)
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()
        self._last_gc = time.monotonic()

    def _gc(self, now: float) -> None:
        """Purge les seaux inactifs : sans cela le dict grossit sans borne
        au fil des IP vues, ce qui est en soi une fuite mémoire exploitable."""
        if now - self._last_gc < 300:
            return
        idle = self._burst / self._rate + 60
        self._buckets = {
            k: v for k, v in self._buckets.items() if now - v[1] < idle
        }
        self._last_gc = now

    def check(self, client_id: str) -> float | None:
        """Retourne None si la requête est autorisée, sinon le délai
        d'attente conseillé en secondes."""
        now = time.monotonic()
        with self._lock:
            self._gc(now)
            tokens, last = self._buckets.get(client_id, (self._burst, now))
            tokens = min(self._burst, tokens + (now - last) * self._rate)
            if tokens < 1.0:
                self._buckets[client_id] = (tokens, now)
                return round((1.0 - tokens) / self._rate, 1)
            self._buckets[client_id] = (tokens - 1.0, now)
            return None


_limiter = RateLimiter(RATE_LIMIT_RPM, RATE_LIMIT_BURST)


def client_identity(request: Request) -> str:
    """Identifie le client pour le quota.

    La clé d'API prime sur l'IP : elle est plus fiable et permet un quota
    par consommateur. X-Forwarded-For n'est lu que si TRUST_PROXY_HEADERS
    est activé — sinon n'importe qui forge le header et contourne le quota
    en changeant de valeur à chaque requête.
    """
    api_key = request.headers.get("x-api-key")
    if api_key:
        # Empreinte plutôt que la clé elle-même : les identifiants de quota
        # vivent en mémoire et peuvent finir dans un dump ou un log.
        return "key:" + hashlib.sha256(api_key.encode()).hexdigest()[:16]
    if TRUST_PROXY_HEADERS:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return "ip:" + forwarded.split(",")[0].strip()
    return "ip:" + (request.client.host if request.client else "unknown")


async def enforce_rate_limit(request: Request) -> None:
    """Dépendance FastAPI : applique le quota, réponse 429 sinon."""
    retry_after = _limiter.check(client_identity(request))
    if retry_after is not None:
        raise HTTPException(
            429,
            "Quota dépassé. Réessayez dans quelques instants.",
            headers={"Retry-After": str(max(1, int(retry_after)))},
        )


# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------

def resolve_cors_origins() -> list[str]:
    """Origines autorisées, avec refus explicite du joker en production.

    `allow_origins=["*"]` sur une API authentifiée par header est une
    invitation à ce que n'importe quel site fasse exécuter des appels au
    navigateur d'un utilisateur. En production on exige la liste explicite.
    """
    raw = os.environ.get("CORS_ORIGINS")
    if raw is None:
        if IS_PRODUCTION:
            raise RuntimeError(
                "CORS_ORIGINS n'est pas défini alors que API_ENV=production. "
                "Indiquez les origines du front, séparées par des virgules "
                "(ex. https://app.finantrack.io)."
            )
        return ["http://localhost:5173", "http://localhost:3000"]

    origins = [o.strip() for o in raw.split(",") if o.strip()]
    if "*" in origins:
        if IS_PRODUCTION:
            raise RuntimeError(
                "CORS_ORIGINS='*' est refusé en production : listez les "
                "origines explicitement."
            )
        return ["*"]
    for origin in origins:
        if IS_PRODUCTION and not origin.startswith("https://"):
            raise RuntimeError(
                f"Origine CORS non HTTPS refusée en production : {origin}"
            )
    return origins
