# syntax=docker/dockerfile:1
#
# Image de production. Deux principes : rien ne tourne en root, et aucun
# secret n'entre dans l'image — les clés arrivent par l'environnement au
# démarrage du conteneur, jamais par un ARG ou un COPY (une couche d'image
# reste lisible par quiconque récupère l'image, même si un fichier est
# supprimé dans une couche ultérieure).

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Les dépendances d'abord : cette couche ne se reconstruit que si
# requirements.txt change.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copie explicite plutôt que `COPY . .` : une copie globale embarquerait
# .env, .git et .venv dans l'image dès qu'un .dockerignore est oublié ou
# incomplet. On nomme ce qui doit entrer.
COPY api.py security.py ./
COPY price_anomaly/ ./price_anomaly/

# Utilisateur non privilégié : une exécution de code arbitraire dans le
# conteneur ne doit pas offrir root en prime. /app/.cache est le seul
# emplacement inscriptible nécessaire (yfinance y écrit son cache de
# fuseaux horaires).
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/.cache \
    && chown -R appuser:appuser /app
USER appuser

ENV HOME=/app \
    XDG_CACHE_HOME=/app/.cache \
    API_ENV=production

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status==200 else 1)"

# --proxy-headers : l'application tourne derrière un reverse proxy et doit
#   lire l'IP réelle du client depuis X-Forwarded-For.
# --forwarded-allow-ips : à restreindre à l'adresse réelle du proxy. Tant
#   que c'est '*', tout appelant direct peut forger X-Forwarded-For et
#   contourner le quota par IP — ne laisser '*' que si le conteneur n'est
#   joignable que par le proxy (réseau Docker interne).
# --no-server-header : ne pas annoncer la version du serveur.
#
# WEB_CONCURRENCY : nombre de workers, ajustable sans reconstruire l'image.
#   Chaque worker charge pandas/numpy/scikit-learn : ~150 Mo de RSS,
#   mesuré à 307 Mo pour 2 workers après une requête /anomalies days=500.
#   Chaque worker a aussi son propre token bucket, donc le quota effectif
#   vaut workers × RATE_LIMIT_RPM. Se dimensionne sur la RAM disponible —
#   c'est MAX_CONCURRENT_JOBS, pas le nombre de workers, qui borne le CPU.
# `exec` garde uvicorn en PID 1 : sans lui le shell intercepte SIGTERM et
#   l'arrêt du conteneur finit par un kill au bout du délai de grâce.
ENV WEB_CONCURRENCY=2
CMD ["sh", "-c", "exec uvicorn api:app \
     --host 0.0.0.0 --port 8000 \
     --workers ${WEB_CONCURRENCY} \
     --proxy-headers --forwarded-allow-ips '*' \
     --no-server-header \
     --timeout-keep-alive 20"]
