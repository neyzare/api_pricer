# Déploiement sur Coolify

L'image est prête à être déployée telle quelle : Coolify construit le
`Dockerfile`, Traefik termine le TLS, et les secrets sont injectés par
l'environnement au démarrage du conteneur. Rien de sensible n'entre dans
l'image ni dans le dépôt — ce dernier est public.

## 1. Créer la ressource

Coolify → **Projects** → *(ton projet)* → **+ New Resource** →
**Public Repository**.

| Champ | Valeur |
|---|---|
| Repository URL | `https://github.com/neyzare/api_pricer` |
| Branch | `main` |
| Build Pack | **Dockerfile** |
| **Base Directory** | **`/price_anomaly`** |
| Dockerfile Location | `/Dockerfile` *(relatif à la base directory)* |

> **La Base Directory est le point qui casse le déploiement si on l'oublie.**
> Le `Dockerfile` n'est pas à la racine du dépôt mais dans `price_anomaly/`.
> Laissée à `/`, la construction échoue sur un `Dockerfile` introuvable.

## 2. Réseau et domaine

| Champ | Valeur |
|---|---|
| Ports Exposes | `8000` |
| Ports Mappings | **laisser vide** |
| Domain | `https://api-pricer.<IP_DU_VPS>.sslip.io` |

**Ne pas remplir « Ports Mappings ».** Ce champ publie le port sur l'IP
publique du VPS et court-circuite Traefik : le TLS devient contournable, et
comme le conteneur tourne avec `--forwarded-allow-ips '*'`, n'importe qui
pourrait alors forger `X-Forwarded-For` et échapper au quota par IP. Avec
seulement « Ports Exposes », le conteneur n'est joignable que depuis le
réseau Docker interne, donc uniquement par le proxy — ce qui est exactement
la condition sous laquelle `'*'` est sûr.

`sslip.io` résout `<n'importe-quoi>.<IP>.sslip.io` vers cette IP, ce qui
suffit à Let's Encrypt pour émettre un certificat : Coolify obtient le TLS
sans qu'aucun domaine ne soit acheté. Le préfixe `https://` est
obligatoire — en `http://` Coolify ne demande pas de certificat.

## 3. Variables d'environnement

Onglet **Environment Variables**, toutes en *runtime* (ne pas cocher
« Build Variable » : ces valeurs n'ont rien à faire dans une couche
d'image).

```
API_ENV=production
API_KEYS=<clé générée — voir plus bas>
CORS_ORIGINS=https://api-pricer.<IP_DU_VPS>.sslip.io
RATE_LIMIT_RPM=20
RATE_LIMIT_BURST=8
MAX_CONCURRENT_JOBS=2
WEB_CONCURRENCY=3
UPSTREAM_TIMEOUT=15
TRUST_PROXY_HEADERS=1
```

Générer la clé (24 caractères minimum, sinon l'application refuse de
démarrer) :

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

`CORS_ORIGINS` doit être défini et en HTTPS même sans front navigateur :
c'est une contrainte *fail closed* de `security.py`. Tant qu'aucun front
n'existe, y mettre l'URL de l'API elle-même est neutre — CORS ne concerne
que les appels depuis un navigateur, pas `curl` ni un appel serveur à
serveur. À remplacer par l'origine réelle du front le jour où il y en a un.

### Dimensionnement (VPS 8 vCPU / 16 Go)

**Trois de ces réglages sont par worker, pas globaux.** `MAX_CONCURRENT_JOBS`
comme le token bucket vivent au niveau module (`_compute_slots`,
`api.py:335`), et chaque worker uvicorn est un processus qui importe ce
module pour son propre compte. Les plafonds réels se multiplient donc par
`WEB_CONCURRENCY` :

| Réglage | Valeur | Plafond réel |
|---|---|---|
| `WEB_CONCURRENCY` | 3 | 3 processus, ~450 Mo de RAM |
| `MAX_CONCURRENT_JOBS` | 2 | **6** calculs lourds simultanés |
| `RATE_LIMIT_RPM` | 20 | **60** req/min par client |
| `RATE_LIMIT_BURST` | 8 | **24** de rafale par client |

C'est le piège de ce déploiement : laisser `MAX_CONCURRENT_JOBS` à son
défaut (`vCPU − 1`, soit 7) donnerait `3 × 7 = 21` calculs concurrents sur
8 cœurs. Or une requête `/anomalies` coûte ~2,4 s de CPU à `days=500` et
~10 s à `days=1500` — la machine s'effondrerait, Traefik compris, et les
health checks échoueraient jusqu'au redémarrage du conteneur par Coolify.

Le plafond de 6 laisse 2 vCPU à Coolify, Traefik et au système. La RAM
n'est pas la contrainte ici : ~150 Mo par worker sur 16 Go disponibles, on
peut monter `WEB_CONCURRENCY` bien plus haut — mais il faudrait alors
baisser `MAX_CONCURRENT_JOBS` d'autant pour que le produit reste à 6.

## 4. Health check

L'image embarque déjà son `HEALTHCHECK` sur `/health`. Si Coolify demande
une configuration explicite : chemin `/health`, port `8000`, code attendu
`200`. Cet endpoint est volontairement non authentifié — un orchestrateur
n'a pas de clé — et ne révèle ni version, ni source de données, ni
configuration.

## 5. Déployer et vérifier

Cliquer **Deploy**, puis suivre les logs.

```bash
API=https://api-pricer.<IP_DU_VPS>.sslip.io
KEY=<la clé>

curl -s $API/health                                     # {"status":"ok"}
curl -s -o /dev/null -w '%{http_code}\n' $API/docs       # 404 — fermé en prod
curl -s -o /dev/null -w '%{http_code}\n' \
     $API/stocks/AAPL/indicators                         # 401 — clé absente
curl -s -H "X-API-Key: $KEY" "$API/stocks/AAPL/indicators?days=365"
curl -s -H "X-API-Key: $KEY" \
     "$API/stocks/AAPL/anomalies?benchmark=SPY&sector=XLK&styles=true&days=500"
```

## 6. Si le conteneur redémarre en boucle

C'est le comportement voulu : `security.py` applique le *fail closed* et
refuse de démarrer plutôt que de servir sans protection. Les logs nomment
la cause, qui est presque toujours l'une de ces quatre :

| Message | Correction |
|---|---|
| `API_KEYS est vide alors que API_ENV=production` | Définir `API_KEYS` |
| `Une clé d'API fait moins de 24 caractères` | Régénérer avec `token_urlsafe(32)` |
| `CORS_ORIGINS n'est pas défini` | Définir `CORS_ORIGINS` |
| `Origine CORS non HTTPS refusée` | Passer l'origine en `https://` |

## 7. Exploitation

- **Rotation de clé** : `API_KEYS` accepte plusieurs valeurs séparées par
  des virgules. Ajouter la nouvelle, redéployer, migrer les appelants,
  puis retirer l'ancienne — la rotation se fait ainsi sans coupure.
- **Quota global** : le token bucket applicatif est un garde-fou, pas un
  substitut au `rate limit` du proxy. Si l'API prend du trafic, ajouter un
  middleware de limitation côté Traefik dans Coolify.
- **Cache** : les bougies sont mises en cache 15 min, plafonnées à 512
  entrées. Un redéploiement le vide — les premières requêtes qui suivent
  sont donc plus lentes (7 appels sortants pour `styles=true`).
