# Humatheque Dewey Classifier API

Service FastAPI qui attribue des **classes Dewey** aux thèses de doctorat françaises
avec un encodeur affiné,
[`Geraldine/dewey-classifier-lfm2-5-encoder-350m`](https://huggingface.co/Geraldine/dewey-classifier-lfm2-5-encoder-350m)
(98 classes de la recommandation TEF de theses.fr). Entièrement local : le modèle et
l'index FAISS sont stockés sur le disque de l'hôte.

C'est l'alternative interchangeable à
[humatheque-classification-api](https://dewey-classifier.smartbiblia.fr/docs)
(similarité d'embeddings + reranking) : **même endpoint `/classify`, mêmes champs de
requête, même structure de réponse**. Seules les valeurs de `method` diffèrent.

## Méthodes

Une seule passe du modèle produit à la fois un vecteur de scores par classe et un
embedding de la thèse ; `method` choisit lequel classe les résultats :

| `method` | Principe | Sens de `score` |
|---|---|---|
| `head` (défaut) | La tête de classification du modèle (sigmoïde, multi-label) | Probabilité de la classe, 0–1. Scores indépendants, leur somme n'est pas 1 |
| `knn` | Les 10 thèses d'entraînement les plus proches (recherche FAISS exacte sur 411 987 thèses, cosinus) votent, pondérées par leur similarité | Part du vote, 0–1. La somme des parts vaut 1 |
| `hybrid` | `head`, mais quand son meilleur score est sous `HYBRID_MIN_SCORE` (0,5), c'est le vote `knn` qui décide | Comme `head` ou `knn` ; `decided_by` indique lequel. `neighbors` est toujours renvoyé comme second avis |

Résultats sur le jeu de test (fiche du modèle) : tête accuracy 0,815 / macro-F1 0,489 ;
k-NN accuracy 0,815 / macro-F1 0,494. Les deux méthodes sont quasi à parité, le k-NN est un peu meilleur sur les
classes rares. `knn` ne renvoie que les classes présentes parmi les voisins, donc
parfois moins de `top_k` classes.

**Signal hors distribution** (les deux méthodes) : `max_centroid_sim` est le plus
grand cosinus entre le texte et les 98 centroïdes de classes ; `ood: true` quand il
passe sous `OOD_THRESHOLD` (0,86). Un tel texte ne ressemble à aucune thèse de
theses.fr : à vérifier par un humain plutôt que de se fier à l'une ou l'autre méthode.

## Format d'entrée

Le modèle a été entraîné exactement sur `<discipline>. <titre>. <résumé>`. Chaque
élément de `text` est :

- un **objet** `{"discipline", "title", "abstract"}`. Le serveur construit la chaîne
  (`[NO_DISCIPLINE]` si la discipline manque, résumé omis s'il est vide). C'est la forme
  recommandée.
- une **chaîne**, utilisée telle quelle, ce qui assure la compatibilité avec l'ancienne API. À construire
  soi-même au format ci-dessus ; un titre seul fonctionne mais est moins précis.

L'entrée est tronquée à 384 tokens, comme à l'entraînement.

## `POST /classify`

```json
{
  "text": {"discipline": "Droit", "title": "La femme et le droit du Ve au VIIe siècle",
           "abstract": "Étude du Code théodosien..."},
  "codes": null,
  "threshold": 0.0,
  "classification_type": "multi-label",
  "top_k": 5,
  "method": "head"
}
```

| Champ | Requis | Description |
|---|---:|---|
| `text` | oui | Une chaîne ou un objet `{discipline, title, abstract}`, ou une liste (lot) |
| `codes` | non | Restreint les candidats à ces codes Dewey (codes inconnus ignorés). Avec `knn`, la recherche de voisins elle-même est restreinte aux thèses de ces classes |
| `threshold` | non | Score minimal (0–1), défaut `0.0` |
| `classification_type` | non | `multi-label` (jusqu'à `top_k`) ou `single-label` (la meilleure) |
| `top_k` | non | Nombre max. de classes par texte, défaut `CLASSIFICATION_TOP_K` (5) |
| `method` | non | `head`, `knn` ou `hybrid`, défaut `CLASSIFICATION_METHOD` |

Réponse (`knn` ; `neighbors` est absent avec `head` ; `hybrid` ajoute
`"decided_by": "head" | "knn"`). Les champs `ood`, `max_centroid_sim`, `neighbors` et
`decided_by` s'ajoutent à la structure de l'ancienne API ; un client qui
les ignore voit la même réponse qu'avant :

```jsonc
{
  "source": "lfm2_knn_classification",          // ou lfm2_head_/lfm2_hybrid_classification
  "method": "knn",
  "model": "Geraldine/dewey-classifier-lfm2-5-encoder-350m + FAISS k-NN (k=10)",
  "classification_type": "multi-label",
  "threshold": 0.0,
  "count": 1,
  "results": [
    {
      "text": "Droit. La femme et le droit du Ve au VIIe siècle. Étude du Code théodosien...",
      "classes": [{"dewey": "340", "label": "Droit", "score": 1.0}],
      "ood": false,
      "max_centroid_sim": 0.9551,
      "neighbors": [
        {"dewey": "340", "score": 0.9681, "row_index": 27619}
        // ... KNN_K entrées ; row_index = ligne du split train de
        // Geraldine/dewey-thesis-training-data
      ]
    }
  ]
}
```

`text` renvoie la chaîne exacte qui a été classée. Autres endpoints : `GET /health` →
`{"ok": true, "knn": true}` (`knn: false` si l'index n'est pas installé), et `/docs`.

## Authentification

Optionnelle. Définir `CLASSIFICATION_API_KEY` (ou `API_KEY`) ; les clients envoient
alors `X-API-Key: <clé>`.

## Ressources

Le modèle et les fichiers k-NN (~3,7 Go sur disque) sont téléchargés **une fois, à la
main**, dans un répertoire de l'hôte monté en lecture seule sur `/models`
(`ASSETS_DIR`). Les deux dépôts Hugging Face sont publics : aucun token n'est nécessaire.

Seul Docker est nécessaire sur l'hôte : un conteneur `python` jetable exécute la CLI
`hf` et écrit dans le répertoire de l'hôte.

```bash
mkdir -p /srv/stack/models/classifier
docker run --rm -v /srv/stack/models/classifier:/data -w /data python:3.12-slim sh -c '
  pip install -q --root-user-action=ignore huggingface_hub &&
  hf download Geraldine/dewey-classifier-lfm2-5-encoder-350m --local-dir dewey-classifier-lfm2-5-encoder-350m &&
  hf download Geraldine/dewey-thesis-training-data --repo-type dataset --include "embeddings/train*" --local-dir .'
```

Le premier `hf download` récupère le modèle (1,4 Go). Le second récupère les fichiers
k-NN : l'index FAISS (1,7 Go) et la banque d'embeddings (840 Mo). Le retirer pour la tête
seule. Si `hf` est installé sur l'hôte, lancer directement les deux lignes
`hf download` depuis le répertoire.

Arborescence obtenue (les dossiers `.cache/` écrits par `hf` sont sans effet) :

```text
/srv/stack/models/classifier/
├── dewey-classifier-lfm2-5-encoder-350m/   config, poids, tokenizer, labels.json, centroids.parquet
└── embeddings/
    ├── train.index                         index FAISS exact sur les 411 987 thèses d'entraînement
    └── train-0000{0..3}.parquet            banque d'embeddings : seule la colonne label_id est lue
```

FAISS renvoie des numéros de ligne ; le service les convertit en classes grâce à la
colonne `label_id` des fichiers parquet, lus dans l'ordre des noms au démarrage (quelques Mo de RAM).
L'index et les fichiers parquet doivent provenir de la même révision du dataset ; le
service refuse de démarrer si leurs nombres de lignes diffèrent. Sans `embeddings/`, il
fonctionne en mode tête seule et `method=knn` et `method=hybrid` renvoient 503.

Pour mettre à jour après une nouvelle version du modèle ou de l'index, relancer les mêmes
commandes `hf download` (seuls les fichiers modifiés sont récupérés), puis redémarrer
le conteneur.

## Variables d'environnement

| Variable | Défaut | Description |
|---|---|---|
| `PORT` | `8000` | Port HTTP |
| `CLASSIFICATION_API_KEY` | vide | Clé d'API optionnelle (`API_KEY` aussi accepté) |
| `ASSETS_DIR` | `models` (`/models` dans l'image) | Répertoire contenant l'arborescence ci-dessus |
| `CLASSIFICATION_METHOD` | `head` | Méthode par défaut (`head`, `knn` ou `hybrid`) |
| `HYBRID_MIN_SCORE` | `0.5` | `hybrid` : meilleur score de la tête sous lequel le vote k-NN décide |
| `CLASSIFICATION_TOP_K` | `5` | Nombre max. de classes par défaut |
| `CLASSIFICATION_THRESHOLD` | `0.0` | Score minimal par défaut |
| `CLASSIFICATION_TYPE` | `multi-label` | Type de classification par défaut |
| `KNN_K` | `10` | Nombre de voisins votants (10 = réglage évalué) |
| `OOD_THRESHOLD` | `0.86` | Cosinus aux centroïdes sous lequel `ood` est vrai |
| `TORCH_THREADS` | `0` | Threads CPU de torch (0 = tous les cœurs) |

## Lancement local

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .example.env .env                          # régler ASSETS_DIR sur le répertoire des ressources
uvicorn app:app --host 0.0.0.0 --port 8000
python test_app.py                            # vérifications (de bout en bout si les ressources existent)
```

## Docker / Docker Compose

```yaml
  dewey-encoder:
    build:
      context: ./humatheque-dewey-encoder-api
    container_name: humatheque-dewey-encoder-api
    restart: unless-stopped
    env_file:
      - ./.env
    volumes:
      - /srv/stack/models/classifier:/models:ro
    networks:
      - web
    labels:
      - traefik.enable=true
      - traefik.http.routers.dewey-encoder.rule=Host(`dewey-encoder.smartbiblia.fr`)
      - traefik.http.routers.dewey-encoder.entrypoints=websecure
      - traefik.http.routers.dewey-encoder.tls.certresolver=le
      - traefik.http.services.dewey-encoder.loadbalancer.server.port=8000
```

Sans Compose :

```bash
docker build -t humatheque-dewey-encoder-api .
docker run --env-file .env -p 8000:8000 -v /srv/stack/models/classifier:/models:ro humatheque-dewey-encoder-api
```

## Notes d'exploitation

- Mesuré sur CPU (WSL2, 1 texte) : démarrage ≈ 7 s, `head` ≈ 70 ms, `knn` ≈ 120 ms ;
  mémoire ≈ 2,1 Go au démarrage. Prévoir **~3,5 Go** une fois l'index entièrement
  sollicité (modèle 1,4 Go + index 1,7 Go) ; tête seule ≈ 1,5 Go.
- Tout est chargé une fois au démarrage ; redémarrer pour prendre en compte de
  nouvelles ressources.
- Un seul worker ; les requêtes sont sérialisées par un verrou, car torch et faiss utilisent déjà
  tous les cœurs. Envoyer des listes de textes pour le débit (traitées par lots de 16).
