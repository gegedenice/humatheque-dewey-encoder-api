# Humatheque Dewey Classifier API

FastAPI service that assigns **Dewey classes** to French doctoral theses with a
fine-tuned encoder,
[`Geraldine/dewey-classifier-lfm2-5-encoder-350m`](https://huggingface.co/Geraldine/dewey-classifier-lfm2-5-encoder-350m)
(98 classes of the theses.fr TEF specification). Fully local: the model and the FAISS
index live on the host's disk.

It is the drop-in alternative to
[humatheque-classification-api](https://dewey-classifier.smartbiblia.fr/docs)
(embedding similarity + reranking): **same `/classify` endpoint, same request fields,
same response structure**. Only the values of `method` differ.

## Methods

One forward pass of the model gives both a class score vector and a thesis embedding;
`method` chooses which one ranks the classes:

| `method` | How | `score` means |
|---|---|---|
| `head` (default) | The model's classification head (sigmoid, multi-label) | Probability of the class, 0–1. Scores are independent and do not sum to 1 |
| `knn` | The 10 nearest training theses (exact FAISS search over 411,987 theses, cosine) vote, weighted by similarity | Share of the vote, 0–1. Shares sum to 1 |
| `hybrid` | `head`, but when its best score is below `HYBRID_MIN_SCORE` (0.5) the `knn` vote decides instead | As `head` or `knn`; `decided_by` says which. `neighbors` is always returned as a second opinion |

Held-out test results (model card): head accuracy 0.815 / macro-F1 0.489; k-NN
accuracy 0.815 / macro-F1 0.494. They are near parity: k-NN is slightly better on rare classes.
`knn` only returns classes present among the neighbours, so it can return fewer than
`top_k`.

**Out-of-distribution flag** (both methods): `max_centroid_sim` is the highest cosine
between the text and the 98 class centroids; `ood: true` when it falls below
`OOD_THRESHOLD` (0.86). Such a text is unlike any thesis in theses.fr: send it to
human review rather than trusting either method.

## Input format

The model was trained on exactly `<discipline>. <title>. <abstract>`. Each `text` item
is either:

- an **object** `{"discipline", "title", "abstract"}`. The server builds the string
  (`[NO_DISCIPLINE]` when the discipline is missing, abstract omitted when empty).
  This is the recommended form.
- a **string**, used verbatim, which is backward compatible with the old API. Build it in the
  format above yourself; a bare title works but is less accurate.

Input is truncated to 384 tokens, as in training.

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

| Field | Required | Description |
|---|---:|---|
| `text` | yes | A string or `{discipline, title, abstract}` object, or a list of them (batch) |
| `codes` | no | Restrict candidates to these Dewey codes (unknown codes ignored). With `knn`, the neighbour search itself is restricted to theses of these classes |
| `threshold` | no | Minimum score (0–1), default `0.0` |
| `classification_type` | no | `multi-label` (up to `top_k`) or `single-label` (the best one) |
| `top_k` | no | Cap on returned classes per text, default `CLASSIFICATION_TOP_K` (5) |
| `method` | no | `head`, `knn` or `hybrid`, default `CLASSIFICATION_METHOD` |

Response (`knn`; `neighbors` is absent with `head`; `hybrid` adds
`"decided_by": "head" | "knn"`). The `ood`, `max_centroid_sim`, `neighbors` and `decided_by`
fields are additions to the old API's structure; clients that ignore them see the same response as before:

```jsonc
{
  "source": "lfm2_knn_classification",          // or lfm2_head_/lfm2_hybrid_classification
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
        // ... KNN_K entries; row_index = row of the train split of
        // Geraldine/dewey-thesis-training-data
      ]
    }
  ]
}
```

`text` echoes the exact string that was classified. Other endpoints: `GET /health`
→ `{"ok": true, "knn": true}` (`knn: false` when the index is not installed), and
`/docs`.

## Authentication

Optional. Set `CLASSIFICATION_API_KEY` (or `API_KEY`); clients then send `X-API-Key: <key>`.

## Assets

The model and the k-NN files (~3.7 GB on disk) are downloaded **once, by hand**, into
a host directory that is bind-mounted read-only at `/models` (`ASSETS_DIR`). Both
Hugging Face repos are public, so no token is needed.

Only Docker is needed on the host: a throwaway `python` container runs the `hf` CLI
and writes into the host directory.

```bash
mkdir -p /srv/stack/models/classifier
docker run --rm -v /srv/stack/models/classifier:/data -w /data python:3.12-slim sh -c '
  pip install -q --root-user-action=ignore huggingface_hub &&
  hf download Geraldine/dewey-classifier-lfm2-5-encoder-350m --local-dir dewey-classifier-lfm2-5-encoder-350m &&
  hf download Geraldine/dewey-thesis-training-data --repo-type dataset --include "embeddings/train*" --local-dir .'
```

The first `hf download` fetches the model (1.4 GB). The second fetches the k-NN files:
the FAISS index (1.7 GB) and the embedding bank (840 MB). Drop it for head-only. If
`hf` is installed on the host, run the two `hf download` lines directly from inside the
directory.

Resulting layout (the `.cache/` folders written by `hf` are harmless):

```text
/srv/stack/models/classifier/
├── dewey-classifier-lfm2-5-encoder-350m/   config, weights, tokenizer, labels.json, centroids.parquet
└── embeddings/
    ├── train.index                         exact FAISS index over the 411,987 training theses
    └── train-0000{0..3}.parquet            embedding bank: only its label_id column is read
```

FAISS returns row numbers; the service maps them to classes with the `label_id`
column of the parquet shards, read in name order at startup (a few MB of RAM). The index and the shards
must come from the same dataset revision; the service refuses to start if their row counts differ.
Without `embeddings/`, it runs head-only and `method=knn` and `method=hybrid` return 503.

To update after a new model or index release, rerun the same `hf download` commands
(they only fetch changed files), then restart the container.

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `PORT` | `8000` | HTTP port |
| `CLASSIFICATION_API_KEY` | empty | Optional API key (`API_KEY` also honored) |
| `ASSETS_DIR` | `models` (`/models` in the image) | Directory holding the layout above |
| `CLASSIFICATION_METHOD` | `head` | Default method (`head`, `knn` or `hybrid`) |
| `HYBRID_MIN_SCORE` | `0.5` | `hybrid`: best head score below which the k-NN vote decides |
| `CLASSIFICATION_TOP_K` | `5` | Default cap on returned classes |
| `CLASSIFICATION_THRESHOLD` | `0.0` | Default minimum score |
| `CLASSIFICATION_TYPE` | `multi-label` | Default classification type |
| `KNN_K` | `10` | Voting neighbours (10 is the evaluated setting) |
| `OOD_THRESHOLD` | `0.86` | Centroid cosine below which `ood` is true |
| `TORCH_THREADS` | `0` | CPU threads for torch (0 = all cores) |

## Local run

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .example.env .env                          # set ASSETS_DIR to your assets directory
uvicorn app:app --host 0.0.0.0 --port 8000
python test_app.py                            # smoke checks (end-to-end if the assets exist)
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

Without Compose:

```bash
docker build -t humatheque-dewey-encoder-api .
docker run --env-file .env -p 8000:8000 -v /srv/stack/models/classifier:/models:ro humatheque-dewey-encoder-api
```

## Operational notes

- Measured on CPU (WSL2, 1 text): startup ≈ 7 s, `head` ≈ 70 ms, `knn` ≈ 120 ms;
  memory ≈ 2.1 GB at startup. Plan for **~3.5 GB** with the index fully touched (model
  1.4 GB + index 1.7 GB); head-only ≈ 1.5 GB.
- Everything loads once at startup; restart to pick up new assets.
- One worker; requests are serialised by a lock because torch and faiss already use all cores.
  Send lists of texts for throughput (batched 16 at a time).
