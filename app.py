"""FastAPI service: Dewey classification of French theses with a fine-tuned encoder.

Model: Geraldine/dewey-classifier-lfm2-5-encoder-350m (LFM2.5-Encoder-350M body,
mean-pool, linear head over 98 Dewey classes, trained multi-label on
`<discipline>. <title>. <abstract>`). One forward pass gives both:

- `head`: the 98 sigmoid scores of the classification head;
- `knn`:  the L2-normalised pooled vector, searched in the prebuilt exact FAISS
          index of the 411,987 training theses; the 10 nearest neighbours vote,
          weighted by cosine.
- `hybrid`: `head`, except for texts whose best head score is below
          HYBRID_MIN_SCORE, which fall back to the `knn` vote.

The pooled vector also feeds an out-of-distribution check (max cosine to the
per-class centroids). The response has the same structure as the embedding-similarity
service (humatheque-classification-api), so clients can switch with `method`.
"""

from __future__ import annotations

import json
import os
import threading
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.concurrency import run_in_threadpool
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

load_dotenv()

MODEL_ID = "Geraldine/dewey-classifier-lfm2-5-encoder-350m"
# ASSETS_DIR layout (see README "Assets"):
#   dewey-classifier-lfm2-5-encoder-350m/   the model repo
#   embeddings/train.index                  FAISS index   } from the dataset repo,
#   embeddings/train-*.parquet              embedding bank} same paths
ASSETS_DIR = Path(os.getenv("ASSETS_DIR", "models"))
MODEL_DIR = str(ASSETS_DIR / MODEL_ID.split("/")[1])
INDEX_PATH = ASSETS_DIR / "embeddings" / "train.index"
BANK_GLOB = "embeddings/train-*.parquet"
MAX_LENGTH = 384  # training truncation; part of the model contract
BATCH_SIZE = 16
KNN_K = int(os.getenv("KNN_K", "10"))
# Max centroid cosine below which a text is flagged out-of-distribution (model card:
# in-distribution p10 is 0.865).
OOD_THRESHOLD = float(os.getenv("OOD_THRESHOLD", "0.86"))
# `hybrid`: best head probability below which the k-NN vote decides instead.
HYBRID_MIN_SCORE = float(os.getenv("HYBRID_MIN_SCORE", "0.5"))
TORCH_THREADS = int(os.getenv("TORCH_THREADS", "0"))  # 0 = torch default

DEFAULT_TOP_K = int(os.getenv("CLASSIFICATION_TOP_K", "5"))
DEFAULT_THRESHOLD = float(os.getenv("CLASSIFICATION_THRESHOLD", "0.0"))
DEFAULT_CLASSIFICATION_TYPE = os.getenv("CLASSIFICATION_TYPE", "multi-label")
DEFAULT_METHOD = os.getenv("CLASSIFICATION_METHOD", "head").lower()
API_KEY = os.getenv("CLASSIFICATION_API_KEY", os.getenv("API_KEY", ""))

SOURCES = {
    "head": "lfm2_head_classification",
    "knn": "lfm2_knn_classification",
    "hybrid": "lfm2_hybrid_classification",
}


# --- schemas -----------------------------------------------------------------
class ThesisFields(BaseModel):
    discipline: str | None = Field(None, description="Thesis discipline; `[NO_DISCIPLINE]` is used when missing.")
    title: str = Field(..., min_length=1, description="Thesis title (French preferred).")
    abstract: str | None = Field(None, description="Optional abstract.")


class LabelScore(BaseModel):
    dewey: str | None = Field(None, description="Dewey code of the matched class.")
    label: str = Field(..., description="Authoritative Dewey discipline label.")
    score: float = Field(
        ...,
        description=(
            "`head`: sigmoid probability of the class. `knn`: cosine-weighted share of the neighbours' vote. "
            "`hybrid`: either one, see `decided_by`."
        ),
    )


class Neighbor(BaseModel):
    dewey: str
    score: float = Field(..., description="Cosine similarity to the training thesis.")
    row_index: int = Field(..., description="Row of the thesis in the dataset's train split.")


class TextClassification(BaseModel):
    text: str
    classes: list[LabelScore]
    ood: bool | None = Field(None, description="True when the text is unlike the training theses: review it.")
    max_centroid_sim: float | None = Field(None, description="Highest cosine to a class centroid (OOD signal).")
    neighbors: list[Neighbor] | None = Field(None, description="`knn`/`hybrid`: the nearest training theses.")
    decided_by: Literal["head", "knn"] | None = Field(
        None, description="`hybrid` only: `knn` when the best head score was below HYBRID_MIN_SCORE."
    )


class ClassifyRequest(BaseModel):
    text: str | ThesisFields | list[str | ThesisFields] = Field(
        ...,
        description=(
            "A thesis, or a list for batch classification. Either a string, used verbatim "
            "(should be `<discipline>. <title>. <abstract>`), or an object "
            "`{discipline, title, abstract}` from which the server builds that string."
        ),
    )
    codes: list[str] | None = Field(
        None,
        description="Optional subset of Dewey codes to restrict the candidate classes to. Unknown codes are ignored.",
    )
    threshold: float = Field(DEFAULT_THRESHOLD, ge=0.0, le=1.0, description="Minimum score for a class to be returned.")
    classification_type: Literal["multi-label", "single-label"] = Field(
        DEFAULT_CLASSIFICATION_TYPE,
        description="`multi-label` returns up to top_k classes; `single-label` returns the best one.",
    )
    top_k: int | None = Field(None, ge=1, description="Cap on returned classes per text (default from env).")
    method: Literal["head", "knn", "hybrid"] = Field(
        DEFAULT_METHOD,
        description=(
            "`head`: the model's classification head. `knn`: vote of the nearest training theses. "
            "`hybrid`: head, falling back to knn when the best head score is below HYBRID_MIN_SCORE."
        ),
    )


class ClassifyResponse(BaseModel):
    source: str
    method: str
    model: str
    classification_type: str
    threshold: float
    count: int
    results: list[TextClassification]


# --- pure helpers ------------------------------------------------------------
def build_text(t: str | ThesisFields) -> str:
    """The exact input format the model was trained on."""
    if isinstance(t, str):
        return t
    parts = [(t.discipline or "").strip() or "[NO_DISCIPLINE]", t.title.strip()]
    if t.abstract and t.abstract.strip():
        parts.append(t.abstract.strip())
    return ". ".join(parts)


def top_classes(scores: dict[str, float], threshold: float, top_k: int) -> list[tuple[str, float]]:
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(c, s) for c, s in ranked if s >= threshold][:top_k]


def vote(codes: list[str], sims: list[float]) -> dict[str, float]:
    """Cosine-weighted vote share per class; shares sum to 1."""
    weights: dict[str, float] = defaultdict(float)
    for code, sim in zip(codes, sims):
        weights[code] += max(sim, 0.0)
    total = sum(weights.values()) or 1.0
    return {code: w / total for code, w in weights.items()}


# --- model + index -----------------------------------------------------------
class Engine:
    """Model, label maps, centroids and (if its files exist) the FAISS index."""

    def __init__(self) -> None:
        import pyarrow.parquet as pq
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if TORCH_THREADS:
            torch.set_num_threads(TORCH_THREADS)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, trust_remote_code=True).eval()

        n = self.model.config.num_labels
        self.codes = [self.model.config.id2label[i] for i in range(n)]
        self.code_to_id = {c: i for i, c in enumerate(self.codes)}
        with open(Path(MODEL_DIR) / "labels.json", encoding="utf-8") as fh:
            self.code_to_label = {e["code"]: e["label"] for e in json.load(fh)}

        cent = pq.read_table(Path(MODEL_DIR) / "centroids.parquet").column("centroid").combine_chunks()
        self.centroids = cent.values.to_numpy(zero_copy_only=False).astype(np.float32).reshape(len(cent), -1)

        self.index = self.row_label_ids = None
        shards = sorted(ASSETS_DIR.glob(BANK_GLOB))
        if INDEX_PATH.exists() and shards:
            import faiss

            self.index = faiss.read_index(str(INDEX_PATH))
            # Index row i = row i of the shards concatenated in name order; only the
            # label_id column is read (a few MB), not the vectors.
            self.row_label_ids = np.concatenate(
                [pq.read_table(s, columns=["label_id"]).column("label_id").to_numpy() for s in shards]
            ).astype(np.int16)
            if self.index.ntotal != len(self.row_label_ids):
                raise RuntimeError(
                    f"{INDEX_PATH} has {self.index.ntotal} rows but the parquet shards {len(self.row_label_ids)}: "
                    "download all embeddings/train* files of the same dataset revision"
                )
        # ponytail: one global lock; torch/faiss already use every core, so
        # concurrent forwards would only oversubscribe the CPU.
        self.lock = threading.Lock()

    def encode(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Return (sigmoid probs [n, 98], L2-normalised pooled vectors [n, 1024])."""
        torch = self.torch
        probs, vecs = [], []
        with torch.inference_mode():
            for start in range(0, len(texts), BATCH_SIZE):
                enc = self.tok(
                    texts[start : start + BATCH_SIZE],
                    return_tensors="pt", padding=True, truncation=True, max_length=MAX_LENGTH,
                )
                hidden = self.model.lfm2(
                    input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
                ).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)  # same as the head
                probs.append(torch.sigmoid(self.model.classifier(pooled).float()))
                vecs.append(torch.nn.functional.normalize(pooled.float(), dim=-1))
        return torch.cat(probs).numpy(), torch.cat(vecs).numpy().astype(np.float32)

    def neighbors(self, vecs: np.ndarray, allowed: set[str] | None) -> tuple[np.ndarray, np.ndarray]:
        """K nearest training theses, restricted to `allowed` classes when given."""
        import faiss

        params = None
        if allowed is not None:
            allowed_ids = [self.code_to_id[c] for c in allowed]
            rows = np.flatnonzero(np.isin(self.row_label_ids, allowed_ids)).astype(np.int64)
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(rows))
        return self.index.search(vecs, KNN_K, params=params)

    def label(self, code: str, score: float) -> LabelScore:
        return LabelScore(dewey=code, label=self.code_to_label.get(code, code), score=round(float(score), 4))

    def classify(self, payload: ClassifyRequest) -> dict[str, Any]:
        items = payload.text if isinstance(payload.text, list) else [payload.text]
        texts = [build_text(t) for t in items]
        if not texts or all(not t.strip() for t in texts):
            raise HTTPException(status_code=400, detail="Provide non-empty text.")

        allowed = None
        if payload.codes:
            allowed = {c for c in payload.codes if c in self.code_to_id}
            if not allowed:
                raise HTTPException(status_code=400, detail="No known Dewey codes provided.")
        use_knn = payload.method in ("knn", "hybrid")
        if use_knn and self.index is None:
            raise HTTPException(status_code=503, detail="k-NN index not installed in ASSETS_DIR/embeddings.")

        top_k = 1 if payload.classification_type == "single-label" else (payload.top_k or DEFAULT_TOP_K)

        with self.lock:
            probs, vecs = self.encode(texts)
            if use_knn:
                sims, rows = self.neighbors(vecs, allowed)
        max_cent = (vecs @ self.centroids.T).max(axis=1)

        results = []
        for i, text in enumerate(texts):
            neighbors = decided_by = None
            scores = {c: float(p) for c, p in zip(self.codes, probs[i]) if allowed is None or c in allowed}
            if use_knn:
                hits = [(int(r), float(s)) for r, s in zip(rows[i], sims[i]) if r >= 0]
                n_codes = [self.codes[self.row_label_ids[r]] for r, _ in hits]
                neighbors = [
                    Neighbor(dewey=c, score=round(s, 4), row_index=r) for c, (r, s) in zip(n_codes, hits)
                ]
                if payload.method == "hybrid":
                    decided_by = "head" if max(scores.values()) >= HYBRID_MIN_SCORE else "knn"
                if decided_by != "head":
                    scores = vote(n_codes, [s for _, s in hits])
            results.append(
                TextClassification(
                    text=text,
                    classes=[self.label(c, s) for c, s in top_classes(scores, payload.threshold, top_k)],
                    ood=bool(max_cent[i] < OOD_THRESHOLD),
                    max_centroid_sim=round(float(max_cent[i]), 4),
                    neighbors=neighbors,
                    decided_by=decided_by,
                )
            )

        model_name = {
            "head": MODEL_ID,
            "knn": f"{MODEL_ID} + FAISS k-NN (k={KNN_K})",
            "hybrid": f"{MODEL_ID} head, FAISS k-NN (k={KNN_K}) below {HYBRID_MIN_SCORE}",
        }[payload.method]
        return {
            "source": SOURCES[payload.method],
            "method": payload.method,
            "model": model_name,
            "classification_type": payload.classification_type,
            "threshold": payload.threshold,
            "count": len(results),
            "results": results,
        }


# --- app ---------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = await run_in_threadpool(Engine)  # load once, before serving
    yield


app = FastAPI(
    title="Humatheque Dewey Classifier API",
    version="1.0.0",
    lifespan=lifespan,
    description=(
        "Dewey classification of French theses with the fine-tuned encoder "
        f"[{MODEL_ID}](https://huggingface.co/{MODEL_ID}): its classification head "
        "(`method=head`), a k-NN vote over the training theses (`method=knn`), or the head "
        "with a k-NN fallback when it is unsure (`method=hybrid`). Returns "
        "`dewey` + `label` + `score` per class, plus an out-of-distribution flag."
    ),
)

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(api_key: str | None = Security(api_key_header)) -> None:
    if API_KEY and api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


@app.get("/")
def root() -> dict[str, Any]:
    return {"service": "humatheque-dewey-classifier-api", "version": app.version, "docs": "/docs", "health": "/health"}


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    return {"ok": True, "knn": request.app.state.engine.index is not None}


@app.post("/classify", response_model=ClassifyResponse, response_model_exclude_none=True)
async def classify_endpoint(
    payload: ClassifyRequest, request: Request, _: None = Depends(require_api_key)
) -> dict[str, Any]:
    return await run_in_threadpool(request.app.state.engine.classify, payload)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
