# CLAUDE.md

Single-file FastAPI service (`app.py`) classifying French theses into 98 Dewey
classes with `Geraldine/dewey-classifier-lfm2-5-encoder-350m`. Drop-in alternative to
`../humatheque-classification-api` (embedding similarity, `method=local|albert`):
**keep the `/classify` request fields and response structure identical** to that
service; only additive optional fields (`ood`, `max_centroid_sim`, `neighbors`, `decided_by`) are allowed.
Method names here are `head` / `knn` / `hybrid` (head, knn vote when the best
head score < `HYBRID_MIN_SCORE`) (`local` belongs to the old service).

## Commands

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
uvicorn app:app --port 8000
python test_app.py        # helpers always; end-to-end when the assets exist in ASSETS_DIR
```

## Invariants (model contract, do not "improve")

- Input string is exactly `<discipline>. <title>. <abstract>` (`[NO_DISCIPLINE]` when
  missing), `max_length=384`. See `build_text`.
- Pooling = mean over non-pad tokens of `model.lfm2(...).last_hidden_state`; `head`
  logits = `model.classifier(pooled)` → sigmoid (not softmax); `knn`/OOD use the
  L2-normalised pooled vector. One forward pass serves both (`Engine.encode`).
- FAISS index row i ↔ row i of `embeddings/train-*.parquet` concatenated in sorted
  name order (verified once with `index.reconstruct`); only `label_id` is read.
  Label ids map to codes through `model.config.id2label`.
- `codes` with `knn` restricts the search (faiss `IDSelectorBatch`), not just the output.

## Assets

Never baked into the image, never downloaded by the code: the operator runs the two
`hf download` commands of the README into the host dir bind-mounted read-only at
`/models` (`ASSETS_DIR`). Layout mirrors the HF repos: `<model repo name>/` and
`embeddings/train.index` + `embeddings/train-*.parquet`.

## Docs

`README.md` and `README_fr.md` are EN/FR mirrors: update both together.
