# Operational scripts

`create_vector_index.py` creates the Atlas Vector Search index from `.env` and waits
until it becomes ready. Run it once after creating the Atlas database user, and run it
again safely to check an existing index.

Operational scripts must remain idempotent and configurable by environment.

`reembed_existing_chunks.py` adds Gemini embeddings to existing chunks without
removing the previous OpenAI vectors. Run it after the Gemini vector index has been
created. It resumes from chunks that do not yet have `gemini_embedding`.

`evaluate_rag.py` measures retrieval (Hit@k, MRR) and answer grounding on a JSONL question set
(see `tests/evaluation/datasets/rag_eval_vi.example.jsonl`). It needs MongoDB and Gemini.

`iot/` holds thin command-line wrappers for the anomaly-model pipeline; the logic lives in
`app/modules/anomaly/training/` so the running service can also retrain from the UI:
`synthetic_generator.py` (simulated data, profile shared with the IoT simulator) → `train.py`
(writes the model bundled in the image) → `evaluate.py`. `export_telemetry.py` exports verified
REAL telemetry from the IoT MongoDB (the AI `MONGODB_URI`/`MONGODB_DATABASE` by default, or
`IOT_MONGODB_URI`/`IOT_MONGODB_DATABASE` when IoT uses a different database) to
`data/iot/real_normal.json`.

Retraining from the UI (`POST /anomaly/models/retrain`) needs `ANOMALY_MODEL_STORE_DIR`, a writable
directory (a Docker volume in deployment). Retrained versions are stored there and the active one is
loaded on startup in preference to the bundled model.
