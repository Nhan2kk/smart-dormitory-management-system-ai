# Operational scripts

`create_vector_index.py` creates the Atlas Vector Search index from `.env` and waits
until it becomes ready. Run it once after creating the Atlas database user, and run it
again safely to check an existing index.

Operational scripts must remain idempotent and configurable by environment.
